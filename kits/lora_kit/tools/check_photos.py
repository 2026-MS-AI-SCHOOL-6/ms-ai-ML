#!/usr/bin/env python
"""선명한 합성 사진(예: ~/Ref/example)으로 기본 모델과 저장본을 서비스 조건 그대로 견준다 (2026-11-16)

사진 → FE 모양 (서버 mock.fe_photo와 같음: 정사각형 → JPEG 92 → 512 LANCZOS → JPEG 92)
     → SegFormer 머리카락 + 얼굴(눈썹~턱) 다각형 (평가 세트 eval_set/people/<이름>/meta.json의 dlib 결과. 이 A100에는 dlib가 없다)
     → 선택: 키트 inputs.py로 지운 입력 (최장 길이 틀 ∪ 머리 15px − 남길 얼굴, 회색 128) / 염색: 원본 그대로
     → klein 4B fp16 (기본 모델 · 저장본, T4 조건: VRAM 15.56GiB · flash attention · TF32 끔) → 같은 씨앗 0 (CPU 난수)
     → "그려진 그대로"(raw)와 "되붙인 결과"(final: 키트 되붙이기 = 서버 PASTE_BACK=1에 해당)를 함께 남긴다
실행 (키트 venv):  /nvme/lora4b/venv/bin/python tools/check_photos.py [--photos ~/Ref/example] [--ckpt <저장본>]
결과: runs/lora4b/smudge/photos-<저장본>/ (summary.json · rows.json · sheet_*.jpg · raw/ · final/)
"""
import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT / "tools"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from check_smudge import (T4_CONTEXT_GIB, T4_USABLE_GIB, GiB, dE, erode, free_pipe, grad_mean, latest_ckpt,  # noqa: E402
                          load_pipe, render, t4_conditions, tex_mean)
from hairlora import inputs as I  # noqa: E402
from hairlora import measure as MS  # noqa: E402
from hairlora import model as M  # noqa: E402
from hairlora import paths as C  # noqa: E402
from hairlora import seg as S  # noqa: E402
from hairlora import vocab as V  # noqa: E402
from hairlora.evaluate import gray_left  # noqa: E402

DYE_TAGS = ("ash beige hair", "blonde hair", "deep violet hair", "natural brown hair")
LEN_REQ = ("very_short", "bob", "long")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _jpeg(img, q=92):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def fe_photo(img):
    """서버 app/mock.py fe_photo와 같은 길 (정사각형이 아니면 짧은 쪽을 가장자리 색으로 채움)"""
    a = np.asarray(img.convert("RGB"))
    h, w = a.shape[:2]
    if h != w:
        s = max(h, w)
        a = cv2.copyMakeBorder(a, (s - h) // 2, s - h - (s - h) // 2, (s - w) // 2, s - w - (s - w) // 2, cv2.BORDER_REPLICATE)
    return np.asarray(_jpeg(_jpeg(Image.fromarray(a)).resize((512, 512), Image.LANCZOS)))


def build_person(path, segm, zones):
    pid = path.stem
    meta_f = C.eval_set_dir() / "people" / pid / "meta.json"
    if not meta_f.exists():
        return None, f"{path.name}: 얼굴 다각형이 없습니다 (평가 세트에 {pid}가 없고, 이 A100에는 dlib가 없음)"
    fp = json.loads(meta_f.read_text())["face_polys"]
    img = fe_photo(Image.open(path))
    hair, _ = S.masks(segm, img)
    face = I.poly_mask(fp, img.shape)
    box = I.face_box(fp)
    hole = I.style_hole(hair, face, box, zones)
    core = I.core_of(face, hair)
    return {"pid": pid, "orig": img, "gray": I.style_input(img, hole), "hair": hair, "hole": hole, "core": core, "face": face}, None


def items_for(persons):
    es = C.eval_set_dir()
    req = json.loads((es / "requests.json").read_text())
    tag2id = {c["modelTag"]: c["id"] for c in V.catalogue()["colors"]}
    out = []
    for pid in persons:
        for q in LEN_REQ:
            out.append({"kind": "transform", "pid": pid, "req": q, "key": req["length"][q]["key"], "name": f"transform__{pid}__{q}"})
        for t in DYE_TAGS:
            cid = tag2id[t]
            out.append({"kind": "dye", "pid": pid, "req": cid, "tag": t, "key": req["dye"][cid]["key"], "name": f"dye__{pid}__{cid}"})
    return out


def derive(it, p, raw, segm):
    """그린 그림 하나 → 새 머리 · 얼굴 경계와 되붙인 결과 (그린 그림이 같으면 결과도 같다 → 기본 모델 캐시에 씀)"""
    new, fseg = S.masks(segm, raw)
    if it["kind"] == "dye":
        nh = new
        fin = I.blend(p["orig"], raw, I.dye_region(p["hair"], new, p["core"]))
    else:
        nh = MS.clean_hair(new)
        fin = I.paste_back(p["orig"], raw, nh, p["hair"], p["core"])
    return {"raw": raw, "fin": fin, "nh": nh, "new": new, "fseg": fseg}


def phase(tag, pipe, segm, store, items, persons, seed, pause):
    outs, fails = {}, 0
    torch.cuda.reset_peak_memory_stats()
    for it in items:
        p = persons[it["pid"]]
        inp = p["orig"] if it["kind"] == "dye" else p["gray"]
        raw, ok = render(pipe, inp, store.get(it["key"])[None].to("cuda", torch.float16), seed)
        fails += not ok
        outs[it["name"]] = derive(it, p, raw, segm)
        if pause:
            time.sleep(pause)
    log(f"  {tag}: {len(items)}장 · inf/NaN {fails} · 최대 reserved {torch.cuda.max_memory_reserved() / GiB:.2f}GiB")
    return outs, {"nonfinite": fails, "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GiB, 2)}


def measure(items, persons, outs, tgt):
    rows = []
    for it in items:
        p = persons[it["pid"]]
        orig, core, hair = p["orig"], p["core"], p["hair"]
        ft = tex_mean(orig, core)
        hair_t = tex_mean(orig, erode(hair, 3))
        row = {"kind": it["kind"], "pid": it["pid"], "req": it.get("tag", it["req"])}
        for v in ("base", "lora"):
            o = outs[v][it["name"]]
            raw, fin, nh = o["raw"], o["fin"], o["nh"]
            H = hair | nh
            far = ~I.dilate(H, 15)
            row[f"{v}_face_raw"] = round(tex_mean(raw, core) / ft, 3) if ft else None                 # 그려진 그대로의 얼굴 잔무늬 ÷ 원본
            row[f"{v}_face_final"] = round(tex_mean(fin, core) / ft, 3) if ft else None               # 되붙인 결과 (얼굴 안쪽은 원본)
            row[f"{v}_raw_change_outside"] = round(float(dE(raw, orig)[far].mean()), 2)               # 그대로 쓰면 머리 밖(얼굴 · 배경 · 옷)이 바뀐 정도
            row[f"{v}_hair_tex"] = tex_mean(raw, erode(nh, 3))
            if it["kind"] == "dye" and hair_t:
                ht = row[f"{v}_hair_tex"]                                                                  # 새 머리가 200화소 미만이면 None (2026-11-17)
                row[f"{v}_hair_vs_orig"] = round(ht / hair_t, 3) if ht is not None else None             # 같은 머리라 원본과 견줄 수 있다
                if ht is None:
                    row[f"{v}_no_hair"] = True                                                            # 그린 그림에서 머리를 거의 못 찾음
                core_old = erode(hair, 3)
                reg = core_old & o["new"]
                if reg.sum() < 0.3 * core_old.sum():
                    reg = core_old
                sc = MS.score_color(MS.hair_color(raw, reg), it["req"], tgt)
                row[f"{v}_rank"] = sc["rank"]
            row[f"{v}_edge"] = grad_mean(raw, I.dilate(nh, 2) & ~erode(nh, 2))
            if it["kind"] == "transform":
                f = S.main_component(o["fseg"]) if o["fseg"].any() else o["fseg"]
                skin = f & p["hole"] & I.dilate(p["face"], 40) & ~nh
                row[f"{v}_new_skin_blur_raw"] = MS.blur_share(raw, skin)
                row[f"{v}_new_skin_blur_final"] = MS.blur_share(fin, skin)
                row[f"{v}_gray_left"] = gray_left(raw, p["hole"] & ~nh)
        for f in ("hair_tex", "edge"):
            b, l = row.get(f"base_{f}"), row.get(f"lora_{f}")
            if b and l is not None:
                row[f"r_{f}"] = round(l / b, 3)
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return rows


def summarize(rows):
    med = lambda v: round(float(np.median([x for x in v if x is not None])), 3) if any(x is not None for x in v) else None  # noqa: E731
    out = {}
    for k in ("transform", "dye"):
        rs = [r for r in rows if r["kind"] == k]
        s = {"n": len(rs)}
        for f in ("face_raw", "face_final", "raw_change_outside", "hair_vs_orig", "edge", "new_skin_blur_raw", "new_skin_blur_final", "gray_left"):
            b, l = [r.get(f"base_{f}") for r in rs], [r.get(f"lora_{f}") for r in rs]
            if any(x is not None for x in b):
                s[f] = {"base": med(b), "lora": med(l)}
        if k == "dye":
            s["top3"] = {"base": sum(r.get("base_rank", 99) <= 3 for r in rs), "lora": sum(r.get("lora_rank", 99) <= 3 for r in rs)}
        out[k] = s
    return out


def crop_up(a, cy, cx, Z, T):
    zy, zx = int(np.clip(cy - Z // 2, 0, 512 - Z)), int(np.clip(cx - Z // 2, 0, 512 - Z))
    return cv2.resize(a[zy:zy + Z, zx:zx + Z], (T, T), interpolation=cv2.INTER_CUBIC)


def sheets(items, persons, outs, rows, out, T=240):
    by = {f"{r['kind']}__{r['pid']}__{r['req']}": r for r in rows}
    rs = lambda a: cv2.resize(a, (T, T), interpolation=cv2.INTER_AREA)          # noqa: E731
    pick = {"transform": "very_short", "dye": "ash beige hair"}
    for k in ("transform", "dye"):
        sel = [it for it in items if it["kind"] == k and it.get("tag", it["req"]) == pick[k]]
        cols = ["original (FE 512 JPEG)", "base: as drawn", "LoRA: as drawn", "base: pasted back", "LoRA: pasted back"]
        im = Image.new("RGB", (T * 5, 18 + len(sel) * (T + 16)), "white")
        dr = ImageDraw.Draw(im)
        for j, c in enumerate(cols):
            dr.text((j * T + 3, 3), c, fill="black")
        for i, it in enumerate(sel):
            p, r, y0 = persons[it["pid"]], by[f"{k}__{it['pid']}__{it.get('tag', it['req'])}"], 18 + i * (T + 16)
            dr.text((3, y0 + 2), f"{it['name']} | face as drawn: base {r['base_face_raw']} LoRA {r['lora_face_raw']} (orig=1) | "
                    f"outside change as drawn dE: base {r['base_raw_change_outside']} LoRA {r['lora_raw_change_outside']}", fill="black")
            b, l = outs["base"][it["name"]], outs["lora"][it["name"]]
            for j, a in enumerate([p["orig"], b["raw"], l["raw"], b["fin"], l["fin"]]):
                im.paste(Image.fromarray(rs(a)), (j * T, y0 + 16))
        im.save(out / f"sheet_{k}.jpg", quality=92)
        # 확대: 얼굴(눈 · 피부)과 머리 경계, 2배
        Z, TZ = 120, 240
        cols = ["face orig", "face base raw", "face LoRA raw", "hair orig", "hair base raw", "hair LoRA raw"]
        im = Image.new("RGB", (TZ * 6, 18 + len(sel) * (TZ + 16)), "white")
        dr = ImageDraw.Draw(im)
        for j, c in enumerate(cols):
            dr.text((j * TZ + 3, 3), c, fill="black")
        for i, it in enumerate(sel):
            p, y0 = persons[it["pid"]], 18 + i * (TZ + 16)
            ys, xs = np.where(p["core"])
            fy, fx = (int(np.percentile(ys, 35)), int(np.median(xs))) if len(ys) else (256, 256)      # 눈 높이쯤
            band = I.dilate(p["hair"], 3) & ~erode(p["hair"], 3)
            hy, hx = np.where(band)
            k0 = int(np.argmin(hy)) if len(hy) else 0
            hcy, hcx = (int(hy[k0]) + Z // 3, int(hx[k0])) if len(hy) else (128, 256)                  # 정수리 쪽 머리
            if k == "dye":
                hm = erode(p["hair"], 4)
                yy, xx = np.where(hm)
                if len(yy):
                    hcy, hcx = int(np.percentile(yy, 30)), int(np.percentile(xx, 30))                     # 머리 안쪽 (가닥)
            dr.text((3, y0 + 2), it["name"], fill="black")
            b, l = outs["base"][it["name"]], outs["lora"][it["name"]]
            cells = [crop_up(p["orig"], fy, fx, Z, TZ), crop_up(b["raw"], fy, fx, Z, TZ), crop_up(l["raw"], fy, fx, Z, TZ),
                     crop_up(p["orig"], hcy, hcx, Z, TZ), crop_up(b["raw"], hcy, hcx, Z, TZ), crop_up(l["raw"], hcy, hcx, Z, TZ)]
            for j, a in enumerate(cells):
                im.paste(Image.fromarray(a), (j * TZ, y0 + 16))
        im.save(out / f"zoom_{k}.jpg", quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photos", default=str(Path.home() / "Ref" / "example"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--vram-gib", type=float, default=T4_USABLE_GIB)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.3)
    ap.add_argument("--no-cache", action="store_true", help="기본 모델 그림을 캐시에서 쓰지 않고 다시 그린다")
    args = ap.parse_args()
    t_all = time.time()
    cfg = C.load_config()
    run = C.runs_dir() / cfg["name"]
    ckpt = Path(args.ckpt) if args.ckpt else latest_ckpt(run)
    out = run / "smudge" / f"photos-{ckpt.name}"
    for d in ("raw", "final"):
        (out / d).mkdir(parents=True, exist_ok=True)
    t4_conditions(args.vram_gib)
    segm = S.load(C.segformer_ckpt())
    zones = I.Zones()
    persons, notes = {}, []
    files = [f for f in sorted(Path(args.photos).expanduser().iterdir()) if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    for f in files:
        p, err = build_person(f, segm, zones)
        if p:
            persons[p["pid"]] = p
        else:
            notes.append(err)
    for n in notes:
        log(n)
    items = items_for(persons)
    store = M.EmbedStore(C.prep_dir() / "embeds")
    tgt = MS.targets(V.catalogue()["colors"])
    key = {"photos": [[f.name, f.stat().st_size] for f in files], "seed": args.seed, "dye": DYE_TAGS, "len": LEN_REQ,
           "vram": args.vram_gib, "model": str(C.model_dir(cfg["distilled"])), "dtype": "float16"}
    cache = run / "smudge" / "photos-base_cache" / hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    have = (not args.no_cache and (cache / "manifest.json").exists()
            and all((cache / f"{it['name']}.png").exists() for it in items))
    log(f"사진 {len(persons)}장 · 그림 {len(items)}개 × 기본 · 저장본 {ckpt.name} · VRAM 상한 {args.vram_gib}GiB · fp16 · "
        f"기본 모델 {'캐시 다시 씀' if have else '새로 그림'} ({cache})")
    outs, feas = {}, {}
    if have:
        outs["base"] = {it["name"]: derive(it, persons[it["pid"]], np.asarray(Image.open(cache / f"{it['name']}.png").convert("RGB")), segm)
                        for it in items}
        feas["base"] = json.loads((cache / "manifest.json").read_text())["base_phase"]
    else:
        pipe, _ = load_pipe(cfg)
        outs["base"], feas["base"] = phase("기본 모델", pipe, segm, store, items, persons, args.seed, args.pause)
        free_pipe(pipe)
        del pipe
        cache.mkdir(parents=True, exist_ok=True)
        for it in items:
            Image.fromarray(outs["base"][it["name"]]["raw"]).save(cache / f"{it['name']}.png")       # PNG = 손실 없음 → 다음에 같은 결과
        (cache / "manifest.json").write_text(json.dumps({"key": key, "base_phase": feas["base"]}, ensure_ascii=False, indent=1))
    pipe, linfo = load_pipe(cfg, ckpt / "pytorch_lora_weights.safetensors")
    outs["lora"], feas["lora"] = phase("저장본", pipe, segm, store, items, persons, args.seed, args.pause)
    free_pipe(pipe)
    del pipe
    for v in ("base", "lora"):
        for it in items:
            o = outs[v][it["name"]]
            Image.fromarray(o["raw"]).save(out / "raw" / f"{v}__{it['name']}.jpg", quality=95)
            Image.fromarray(o["fin"]).save(out / "final" / f"{v}__{it['name']}.jpg", quality=95)
    for pid, p in persons.items():
        Image.fromarray(p["orig"]).save(out / f"input__{pid}.jpg", quality=95)
    rows = measure(items, persons, outs, tgt)
    summ = {"ckpt": str(ckpt), "photos": sorted(persons), "notes": notes, "lora": linfo,
            "t4": {**feas, "t4_total_peak_gib": round(max(feas["base"]["peak_reserved_gib"], feas["lora"]["peak_reserved_gib"]) + T4_CONTEXT_GIB, 2)},
            "by_kind": summarize(rows), "seconds": round(time.time() - t_all)}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    sheets(items, persons, outs, rows, out)
    log(f"끝 · {summ['seconds']}초 → {out}")
    log(json.dumps(summ["t4"], ensure_ascii=False))
    for k, s in summ["by_kind"].items():
        log(f"[{k}] " + json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
