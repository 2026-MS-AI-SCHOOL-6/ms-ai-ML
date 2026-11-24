"""저장본 평가: 증류판 4B(4단계, 512px) + LoRA로 평가 세트를 서비스처럼 그리고 잰다 (LoRA 없이 = 기본 모델 기준값)

  python eval.py --ckpt <runs/…/lora/step-XXXXXX> [--set quick|full|smoke]
  python eval.py --base [--set full]          기본 모델 기준값 (같은 GPU에서 견주려고 2_setup.sh가 한 번 돌린다)
시험 (eval_set/, 이 T4에서 만들어 키트에 넣음. 사람은 모두 학습에 없는 test · 다른 데이터셋)
  length  K-Hairstyle 사람 × 아주 짧게 · 단발 · 롱 (가린 입력, 흐린 얼굴 그대로)  → 기장 등급. 긴 머리의 줄이기 · 짧은 머리의 늘이기를 따로 센다
  color   단발 + 카탈로그 19색                                                  → 머리색이 가까운 카탈로그 색 1 · 3등 안인가, 색상각 오차
  dye     염색만 19색 (원본 입력)                                                → 색 · 모양 겹침(IoU) · 결 유지 · 머리 밖 변화
  style   카탈로그 스타일 29종 (그림만, full)                                     → 사용자가 그림으로 판단
  sharp   얼굴이 선명한 사진 × 3요청 (얼굴 그대로 = 서비스 입력)                     → 얼굴 위치 유지 · 얼굴 근처 흐림(모자이크) 비율 + 그림
씨앗: CPU 난수(torch.Generator("cpu"), 씨앗 0) → T4와 A100의 시작 잡음이 같다
결과: runs/<이름>/eval/<저장본>-<세트>/ (summary.json · rows.json · sheet_*.jpg · final/ · raw/)
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import inputs as I
from . import measure as MS
from . import paths as C
from . import vocab as V
from .paths import log

REQ_LEN = ("very_short", "bob", "long")


def _font(size):
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def gray_left(gen, region):
    """region 안에서 입력의 회색(128)이 그대로 남은 화소 비율. 모델이 가린 곳을 배경 · 피부로 채우지 못했는지 보는 자"""
    if region.sum() < 100:
        return None
    return round(float((np.abs(gen.astype(np.int16) - 128).max(-1) < 8)[region].mean()), 3)


def load_person(pid):
    d = C.eval_set_dir() / "people" / pid
    rd = lambda n: np.asarray(Image.open(d / n).convert("RGB"))                       # noqa: E731
    mk = lambda n: np.asarray(Image.open(d / n).convert("L")) > 127                    # noqa: E731
    return {"orig": rd("orig.png"), "gray": rd("gray.png"), "hair": mk("hair.png"), "hole": mk("hole.png"), "core": mk("core.png"),
            "face": mk("face.png"), "meta": json.loads((d / "meta.json").read_text())}


def sheet(path, rows, cols, cells, T=128, head=None, swatches=None):
    """rows: [(라벨, [그림 or None …])], cols: 열 이름"""
    H = 30 if swatches else 18
    W0 = 120
    im = Image.new("RGB", (W0 + T * len(cols), H + T * len(rows)), "white")
    dr = ImageDraw.Draw(im)
    f, fs = _font(11), _font(9)
    for j, c in enumerate(cols):
        x = W0 + T * j
        if swatches and swatches[j]:
            dr.rectangle([x + 2, 2, x + T - 3, 12], fill=swatches[j], outline=(120, 120, 120))
            dr.text((x + 3, 15), str(c)[:20], fill="black", font=fs)
        else:
            dr.text((x + 3, 3), str(c)[:22], fill="black", font=f)
    for i, (lab, imgs) in enumerate(rows):
        y = H + T * i
        for k, line in enumerate(str(lab).split("\n")[:6]):
            dr.text((3, y + 3 + 13 * k), line[:19], fill=(0, 0, 120), font=fs)
        for j, a in enumerate(imgs):
            if a is not None:
                im.paste(Image.fromarray(cv2.resize(a, (T, T), interpolation=cv2.INTER_AREA)), (W0 + T * j, y))
            if cells and cells.get((i, j)):
                dr.text((W0 + T * j + 3, y + T - 13), cells[(i, j)][:22], fill=(255, 255, 0), font=fs, stroke_width=1, stroke_fill=(0, 0, 0))
    if head:
        dr.text((W0, H + T * len(rows) - 12), head, fill="gray", font=fs)
    im.save(path, quality=88)


def run(args):
    import torch

    from . import model as M
    from . import seg as S

    cfg = C.load_config()
    es = C.eval_set_dir()
    sets = json.loads((es / "sets.json").read_text())
    req = json.loads((es / "requests.json").read_text())
    st = sets[args.set]
    cat = V.catalogue()
    cmap = {c["id"]: c for c in cat["colors"]}
    smap = {s["id"]: s for s in cat["styles"]}
    tgt = MS.targets(cat["colors"])
    store = M.EmbedStore(C.prep_dir() / "embeds")
    need = {v["key"] for kind in req.values() for v in kind.values()}
    miss = need - store.keys()
    if miss:
        raise SystemExit(f"평가 지시문 값 {len(miss)}개가 없습니다 ({C.prep_dir() / 'embeds'}). 2_setup.sh의 지시문 값 단계를 실행하세요")
    dtype = C.pick_dtype(args.dtype or cfg["dtype"])
    if args.base:
        tag, lora = "base", None
    else:
        lora = Path(args.ckpt)
        if not (lora / "pytorch_lora_weights.safetensors").exists():
            raise SystemExit(f"LoRA 파일이 없습니다: {lora}")
        tag = lora.name
    out = Path(args.out) if args.out else C.runs_dir() / (args.run or cfg["name"]) / "eval" / f"{tag}-{args.set}"
    (out / "final").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    t0 = time.time()
    pipe, linfo = M.load_render_pipe(C.model_dir(cfg["distilled"]), dtype, lora, cfg["lora"]["rank"], cfg["lora"]["alpha"])
    m = S.load(C.segformer_ckpt())
    load_s = time.time() - t0
    secs = []

    def render(img, key):
        pe = store.get(key)[None].to("cuda", dtype)
        torch.cuda.synchronize()
        t = time.perf_counter()
        o = pipe(image=Image.fromarray(img), prompt_embeds=pe, height=512, width=512, num_inference_steps=4, guidance_scale=1.0,
                 generator=torch.Generator("cpu").manual_seed(args.seed)).images[0]
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t)
        return np.asarray(o.convert("RGB"))

    def keep(name, final, raw=None):
        Image.fromarray(final).save(out / "final" / f"{name}.jpg", quality=90)
        if raw is not None:
            Image.fromarray(raw).save(out / "raw" / f"{name}.jpg", quality=90)

    rows = {"length": [], "color": [], "dye": [], "style": [], "sharp": []}
    pics = {k: {} for k in rows}
    # ── 기장
    for pid in st["length"]:
        p = load_person(pid)
        for q in REQ_LEN:
            r = req["length"][q]
            gen = render(p["gray"], r["key"])
            new, _ = S.masks(m, gen)
            nh = MS.clean_hair(new)
            got, L = MS.length_class(nh, p["meta"]["chin"], p["meta"]["fh"])
            fin = I.paste_back(p["orig"], gen, nh, p["hair"], p["core"])
            keep(f"length__{pid}__{q}", fin)
            pics["length"][(pid, q)] = fin
            rows["length"].append({"pid": pid, "group": p["meta"]["group"], "req": q, "want": r["want"], "got": got, "L": round(L, 3),
                                   "gap": MS.class_gap(got, r["want"]), "gray_left": gray_left(gen, p["hole"] & ~nh)})
    # ── 스타일 + 색
    for pid in st["color"]:
        p = load_person(pid)
        for cid in st["colors"]:
            r = req["color"][cid]
            gen = render(p["gray"], r["key"])
            new, _ = S.masks(m, gen)
            nh = MS.clean_hair(new)
            reg = cv2.erode(nh.astype(np.uint8), I.ellipse(2)).astype(bool)
            row = {"pid": pid, "color": cid}
            if reg.sum() < 300:
                row.update({"rank": 99, "dE": 99.0, "no_hair": True})
            else:
                row.update(MS.score_color(MS.hair_color(gen, reg), cid, tgt))
                row["cls"] = MS.length_class(nh, p["meta"]["chin"], p["meta"]["fh"])[0]
            fin = I.paste_back(p["orig"], gen, nh, p["hair"], p["core"])
            keep(f"color__{pid}__{cid}", fin)
            pics["color"][(pid, cid)] = fin
            rows["color"].append(row)
    # ── 염색만 (원본 입력)
    for pid in st["dye"]:
        p = load_person(pid)
        old = p["hair"]
        core_old = cv2.erode(old.astype(np.uint8), I.ellipse(3)).astype(bool)
        far = ~I.dilate(old, 15)
        for cid in st["colors"]:
            r = req["dye"][cid]
            gen = render(p["orig"], r["key"])
            new, _ = S.masks(m, gen)
            reg = core_old & new
            if reg.sum() < 0.3 * core_old.sum():
                reg = core_old
            row = {"pid": pid, "color": cid, **MS.score_color(MS.hair_color(gen, reg), cid, tgt)}
            row["iou"] = round(float((old & new).sum() / max((old | new).sum(), 1)), 3)
            row["struct"] = MS.struct_corr(p["orig"], gen, core_old)
            row["outside"] = round(float(np.abs(gen.astype(np.float32) - p["orig"])[far].mean()), 2)
            fin = I.blend(p["orig"], gen, I.dye_region(old, new, p["core"]))
            keep(f"dye__{pid}__{cid}", fin)
            pics["dye"][(pid, cid)] = fin
            rows["dye"].append(row)
    # ── 스타일 이름 (그림)
    for pid in st["style"]:
        p = load_person(pid)
        for sid in st["styles"]:
            r = req["style"][sid]
            gen = render(p["gray"], r["key"])
            new, _ = S.masks(m, gen)
            nh = MS.clean_hair(new)
            fin = I.paste_back(p["orig"], gen, nh, p["hair"], p["core"])
            keep(f"style__{pid}__{sid}", fin)
            pics["style"][(pid, sid)] = fin
            rows["style"].append({"pid": pid, "style": sid, "tags": r["tags"], "cls": MS.length_class(nh, p["meta"]["chin"], p["meta"]["fh"])[0]})
    # ── 선명한 얼굴 (서비스 입력: 얼굴 그대로)
    for pid in st["sharp"]:
        p = load_person(pid)
        core, face = p["core"], p["face"]
        ys, xs = np.where(face)
        fh = max(ys.max() - ys.min(), 1)
        cy, cx = ys.mean(), xs.mean()
        band = np.zeros_like(face)
        band[ys.min():ys.max() + 1] = True
        ring = p["hole"] & I.dilate(face, 40)                                        # 얼굴 둘레에서 다시 그린 곳 (이마 · 귀 · 목)
        _, f0 = S.masks(m, p["orig"])
        base_blur = MS.blur_share(p["orig"], f0 & I.dilate(face, 40) & ~face)          # 원본 사진의 얼굴 둘레 피부 (견줄 기준)
        for q in REQ_LEN:
            r = req["length"][q]
            gen = render(p["gray"], r["key"])
            new, fseg = S.masks(m, gen)
            nh = MS.clean_hair(new, p["orig"])
            f = S.main_component(fseg) if fseg.any() else fseg
            fb = f & band
            iou = float((fb & face).sum() / max((fb | face).sum(), 1))
            if f.any():
                fy, fx = np.where(fb if fb.any() else f)
                off = float(np.hypot(fy.mean() - cy, fx.mean() - cx) / fh)
            else:
                off = float("nan")
            fin = I.paste_back(p["orig"], gen, nh, p["hair"], core)
            keep(f"sharp__{pid}__{q}", fin, gen)
            pics["sharp"][(pid, q)] = (fin, gen)
            new_skin = f & ring & ~nh                                                  # 새로 그린 피부 (SegFormer가 얼굴로 본 곳)
            rows["sharp"].append({"pid": pid, "req": q, "face_found": bool(f.any()), "face_iou": round(iou, 3), "center_off": round(off, 3),
                                  "blur_new_skin_raw": MS.blur_share(gen, new_skin), "blur_new_skin_final": MS.blur_share(fin, new_skin),
                                  "blur_in_face_raw": MS.blur_share(gen, core), "blur_orig_skin": base_blur,
                                  "gray_left": gray_left(gen, p["hole"] & ~nh),
                                  "cls": MS.length_class(nh, *I.chin_and_height(p["meta"]["box"]))[0]})

    # ── 요약
    def med(v):
        v = [x for x in v if x is not None and x == x]
        return round(float(np.median(v)), 3) if v else None

    lr = rows["length"]
    shorten = [r for r in lr if r["group"] == "long" and r["req"] in ("very_short", "bob")]
    lengthen = [r for r in lr if r["group"] == "short" and r["req"] in ("bob", "long")]
    summ = {"set": args.set, "ckpt": str(lora) if lora else "base (LoRA 없음)", "lora_loaded": linfo, "dtype": str(dtype).replace("torch.", ""),
            "gpu": torch.cuda.get_device_name(0), "images": len(secs), "sec_per_image": med(secs[1:] if len(secs) > 1 else secs), "load_sec": round(load_s, 1),
            "length": {"n": len(lr), "exact": sum(r["gap"] == 0 for r in lr), "within1": sum(r["gap"] is not None and abs(r["gap"]) <= 1 for r in lr),
                       "by_req": {q: {"n": sum(r["req"] == q for r in lr), "exact": sum(r["req"] == q and r["gap"] == 0 for r in lr),
                                      "got": {c: sum(r["req"] == q and r["got"] == c for r in lr) for c in MS.LENGTH_ORDER + ["none"]}} for q in REQ_LEN},
                       "shorten": {"n": len(shorten), "exact": sum(r["gap"] == 0 for r in shorten), "shorter_than_own": sum(r["gap"] is not None and r["gap"] <= 1 for r in shorten)},
                       "lengthen": {"n": len(lengthen), "exact": sum(r["gap"] == 0 for r in lengthen), "within1": sum(r["gap"] is not None and abs(r["gap"]) <= 1 for r in lengthen)}}}
    for k in ("color", "dye"):
        rr = rows[k]
        ch = [r for r in rr if r.get("chromatic")]
        dh = [r["dh"] for r in ch if r.get("dh") is not None]
        s_ = {"n": len(rr), "top1": sum(r["rank"] == 1 for r in rr), "top3": sum(r["rank"] <= 3 for r in rr), "chromatic": len(ch),
              "no_color": sum(bool(r.get("no_color")) for r in ch), "hue_within_30": sum(x <= 30 for x in dh), "hue_err_median": med(dh)}
        if k == "color":
            s_.update({"no_hair": sum(bool(r.get("no_hair")) for r in rr), "bob": sum(r.get("cls") == "CHIN_LENGTH" for r in rr)})
        else:
            s_.update({"iou_median": med([r["iou"] for r in rr]), "struct_median": med([r["struct"] for r in rr]), "outside_median": med([r["outside"] for r in rr])})
        summ[k] = s_
    sr = rows["sharp"]
    summ["sharp"] = {"n": len(sr), "face_found": sum(r["face_found"] for r in sr), "face_iou_median": med([r["face_iou"] for r in sr]),
                     "face_iou_below_0.5": sum(r["face_iou"] < 0.5 for r in sr), "center_off_median": med([r["center_off"] for r in sr]),
                     "blur_new_skin_raw_median": med([r["blur_new_skin_raw"] for r in sr]), "blur_new_skin_final_median": med([r["blur_new_skin_final"] for r in sr]),
                     "blur_in_face_raw_median": med([r["blur_in_face_raw"] for r in sr]), "blur_orig_skin_median": med([r["blur_orig_skin"] for r in sr]),
                     "gray_left_median": med([r["gray_left"] for r in sr])}
    summ["length"]["gray_left_median"] = med([r["gray_left"] for r in lr])
    summ["style"] = {"n": len(rows["style"]), "cls": {c: sum(r["cls"] == c for r in rows["style"]) for c in MS.LENGTH_ORDER + ["none"]}}
    summ["seconds"] = round(time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── 그림
    sw = {c["id"]: MS.hex_rgb(c["hexCode"]) for c in cat["colors"]}
    if pics["length"]:
        grid = [(f"{pid}\n{load_person(pid)['meta']['group']}", [load_person(pid)["orig"]] + [pics["length"][(pid, q)] for q in REQ_LEN]) for pid in st["length"]]
        cells = {(i, j + 1): next(r["got"] for r in lr if r["pid"] == pid and r["req"] == q) for i, pid in enumerate(st["length"]) for j, q in enumerate(REQ_LEN)}
        sheet(out / "sheet_length.jpg", grid, ["original", "very short", "bob", "long"], cells, T=160)
    for k, kind in (("color", "color"), ("dye", "dye")):
        if pics[k]:
            grid = [(pid, ([load_person(pid)["orig"]] if k == "dye" else []) + [pics[k][(pid, c)] for c in st["colors"]]) for pid in st[k]]
            names = (["original"] if k == "dye" else []) + [cmap[c]["modelTag"].removesuffix(" hair") for c in st["colors"]]
            swl = ([None] if k == "dye" else []) + [sw[c] for c in st["colors"]]
            cells = {}
            for i, pid in enumerate(st[k]):
                for j, c in enumerate(st["colors"]):
                    r = next(r for r in rows[k] if r["pid"] == pid and r["color"] == c)
                    cells[(i, j + (1 if k == "dye" else 0))] = f"#{r['rank']}" + (f" IoU{r['iou']:.2f}" if k == "dye" else "")
            sheet(out / f"sheet_{kind}.jpg", grid, names, cells, T=112, swatches=swl)
    if pics["style"]:
        grid = [(pid, [pics["style"][(pid, s)] for s in st["styles"]]) for pid in st["style"]]
        sheet(out / "sheet_style.jpg", grid, [smap[s]["modelTag"] for s in st["styles"]], {}, T=112)
    if pics["sharp"]:
        grid = [(pid, [load_person(pid)["orig"]] + [pics["sharp"][(pid, q)][0] for q in REQ_LEN] + [pics["sharp"][(pid, q)][1] for q in REQ_LEN]) for pid in st["sharp"]]
        sheet(out / "sheet_sharp.jpg", grid, ["original", "very short", "bob", "long", "raw: very short", "raw: bob", "raw: long"], {}, T=150)
    L = summ["length"]
    digest = (f"요약 {tag}-{args.set} · 기장 정확 {L['exact']}/{L['n']} (줄이기 {L['shorten']['exact']}/{L['shorten']['n']} · 늘이기 {L['lengthen']['exact']}/{L['lengthen']['n']})"
              f" · 색 3등 안 {summ['color']['top3']}/{summ['color']['n']} · 염색 3등 안 {summ['dye']['top3']}/{summ['dye']['n']} · 염색 IoU {summ['dye'].get('iou_median')}"
              f" · 선명 얼굴 겹침 {summ['sharp']['face_iou_median']} · 새 피부 흐림 {summ['sharp']['blur_new_skin_raw_median']}"
              f" (원본 {summ['sharp']['blur_orig_skin_median']}) · 회색 남음 {summ['length']['gray_left_median']}/{summ['sharp']['gray_left_median']}"
              f" · 장당 {summ['sec_per_image']}초 · {summ['seconds']}초")
    log(f"결과 → {out}")
    log(digest)
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python eval.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="LoRA 저장본 폴더 (pytorch_lora_weights.safetensors가 든 곳)")
    g.add_argument("--base", action="store_true", help="LoRA 없이 (기본 모델 기준값)")
    ap.add_argument("--set", default="quick", choices=["quick", "full", "smoke"])
    ap.add_argument("--run", help="결과를 둘 학습 이름 (기본 config.json의 name)")
    ap.add_argument("--out", help="결과 폴더를 직접 지정")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16"])
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
