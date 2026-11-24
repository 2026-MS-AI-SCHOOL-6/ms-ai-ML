#!/usr/bin/env python
"""저장본이 기본 모델보다 얼마나 '뭉개졌는지' — T4 서비스 조건으로 견준다 (2026-11-16)

같은 입력 · 같은 씨앗으로 기본 모델(LoRA 없음)과 저장본(LoRA를 fp16 가중치에 합침)을 그려 결과끼리 견준다.
지표는 대부분 "저장본 ÷ 기본 모델": 1이면 같고, 1보다 작으면 저장본 쪽이 더 뭉개졌다(잔무늬 · 경계 · 채도가 줄었다).

T4 조건 (Ref ML 서버 v2 문서 + 사용자 결정 2026-11-16)
  - VRAM: 이 프로세스가 쓸 수 있는 양을 15.56GiB로 막는다 (설계 문서의 T4 실측, ECC 꺼짐). SegFormer와 klein을 함께 상주
  - 정밀도: transformer fp16 저장 · fp16 계산 (서버 코드의 fp8 저장은 쓰지 않음 — fp16이 되는지 이 스크립트로 잰다)
            LoRA는 서버 painter와 같은 순서: CPU에서 fp16 가중치에 합친 뒤(fuse) GPU로. VAE는 fp32로 디코딩
  - T4(sm75)에 없는 것은 끈다: flash attention · cuDNN attention · TF32
  - 입력 규칙 · 되붙이기: 키트 inputs.py (학습과 같음), 지시문: 학습 틀 (미리 계산한 지시문 값을 fp16으로)
  - 씨앗: CPU 난수 0 (키트 평가와 같음. 서버는 CUDA 난수라 기기마다 잡음이 다를 수 있다)
시험 (eval_set, 학습에 없는 사람)
  length    K-Hairstyle × 아주 짧게 · 단발 · 롱   → 머릿결 · 머리 경계 · 새로 그린 배경
  color     스타일 + 색 19                        → 머릿결 · 머리 경계 · 머리색 채도 · 3등 안
  dye       염색만 19색 (K-Hairstyle)              → 잔머리 · 머리선 · 물든 정도 · 결 유지 · 채도
  sharp     선명한 얼굴 × 3요청 (서비스 입력)        → 얼굴 디테일 · 새 피부 흐림 · 회색 남음 · 머릿결
  sharpdye  선명한 얼굴 × 염색 7색 (서비스의 '염색만') → 잔머리 · 얼굴 디테일 · 머릿결 · 채도
실행 (키트 venv):  /nvme/lora4b/venv/bin/python tools/check_smudge.py [--ckpt <저장본 폴더>] [--set quick|full|smoke]
결과: runs/lora4b/smudge/<저장본>-<세트>/ (summary.json · rows.json · sheet_<시험>.jpg)
      기본 모델 그림은 runs/lora4b/smudge/base_cache/<설정 해시>/ 에 두고, 다음 저장본부터는 다시 쓴다
"""
import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from hairlora import inputs as I  # noqa: E402
from hairlora import measure as MS  # noqa: E402
from hairlora import model as M  # noqa: E402
from hairlora import paths as C  # noqa: E402
from hairlora import seg as S  # noqa: E402
from hairlora import vocab as V  # noqa: E402
from hairlora.evaluate import REQ_LEN, gray_left, load_person  # noqa: E402

GiB = 2**30
T4_USABLE_GIB = 15.56        # ML 서버 아키텍처.md: T4에서 쓸 수 있는 양 (ECC 꺼짐)
T4_CONTEXT_GIB = 0.12        # 같은 문서의 CUDA 기본 몫
SHARPDYE_TAGS = ("blonde hair", "ash beige hair", "ash gray hair", "mint ash hair", "coral pink hair", "cherry red hair",
                 "deep violet hair")
DYE_KINDS, STYLE_KINDS = ("dye", "sharpdye"), ("length", "color", "sharp")
KINDS = ("length", "color", "dye", "sharp", "sharpdye")
DROP = 0.85                  # 저장본 ÷ 기본 모델이 이보다 작으면 "뚜렷이 뭉개짐"으로 센다
RATIOS = ("hair_tex", "edge", "bg_tex", "face_keep", "chroma", "coverage")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- T4 조건
def t4_conditions(cap_gib):
    torch.backends.cuda.enable_flash_sdp(False)          # sm75에는 flash attention이 없다
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False        # TF32도 Ampere부터
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gib * GiB / total), 0)
    return total


def load_pipe(cfg, lora_file=None):
    """서버 painter와 같은 순서: transformer fp16 · VAE fp32를 CPU에 올림 → (LoRA를 CPU에서 합침) → GPU로"""
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel

    md = Path(C.model_dir(cfg["distilled"]))
    tr = Flux2Transformer2DModel.from_pretrained(str(md / "transformer"), dtype=torch.float16)
    vae = AutoencoderKLFlux2.from_pretrained(str(md / "vae"), dtype=torch.float32)
    pipe = Flux2KleinPipeline.from_pretrained(str(md), transformer=tr, vae=vae, text_encoder=None, tokenizer=None)
    info = None
    if lora_file:
        pipe.load_lora_weights(str(lora_file), adapter_name="hair")
        pc = pipe.transformer.peft_config["hair"]
        r, a = int(pc.r), float(pc.lora_alpha)
        fix = (cfg["lora"]["alpha"] / cfg["lora"]["rank"]) / (a / r)          # 파일에 적힌 세기가 학습과 같으면 1
        pipe.fuse_lora(lora_scale=1.0 * fix)                                   # 서버 PAINT_LORA_SCALE=1.0
        pipe.unload_lora_weights()
        info = {"file_r": r, "file_alpha": a, "scale_fix": round(fix, 4)}
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe, info


def render(pipe, img, emb, seed):
    """서버 painter.paint와 같은 길: latent로 받아 fp32 VAE로 디코딩. → (그림, latent가 유한한가)"""
    with torch.inference_mode():
        g = torch.Generator("cpu").manual_seed(seed)
        lat = pipe(image=[Image.fromarray(img)], prompt_embeds=emb, height=512, width=512, num_inference_steps=4,
                   guidance_scale=1.0, generator=g, output_type="latent").images
        ok = bool(torch.isfinite(lat).all())
        dec = pipe.vae.decode(lat.to(torch.float32), return_dict=False)[0]
        out = pipe.image_processor.postprocess(dec, output_type="pil")[0]
    return np.asarray(out.convert("RGB")), ok


def free_pipe(pipe):
    """파이프라인을 GPU에서 확실히 내린다. diffusers 파이프라인은 순환 참조가 있어 del만으로는 GPU 메모리가 남는다"""
    pipe.to("cpu")
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return round(torch.cuda.memory_allocated() / GiB, 2)


def eval_running():
    """학습의 저장 때 평가(eval.py --ckpt …)가 도는 중인가 (그동안은 기다려 학습을 늦추지 않는다)"""
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                cmd = (p / "cmdline").read_bytes()
            except OSError:
                continue
            if b"eval.py" in cmd and b"--ckpt" in cmd:
                return True
    return False


# ---------------------------------------------------------------- 시험 목록
def build_items(set_name):
    es = C.eval_set_dir()
    st = json.loads((es / "sets.json").read_text())[set_name]
    req = json.loads((es / "requests.json").read_text())
    tag2id = {c["modelTag"]: c["id"] for c in V.catalogue()["colors"]}
    sharp_colors = st["colors"] if set_name == "full" else [tag2id[t] for t in SHARPDYE_TAGS]
    items = []
    add = lambda kind, pid, rq, key: items.append({"kind": kind, "pid": pid, "req": rq, "key": key,      # noqa: E731
                                                   "name": f"{kind}__{pid}__{rq}"})
    for pid in st["length"]:
        for q in REQ_LEN:
            add("length", pid, q, req["length"][q]["key"])
    for pid in st["color"]:
        for cid in st["colors"]:
            add("color", pid, cid, req["color"][cid]["key"])
    for pid in st["dye"]:
        for cid in st["colors"]:
            add("dye", pid, cid, req["dye"][cid]["key"])
    for pid in st["sharp"]:
        for q in REQ_LEN:
            add("sharp", pid, q, req["length"][q]["key"])
    for pid in st["sharp"]:
        for cid in sharp_colors:
            add("sharpdye", pid, cid, req["dye"][cid]["key"])
    return items


# ---------------------------------------------------------------- 한 단계 (기본 모델 또는 저장본)
def run_phase(tag, pipe, segm, store, items, persons, args, cache=None):
    outs, fails, secs, waited = {}, 0, [], 0.0
    torch.cuda.reset_peak_memory_stats()
    for i, it in enumerate(items):
        p = persons[it["pid"]]
        t_w = time.time()
        while eval_running():
            time.sleep(5)
        waited += time.time() - t_w
        inp = p["orig"] if it["kind"] in DYE_KINDS else p["gray"]
        emb = store.get(it["key"])[None].to("cuda", torch.float16)
        t = time.perf_counter()
        raw, ok = render(pipe, inp, emb, args.seed)
        new, face = S.masks(segm, raw)                                    # 서비스처럼 그린 뒤 새 머리를 찾는다
        secs.append(time.perf_counter() - t)
        fails += not ok
        outs[it["name"]] = (raw, new, face)
        if cache is not None:
            Image.fromarray(raw).save(cache / f"{it['name']}.png")
        if (i + 1) % 25 == 0 or i + 1 == len(items):
            log(f"  {tag}: {i + 1}/{len(items)} · 장당 {np.median(secs):.2f}초 · inf/NaN {fails}")
        if args.pause > 0:
            time.sleep(args.pause)
    peak = {"peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GiB, 2),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GiB, 2),
            "nonfinite": fails, "sec_per_image_a100": round(float(np.median(secs)), 3), "waited_for_eval_s": round(waited)}
    return outs, peak


def masks_from_cache(segm, items, cache):
    outs = {}
    for it in items:
        raw = np.asarray(Image.open(cache / f"{it['name']}.png").convert("RGB"))
        new, face = S.masks(segm, raw)
        outs[it["name"]] = (raw, new, face)
    return outs


# ---------------------------------------------------------------- 재기
def erode(m, r):
    return cv2.erode(m.astype(np.uint8), I.ellipse(r)).astype(bool)


def tex_mean(img, mask):
    return float(MS.texture(img)[mask].mean()) if mask.sum() >= 200 else None


def grad_mean(img, mask):
    if mask.sum() < 200:
        return None
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))[mask].mean())


def dE(a, b):
    return np.linalg.norm(MS.lab_img(a) - MS.lab_img(b), axis=-1)


def analyze(items, persons, outs, tgt):
    rows, vis = [], {}
    for it in items:
        k, p = it["kind"], persons[it["pid"]]
        orig, old, core = p["orig"], p["hair"], p["core"]
        row = {"kind": k, "pid": it["pid"], "req": it["req"]}
        vv = {}
        for v in ("base", "lora"):
            raw, new, fseg = outs[v][it["name"]]
            nh = MS.clean_hair(new, orig) if k == "sharp" else MS.clean_hair(new) if k in ("length", "color") else new
            fin = I.blend(orig, raw, I.dye_region(old, new, core)) if k in DYE_KINDS else I.paste_back(orig, raw, nh, old, core)
            vv[v] = {"raw": raw, "fin": fin, "nh": nh}
            row[f"{v}_hair_tex"] = tex_mean(raw, erode(nh, 3))                                  # 머릿결 잔무늬
            row[f"{v}_edge"] = grad_mean(raw, I.dilate(nh, 2) & ~erode(nh, 2))                  # 머리 경계 선명도
            if k in STYLE_KINDS:
                row[f"{v}_bg_tex"] = tex_mean(raw, p["hole"] & ~I.dilate(nh, 4) & ~core)        # 새로 그린 배경 · 옷
            if k in ("sharp", "sharpdye"):
                ft = tex_mean(orig, core)
                fr = tex_mean(raw, core)
                row[f"{v}_face_keep"] = fr / ft if ft and fr is not None else None              # 얼굴 잔무늬 ÷ 원본
            if k == "sharp":
                row[f"{v}_gray"] = gray_left(raw, p["hole"] & ~nh)
                f = S.main_component(fseg) if fseg.any() else fseg
                row[f"{v}_blur_skin"] = MS.blur_share(raw, f & p["hole"] & I.dilate(p["face"], 40) & ~nh)
            if k == "color":
                reg = erode(nh, 2)
                if reg.sum() >= 300:
                    sc = MS.score_color(MS.hair_color(raw, reg), it["req"], tgt)
                    row[f"{v}_rank"], row[f"{v}_chroma"] = sc["rank"], sc["C"]
            if k in DYE_KINDS:
                core_old = erode(old, 3)
                reg = core_old & new
                if reg.sum() < 0.3 * core_old.sum():
                    reg = core_old
                sc = MS.score_color(MS.hair_color(raw, reg), it["req"], tgt)
                row[f"{v}_rank"], row[f"{v}_chroma"] = sc["rank"], sc["C"]
                row[f"{v}_coverage"] = float((dE(raw, orig)[core_old] > 10).mean()) if core_old.any() else None
                row[f"{v}_struct"] = MS.struct_corr(orig, raw, core_old)
        if k in DYE_KINDS:                                                                         # 잔머리 · 머리선
            db, dl = dE(vv["base"]["raw"], orig), dE(vv["lora"]["raw"], orig)
            H = old | vv["base"]["nh"]
            ring = I.dilate(H, 24) & ~I.dilate(H, 2) & ~core
            n_old = max(int(old.sum()), 1)
            row["undyed_near"] = round(float((ring & (db > 15) & (dl < 5)).sum() / n_old), 5)      # 기본은 물들였는데 저장본은 그대로
            row["extra_near"] = round(float((ring & (dl > 15) & (db < 5)).sum() / n_old), 5)       # 저장본만 바꾼 곳 (번짐)
        for f in RATIOS:
            b, l = row.get(f"base_{f}"), row.get(f"lora_{f}")
            if b is not None and l is not None and b > 1e-6:
                row[f"r_{f}"] = round(l / b, 4)
        row["lora_vs_base_mean_abs"] = round(float(np.abs(vv["lora"]["raw"].astype(np.float32) - vv["base"]["raw"]).mean()), 2)
        for kk in list(row):
            if isinstance(row[kk], float):
                row[kk] = round(row[kk], 4)
        rows.append(row)
        vis[it["name"]] = vv
    return rows, vis


def q(v, pct):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.percentile(v, pct)), 4) if v else None


def summarize(rows):
    out = {}
    for k in KINDS:
        rs = [r for r in rows if r["kind"] == k]
        if not rs:
            continue
        s = {"n": len(rs), "lora_vs_base_mean_abs_median": q([r["lora_vs_base_mean_abs"] for r in rs], 50)}
        for f in RATIOS:
            vals = [r.get(f"r_{f}") for r in rs if r.get(f"r_{f}") is not None]
            if vals:
                s[f] = {"median": q(vals, 50), "p10": q(vals, 10), f"share_below_{DROP}": round(float(np.mean(np.array(vals) < DROP)), 3)}
        for f in ("gray", "blur_skin", "struct"):
            b = [r.get(f"base_{f}") for r in rs]
            l = [r.get(f"lora_{f}") for r in rs]
            if any(x is not None for x in b):
                s[f] = {"base_median": q(b, 50), "lora_median": q(l, 50)}
        if any("base_rank" in r for r in rs):
            s["top3"] = {"base": sum(r.get("base_rank", 99) <= 3 for r in rs), "lora": sum(r.get("lora_rank", 99) <= 3 for r in rs)}
        for f in ("undyed_near", "extra_near"):
            if any(f in r for r in rs):
                s[f] = {"median": q([r.get(f) for r in rs], 50), "p90": q([r.get(f) for r in rs], 90)}
        out[k] = s
    return out


def bf16_check(items, vis):
    """fp16 기본 모델 vs A100 bf16 기본 모델(base-full, 같은 씨앗)의 되붙인 결과 차이 (fp16이 bf16만큼 그리는지)"""
    d = C.runs_dir() / "lora4b" / "eval" / "base-full" / "final"
    diffs = []
    for it in items:
        f = d / f"{it['name']}.jpg"
        if it["kind"] in KINDS[:4] and f.exists():
            ref = np.asarray(Image.open(f).convert("RGB")).astype(np.float32)
            diffs.append(float(np.abs(vis[it["name"]]["base"]["fin"].astype(np.float32) - ref).mean()))
    return {"n": len(diffs), "mean_abs_median": q(diffs, 50), "mean_abs_p90": q(diffs, 90)}


def sheets(items, rows, vis, persons, out, T=200, Z=100, per=8):
    by = {r["kind"] + "__" + r["pid"] + "__" + r["req"]: r for r in rows}
    for k in KINDS:
        its = [it for it in items if it["kind"] == k]
        if not its:
            continue
        score = [min(by[it["name"]].get("r_hair_tex") or 9, by[it["name"]].get("r_edge") or 9) for it in its]
        pick = [its[i] for i in np.argsort(score)[:per]]                              # 저장본이 가장 뭉개진 쪽부터
        cols = ["original", "base (no LoRA)", "LoRA", "zoom 2x base raw", "zoom 2x LoRA raw"]
        sheet = Image.new("RGB", (T * len(cols), 18 + len(pick) * (T + 16)), "white")
        dr = ImageDraw.Draw(sheet)
        for j, c in enumerate(cols):
            dr.text((j * T + 3, 3), c, fill="black")
        for i, it in enumerate(pick):
            r, vv, orig = by[it["name"]], vis[it["name"]], persons[it["pid"]]["orig"]
            y0 = 18 + i * (T + 16)
            dr.text((3, y0 + 2), f"{it['name']} | hair tex x{r.get('r_hair_tex')} edge x{r.get('r_edge')} bg x{r.get('r_bg_tex')} "
                    f"face x{r.get('r_face_keep')} chroma x{r.get('r_chroma')} undyed {r.get('undyed_near')}", fill="black")
            region = I.dilate(vv["base"]["nh"] | vv["lora"]["nh"], 4)
            diff = cv2.blur(np.abs(vv["lora"]["raw"].astype(np.float32) - vv["base"]["raw"]).sum(-1), (31, 31)) * region
            cy, cx = np.unravel_index(int(np.argmax(diff)), diff.shape) if diff.any() else (256, 256)
            zy, zx = int(np.clip(cy - Z // 2, 0, 512 - Z)), int(np.clip(cx - Z // 2, 0, 512 - Z))
            up = lambda a: cv2.resize(a[zy:zy + Z, zx:zx + Z], (T, T), interpolation=cv2.INTER_NEAREST)   # noqa: E731
            rs = lambda a: cv2.resize(a, (T, T), interpolation=cv2.INTER_AREA)                         # noqa: E731
            for j, a in enumerate([rs(orig), rs(vv["base"]["fin"]), rs(vv["lora"]["fin"]), up(vv["base"]["raw"]), up(vv["lora"]["raw"])]):
                sheet.paste(Image.fromarray(a), (j * T, y0 + 16))
        sheet.save(out / f"sheet_{k}.jpg", quality=90)


def latest_ckpt(run):
    steps = sorted(p for p in (run / "lora").glob("step-*") if (p / "pytorch_lora_weights.safetensors").exists())
    if steps:
        return steps[-1]
    return run / "lora" / "final"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default=None, help="저장본 폴더 (기본: runs/lora4b/lora의 가장 최근 step)")
    ap.add_argument("--set", default="quick", choices=("quick", "full", "smoke"))
    ap.add_argument("--vram-gib", type=float, default=T4_USABLE_GIB)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.3, help="그림 사이에 쉬는 초 (학습 GPU 부담 줄이기)")
    ap.add_argument("--n", type=int, default=0, help="시험 수를 줄여 점검할 때 (0 = 전부)")
    ap.add_argument("--no-cache", action="store_true", help="기본 모델 그림을 캐시에서 쓰지 않고 다시 그린다")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t_all = time.time()
    cfg = C.load_config()
    run = C.runs_dir() / cfg["name"]
    ckpt = Path(args.ckpt) if args.ckpt else latest_ckpt(run)
    lora_file = ckpt / "pytorch_lora_weights.safetensors"
    if not lora_file.exists():
        raise SystemExit(f"LoRA 파일이 없습니다: {lora_file}")
    out = Path(args.out) if args.out else run / "smudge" / f"{ckpt.name}-{args.set}"
    out.mkdir(parents=True, exist_ok=True)

    items = build_items(args.set)
    if args.n:
        items = [items[int(i)] for i in np.linspace(0, len(items) - 1, min(args.n, len(items))).round()]
    persons = {pid: load_person(pid) for pid in {it["pid"] for it in items}}
    tgt = MS.targets(V.catalogue()["colors"])
    store = M.EmbedStore(C.prep_dir() / "embeds")

    total = t4_conditions(args.vram_gib)
    setting = {"dtype": "float16", "vae": "float32", "flash_sdp": False, "tf32": False, "seed": args.seed, "steps": 4, "size": 512,
               "template": "train", "input_rule": "kit inputs.py", "generator": "cpu", "set": args.set, "n": args.n,
               "model": str(C.model_dir(cfg["distilled"]))}
    h = hashlib.sha1(json.dumps(setting, sort_keys=True).encode()).hexdigest()[:10]
    cache = run / "smudge" / "base_cache" / h
    have = cache.exists() and not args.no_cache and all((cache / f"{it['name']}.png").exists() for it in items)
    log(f"저장본 {ckpt.name} · 시험 {len(items)}개 · T4 조건: VRAM 상한 {args.vram_gib}GiB (이 GPU {total / GiB:.1f}GiB) · fp16 · "
        f"flash/TF32 끔 · 기본 모델 {'캐시 다시 씀' if have else '새로 그림'} ({cache})")

    t0 = time.time()
    segm = S.load(C.segformer_ckpt())
    feas = {"cap_gib": args.vram_gib, "segformer_resident_gib": round(torch.cuda.memory_allocated() / GiB, 2)}
    outs = {}
    if have:
        outs["base"] = masks_from_cache(segm, items, cache)
        feas["base"] = json.loads((cache / "manifest.json").read_text()).get("base_phase")
    else:
        cache.mkdir(parents=True, exist_ok=True)
        pipe, _ = load_pipe(cfg)
        feas["base"] = {"resident_gib": round(torch.cuda.memory_allocated() / GiB, 2), "load_s": round(time.time() - t0)}
        outs["base"], pk = run_phase("기본 모델", pipe, segm, store, items, persons, args, cache)
        feas["base"].update(pk)
        (cache / "manifest.json").write_text(json.dumps({"setting": setting, "base_phase": feas["base"]}, ensure_ascii=False, indent=1))
        left = free_pipe(pipe)
        del pipe
        log(f"기본 모델을 내림 → GPU {left}GiB 남음 (SegFormer만 있어야 함)")
    t1 = time.time()
    pipe, linfo = load_pipe(cfg, lora_file)
    feas["lora"] = {"resident_gib": round(torch.cuda.memory_allocated() / GiB, 2), "load_s": round(time.time() - t1), "lora": linfo}
    outs["lora"], pk = run_phase("저장본", pipe, segm, store, items, persons, args)
    feas["lora"].update(pk)
    free_pipe(pipe)
    del pipe, segm
    gc.collect()
    torch.cuda.empty_cache()

    peaks = [x.get("peak_reserved_gib") for x in (feas.get("base") or {}, feas["lora"]) if x and x.get("peak_reserved_gib")]
    feas["t4_total_peak_gib"] = round(max(peaks) + T4_CONTEXT_GIB, 2) if peaks else None
    feas["fits_t4"] = feas["t4_total_peak_gib"] is not None and feas["t4_total_peak_gib"] <= T4_USABLE_GIB
    feas["nonfinite_total"] = sum((x or {}).get("nonfinite", 0) for x in (feas.get("base"), feas["lora"]))

    rows, vis = analyze(items, persons, outs, tgt)
    summ = {"ckpt": str(ckpt), "set": args.set, "n_items": len(items), "setting": setting, "t4_fp16": feas,
            "fp16_vs_bf16_base": bf16_check(items, vis), "by_kind": summarize(rows), "seconds": round(time.time() - t_all)}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    sheets(items, rows, vis, persons, out)

    log(f"끝 · {summ['seconds']}초 → {out}")
    log(f"T4 fp16: 최대 {feas['t4_total_peak_gib']}GiB (T4 기본 몫 {T4_CONTEXT_GIB} 포함) / {T4_USABLE_GIB} → "
        f"{'들어감' if feas['fits_t4'] else '안 들어감'} · inf/NaN {feas['nonfinite_total']} · LoRA {linfo}")
    log(f"fp16 vs bf16 기본 모델 (되붙인 결과 평균 화소 차): {summ['fp16_vs_bf16_base']}")
    for k, s in summ["by_kind"].items():
        parts = [f"{f} {s[f]['median']}(10%점 {s[f]['p10']}, <{DROP} {s[f][f'share_below_{DROP}']})" for f in RATIOS if f in s]
        extra = {f: s[f] for f in ("gray", "blur_skin", "struct", "top3", "undyed_near", "extra_near") if f in s}
        log(f"[{k}] n {s['n']} · " + " · ".join(parts) + (f" · {extra}" if extra else ""))


if __name__ == "__main__":
    main()
