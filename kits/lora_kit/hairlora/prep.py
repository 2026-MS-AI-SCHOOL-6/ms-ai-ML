"""2_setup.sh가 부르는 준비 단계 (파이썬):  python -m hairlora.prep <단계> [--smoke]

  download Hugging Face에서 기본판(학습) · 증류판(평가 · 염색 쌍 · 지시문 값) 받기
  index    학습 · 검증 목록, 염색 쌍 후보 (CPU)
  segment  SegFormer로 학습 · 검증 사진의 머리카락을 미리 계산 (GPU)
  embed    지시문 → 글 인코더 출력을 미리 계산 (학습 · 검증 · 염색 19 · 평가 지시문, GPU)
  dye      염색 쌍 만들기: 기본 증류판 4B(LoRA 없음)로 염색 → 모양 · 색으로 거름 → 머리 자리만 가져온 정답 (GPU)
  check    학습 쌍 · 염색 쌍 점검 그림과 숫자 (CPU)
--smoke: config.json의 setup_smoke 값만큼만 준비한다 (작은 GPU에서 키트를 점검할 때)
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import data as D
from . import inputs as I
from . import paths as C
from . import vocab as V
from .paths import log


def _limits(args):
    return C.setup_limits(args.smoke)


# ---------------------------------------------------------------- download
BASE_FILES = ["*.json", "*.txt", "transformer/*", "vae/*", "scheduler/*"]                                   # 학습: 그리기 본체 · VAE · 스케줄러
DISTILLED_FILES = ["*.json", "*.txt", "transformer/*", "vae/*", "scheduler/*", "text_encoder/*", "tokenizer/*"]   # 평가 · 염색 쌍 · 지시문 값


def cmd_download(cfg, args):
    """Hugging Face에서 모델 받기. 4B 두 저장소는 동의가 필요 없어 토큰 없이 받는다 (local.env를 읽지 않는다)"""
    from huggingface_hub import snapshot_download

    hf = C.hf_dir()
    hf.mkdir(parents=True, exist_ok=True)
    for role, repo, pats in (("기본판 (학습)", cfg["base"], BASE_FILES), ("증류판 (평가 · 염색 쌍 · 지시문 값)", cfg["distilled"], DISTILLED_FILES)):
        if Path(repo).is_dir():
            log(f"{role}: 폴더를 그대로 씁니다 → {repo}")
            continue
        t = time.time()
        p = Path(snapshot_download(repo, cache_dir=str(hf), allow_patterns=pats, max_workers=8))
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        log(f"{role}: {repo} → {p} · {size / 1e9:.1f} GB · {time.time() - t:.0f}초")
        C.model_dir(repo)                       # 받은 판을 찾을 수 있는지


# ---------------------------------------------------------------- index
def _balanced(t, n, seed):
    """기장 × 성별 묶음마다 고르게 n장 (씨앗 고정)"""
    if n is None or n >= len(t):
        return t.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    groups = [g.sample(frac=1, random_state=int(rng.integers(1 << 30))) for _, g in t.groupby(["length", "sex"], sort=True)]
    out, k = [], 0
    while len(out) < n:
        for g in groups:
            if k < len(g):
                out.append(g.iloc[k])
                if len(out) >= n:
                    break
        k += 1
    return pd.DataFrame(out).reset_index(drop=True)


def cmd_index(cfg, args):
    root, prep = C.data_root(), C.prep_dir()
    prep.mkdir(parents=True, exist_ok=True)
    lim = _limits(args)
    voc = V.Vocab(root)
    workers = min(16, os.cpu_count() or 4)
    t0 = time.time()
    tr, bad_tr = D.check_labels(D.read_split(root, "train", voc), root, workers)
    va, bad_va = D.check_labels(D.read_split(root, "val", voc), root, workers)
    if lim.get("train"):
        tr = D.evenly(tr, lim["train"])
    if lim.get("val"):
        va = D.evenly(va, lim["val"])
    dc = cfg["dye"]
    dye_tr = _balanced(tr, lim.get("dye_candidates", dc["candidates"]), cfg["train"]["seed"])
    dye_va = _balanced(va, lim.get("dye_val_candidates", dc["val_candidates"]), cfg["train"]["seed"] + 1)
    tr.to_parquet(prep / "index_train.parquet")
    va.to_parquet(prep / "index_val.parquet")
    dye_tr.to_parquet(prep / "dye_cand_train.parquet")
    dye_va.to_parquet(prep / "dye_cand_val.parquet")
    info = {"tags_version": voc.version, "train": len(tr), "train_people": int(tr["source"].nunique()), "train_prompts": int(tr["key"].nunique()),
            "val": len(va), "dropped_no_face": {"train": bad_tr, "val": bad_va}, "dye_candidates": {"train": len(dye_tr), "val": len(dye_va)},
            "smoke": bool(args.smoke), "seconds": round(time.time() - t0)}
    (prep / "index_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"index → {prep}: {info}")


# ---------------------------------------------------------------- segment
def cmd_segment(cfg, args):
    import torch

    from . import seg as S

    root, prep = C.data_root(), C.prep_dir()
    out = prep / "seg"
    out.mkdir(parents=True, exist_ok=True)
    m = S.load(C.segformer_ckpt())
    bs = cfg["segformer"]["batch"]
    for split in ("train", "val"):
        t = pd.read_parquet(prep / f"index_{split}.parquet", columns=["id", "image"])
        ids = t["id"].tolist()
        stamp = out / f"{split}.done"
        if stamp.exists() and json.loads((out / f"{split}_ids.json").read_text()) == ids:
            log(f"  {split}: 이미 했습니다 ({len(ids):,}장)")
            continue
        arr = np.lib.format.open_memmap(out / f"{split}.npy.part", mode="w+", dtype=np.uint8, shape=(len(ids), 512 * 512 // 8))
        t0 = time.time()
        paths = [root / p for p in t["image"]]

        def read(p):
            a = np.asarray(Image.open(p).convert("RGB"))
            if a.shape[:2] != (512, 512):
                raise SystemExit(f"사진 크기가 512×512가 아닙니다: {p} {a.shape}")
            return a

        def prefetch(ex, batches, ahead=8):
            """사진 묶음을 앞서 8개까지만 읽어 둔다 (한꺼번에 다 읽으면 3만 장이 메모리에 올라간다)"""
            from collections import deque

            q = deque()
            for b in batches:
                q.append(ex.submit(lambda b=b: np.stack([read(p) for p in b])))
                if len(q) > ahead:
                    yield q.popleft().result()
            while q:
                yield q.popleft().result()

        with ThreadPoolExecutor(8) as ex:
            batches = [paths[s:s + bs] for s in range(0, len(paths), bs)]
            done = 0
            for bi, imgs in enumerate(prefetch(ex, batches)):
                lab = S.labels(m, imgs)
                arr[bi * bs: bi * bs + len(imgs)] = np.packbits((lab == 2).reshape(len(imgs), -1), axis=1)
                done += len(imgs)
                if bi % 100 == 0 or done == len(paths):
                    el = time.time() - t0
                    log(f"  {split}: {done:,}/{len(paths):,} · {el:.0f}초 · 남은 시간 약 {el / done * (len(paths) - done) / 60:.1f}분")
        arr.flush()
        del arr
        os.replace(out / f"{split}.npy.part", out / f"{split}.npy")
        (out / f"{split}_ids.json").write_text(json.dumps(ids))
        stamp.write_text(time.strftime("%F %T"))
    del m
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- embed
def eval_prompts():
    req = json.loads((C.eval_set_dir() / "requests.json").read_text(encoding="utf-8"))
    return {v["key"]: v["prompt"] for kind in req.values() for v in kind.values()}


def dye_prompts():
    return {V.prompt_key(V.dye_prompt(c)): V.dye_prompt(c) for c in V.catalogue()["colors"]}


def cmd_embed(cfg, args):
    import torch

    from . import model as M

    prep = C.prep_dir()
    want = {}
    for split in ("train", "val"):
        t = pd.read_parquet(prep / f"index_{split}.parquet", columns=["key", "prompt"])
        want.update(zip(t["key"], t["prompt"]))
    n_style = len(want)
    want.update(dye_prompts())
    want.update(eval_prompts())
    store = M.EmbedStore(prep / "embeds")
    todo = [(k, p) for k, p in want.items() if k not in store]
    log(f"embed: 지시문 {len(want)}개 (학습 · 검증 스타일 {n_style} · 염색 19 · 평가) 중 새로 {len(todo)}개 → {store.dir}")
    if not todo:
        return
    dtype = C.pick_dtype(cfg["dtype"])
    te = cfg["text_encoder"]
    t0, buf, done = time.time(), [], 0
    for chunk, pe in M.encode_prompts(C.model_dir(cfg["distilled"]), [p for _, p in todo], dtype, te["max_sequence_length"], te["batch"]):
        if not torch.isfinite(pe).all():
            raise SystemExit("글 인코더 출력에 inf/NaN이 있습니다 (자료형 확인)")
        if pe.float().abs().max() >= 65504:
            raise SystemExit("글 인코더 출력이 fp16 범위를 넘습니다 (T4 서비스에서 fp16으로 쓸 수 없음)")
        buf += [(V.prompt_key(p), p, pe[j].to(dtype)) for j, p in enumerate(chunk)]
        done += len(chunk)
        if len(buf) >= store.shard_size:
            store.add(buf[: store.shard_size], meta={"model": cfg["distilled"], "max_sequence_length": te["max_sequence_length"]})
            buf = buf[store.shard_size:]
        log(f"  {done}/{len(todo)} · {time.time() - t0:.0f}초")
    if buf:
        store.add(buf, meta={"model": cfg["distilled"], "max_sequence_length": te["max_sequence_length"]})
    log(f"  → {store.dir} · {len(store.keys())}개 · {store.bytes() / 1e9:.2f} GB · {time.time() - t0:.0f}초")


# ---------------------------------------------------------------- dye
def _seed_of(sid):
    return int(hashlib.md5(sid.encode()).hexdigest()[:8], 16)


def _select(rows, n_total, min_per_color, colors):
    """색마다 고르게: 모양 · 색을 다 통과한 것을 ΔE가 작은 순으로. 색별로 min_per_color보다 적으면 모양만 통과한 것으로 채운다"""
    q = int(np.ceil(n_total / len(colors)))
    picked = []
    for c in colors:
        ok = sorted([r for r in rows if r["color"] == c and r["pass_shape"] and r["pass_color"]], key=lambda r: r["dE"])
        take = [dict(r, picked_by="pass") for r in ok[:q]]
        if len(take) < min_per_color:
            more = sorted([r for r in rows if r["color"] == c and r["pass_shape"] and not r["pass_color"]], key=lambda r: r["dE"])
            take += [dict(r, picked_by="topup") for r in more[: min_per_color - len(take)]]
        picked += take
    if len(picked) > n_total:            # 많이 남은 색부터 덜어 낸다
        by = {}
        for r in picked:
            by.setdefault(r["color"], []).append(r)
        while sum(len(v) for v in by.values()) > n_total:
            c = max(by, key=lambda k: len(by[k]))
            by[c].pop()
        picked = [r for v in by.values() for r in v]
    return picked


def cmd_dye(cfg, args):
    import cv2
    import torch

    from . import measure as MS
    from . import model as M
    from . import seg as S

    root, prep = C.data_root(), C.prep_dir()
    lim = _limits(args)
    dc = cfg["dye"]
    cat = V.catalogue()
    colors = [c["id"] for c in cat["colors"]]
    cmap = {c["id"]: c for c in cat["colors"]}
    tgt = MS.targets(cat["colors"])
    store = M.EmbedStore(prep / "embeds")
    keys = {c["id"]: V.prompt_key(V.dye_prompt(c)) for c in cat["colors"]}
    miss = [k for k in keys.values() if k not in store]
    if miss:
        raise SystemExit(f"염색 지시문 값 {len(miss)}개가 없습니다. 먼저 embed 단계")
    dtype = C.pick_dtype(cfg["dtype"])
    pipe = m = None
    for split, n_total, minpc in (("train", lim.get("dye_pairs", dc["pairs"]), lim.get("dye_min_per_color", dc["min_per_color"])),
                                  ("val", lim.get("dye_val_pairs", dc["val_pairs"]), 0)):
        out = prep / "dye" / split
        if (out / "done").exists():
            log(f"  {split}: 이미 했습니다 ({out})")
            continue
        (out / "img").mkdir(parents=True, exist_ok=True)
        (out / "w").mkdir(exist_ok=True)
        cand = pd.read_parquet(prep / f"dye_cand_{split}.parquet")
        rng = np.random.default_rng(cfg["train"]["seed"] + (0 if split == "train" else 7))
        order = rng.permutation(len(colors))
        cand["color"] = [colors[order[i % len(colors)]] for i in range(len(cand))]          # 색을 고르게 나눠 준다
        segs = D.SegStore(prep / "seg", split)
        jl = out / "rows.jsonl"
        done = {json.loads(x)["id"] for x in jl.read_text().splitlines()} if jl.exists() else set()
        todo = cand[~cand["id"].isin(done)].reset_index(drop=True)
        log(f"dye {split}: 후보 {len(cand)} 중 새로 {len(todo)} · 목표 {n_total}쌍")
        if len(todo):
            if pipe is None:
                pipe, _ = M.load_render_pipe(C.model_dir(cfg["distilled"]), dtype)
                m = S.load(C.segformer_ckpt())
            t0 = time.time()
            with jl.open("a", encoding="utf-8") as f:
                for i, r in enumerate(todo.itertuples(index=False)):
                    img, _, fp = D.load_photo(root, r.image, r.mask, r.label)
                    old = segs.get(r.id)
                    pe = store.get(keys[r.color])[None].to("cuda", dtype)
                    g = torch.Generator("cpu").manual_seed(_seed_of(r.id))
                    gen = np.asarray(pipe(image=Image.fromarray(img), prompt_embeds=pe, height=512, width=512, num_inference_steps=4, guidance_scale=1.0,
                                          generator=g).images[0].convert("RGB"))
                    new, _ = S.masks(m, gen)
                    core_old = cv2.erode(old.astype(np.uint8), I.ellipse(3)).astype(bool)
                    reg = core_old & new
                    if reg.sum() < 0.3 * core_old.sum():
                        reg = core_old
                    if reg.sum() < 50:
                        continue                                            # 머리가 거의 없는 사진 (민머리 등)
                    sc = MS.score_color(MS.hair_color(gen, reg), r.color, tgt)
                    iou = float((old & new).sum() / max((old | new).sum(), 1))
                    face = I.poly_mask(fp, img.shape)
                    core = I.core_of(face, old)
                    region = I.dye_region(old, new, core, dc["region_dilate"])
                    target = I.blend(img, gen, region)
                    name = f"{r.id}__{r.color}.png"
                    Image.fromarray(target).save(out / "img" / name)
                    np.save(out / "w" / f"{r.id}__{r.color}.npy", I.dye_weights(region, face).astype(np.float16))
                    row = {"id": r.id, "image": r.image, "target": f"img/{name}", "w": f"w/{r.id}__{r.color}.npy", "color": r.color,
                           "color_tag": cmap[r.color]["modelTag"], "key": keys[r.color], "rank": sc["rank"], "dE": sc["dE"], "iou": round(iou, 3),
                           "pass_shape": iou >= dc["min_iou"], "pass_color": sc["rank"] <= dc["top_k"], "length": r.length, "sex": r.sex}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    if i % 50 == 0 or i == len(todo) - 1:
                        el = time.time() - t0
                        log(f"  {split}: {i + 1}/{len(todo)} · {el:.0f}초 · 장당 {el / (i + 1):.2f}초 · 남은 시간 약 {el / (i + 1) * (len(todo) - i - 1) / 60:.1f}분")
        rows = [json.loads(x) for x in jl.read_text().splitlines()]
        picked = _select(rows, n_total, minpc, colors)
        tab = pd.DataFrame(picked).sort_values(["color", "dE"]).reset_index(drop=True)
        np.save(out / "weights.npy", np.stack([np.load(out / w) for w in tab["w"]]) if len(tab) else np.zeros((0, 32, 32), np.float16))
        tab.to_parquet(out / "pairs.parquet")
        rep = {"split": split, "candidates": len(rows), "pairs": len(tab), "min_iou": dc["min_iou"], "top_k": dc["top_k"],
               "per_color": {c: {"tag": cmap[c]["modelTag"], "candidates": sum(r["color"] == c for r in rows),
                                 "pass_shape": sum(r["color"] == c and r["pass_shape"] for r in rows),
                                 "pass_both": sum(r["color"] == c and r["pass_shape"] and r["pass_color"] for r in rows),
                                 "used": int((tab["color"] == c).sum()) if len(tab) else 0,
                                 "used_topup": int(((tab["color"] == c) & (tab["picked_by"] == "topup")).sum()) if len(tab) else 0} for c in colors},
               "iou_median": round(float(np.median([r["iou"] for r in rows])), 3) if rows else None,
               "pass_shape": sum(r["pass_shape"] for r in rows), "pass_both": sum(r["pass_shape"] and r["pass_color"] for r in rows)}
        (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "done").write_text(time.strftime("%F %T"))
        thin = [f"{v['tag']} {v['used']}" for v in rep["per_color"].values() if v["used"] < max(minpc, 1)]
        log(f"  {split}: {len(tab)}쌍 (모양 통과 {rep['pass_shape']} · 모양+색 통과 {rep['pass_both']} / 후보 {len(rows)})" +
            (f" · 적게 남은 색: {', '.join(thin)}" if thin else ""))
    if pipe is not None:
        del pipe, m
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- check
def _weight_rgb(w, size):
    """칸 가중치 → 그림 (0 빨강 · 0.5 어둡게 · 1 중간 · 2 밝게)"""
    import cv2

    lut = {0.0: (220, 40, 40), 0.5: (40, 40, 40), 1.0: (120, 120, 160), 2.0: (250, 230, 120)}
    rgb = np.zeros(w.shape + (3,), np.uint8)
    for x in range(w.shape[0]):
        for y in range(w.shape[1]):
            v = float(w[x, y])
            k = min(lut, key=lambda a: abs(a - v))
            base = np.array(lut[k], np.float32)
            rgb[x, y] = base if v == 0 else np.clip(base * (0.6 + 0.4 * v / 2), 0, 255)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_NEAREST)


def cmd_check(cfg, args):
    import cv2
    from PIL import ImageDraw

    root, prep = C.data_root(), C.prep_dir()
    out = prep / "check"
    out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(prep / "index_train.parquet")
    ds = D.StyleDataset(tr, root, prep / "seg", "train")
    zones = I.Zones()
    # 숫자: 학습 사진 최대 600장
    pos = np.linspace(0, len(tr) - 1, min(600, len(tr))).round().astype(int)
    st = {"hole_share": [], "spill": [], "zero_cells": [], "hair_supervised": [], "face_cells_zero": []}
    for i in pos:
        r = ds.cols[int(i)]
        img, lh, fp = D.load_photo(root, r["image"], r["mask"], r["label"])
        _, w, hole, core = D.style_example(img, lh, fp, ds.seg.get(r["id"]), zones)
        face = I.poly_mask(fp, img.shape)
        st["hole_share"].append(float(hole.mean()))
        st["spill"].append(float((lh & ~hole & ~core).sum() / max(lh.sum(), 1)))           # 정답 머리 중 가린 곳 밖(보이는 곳)에 남은 비율
        st["zero_cells"].append(float((w == 0).mean()))
        st["hair_supervised"].append(float((I.cells(lh)[w > 0]).sum() / max(I.cells(lh).sum(), 1e-6)))
        st["face_cells_zero"].append(float((w[I.cells(face) > 0] == 0).mean()) if (I.cells(face) > 0).any() else 1.0)
    summ = {k: {"median": round(float(np.median(v)), 4), "p95": round(float(np.percentile(v, 95)), 4), "max": round(float(np.max(v)), 4)} for k, v in st.items()}
    summ["n"] = len(pos)
    # 그림: 학습 쌍 20개 (정답 | 입력 | 칸 가중치 위에 겹친 것)
    T = 200
    pick = np.linspace(0, len(tr) - 1, min(20, len(tr))).round().astype(int)
    sheet = Image.new("RGB", (3 * T * 2, (len(pick) + 1) // 2 * (T + 16)), "white")
    dr = ImageDraw.Draw(sheet)
    for k, i in enumerate(pick):
        r = ds.cols[int(i)]
        img, lh, fp = D.load_photo(root, r["image"], r["mask"], r["label"])
        ctrl, w, _, _ = D.style_example(img, lh, fp, ds.seg.get(r["id"]), zones)
        ov = (0.45 * img + 0.55 * _weight_rgb(w, 512)).astype(np.uint8)
        x0, y0 = (k % 2) * 3 * T, (k // 2) * (T + 16)
        for j, a in enumerate((img, ctrl, ov)):
            sheet.paste(Image.fromarray(cv2.resize(a, (T, T), interpolation=cv2.INTER_AREA)), (x0 + j * T, y0 + 16))
        dr.text((x0 + 3, y0 + 2), f"{r['id']} · target | input | loss weight (red = 0)", fill="black")
    sheet.save(out / "style_pairs.jpg", quality=88)
    # 그림: 염색 쌍 12개 (입력 | 정답 | 가중치)
    dye_dir = prep / "dye" / "train"
    if (dye_dir / "pairs.parquet").exists():
        dd = D.DyeDataset(dye_dir, root)
        pick = np.linspace(0, len(dd) - 1, min(12, len(dd))).round().astype(int) if len(dd) else []
        sheet = Image.new("RGB", (3 * T * 2, (len(pick) + 1) // 2 * (T + 16) + 1), "white")
        dr = ImageDraw.Draw(sheet)
        for k, i in enumerate(pick):
            b = dd[int(i)]
            src, tgt_ = b["control"].permute(1, 2, 0).numpy(), b["target"].permute(1, 2, 0).numpy()
            ov = (0.45 * tgt_ + 0.55 * _weight_rgb(b["weight"].numpy(), 512)).astype(np.uint8)
            x0, y0 = (k % 2) * 3 * T, (k // 2) * (T + 16)
            for j, a in enumerate((src, tgt_, ov)):
                sheet.paste(Image.fromarray(cv2.resize(a, (T, T), interpolation=cv2.INTER_AREA)), (x0 + j * T, y0 + 16))
            row = dd.t.iloc[int(i)]
            dr.text((x0 + 3, y0 + 2), f"{row['color_tag']} · rank {row['rank']} · IoU {row['iou']:.2f}", fill="black")
        sheet.save(out / "dye_pairs.jpg", quality=88)
        summ["dye_pairs"] = len(dd)
    (out / "check.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"check → {out}: 가린 넓이 중앙값 {summ['hole_share']['median']:.3f} · 정답 머리 중 보이는 곳에 남은 비율 중앙값 {summ['spill']['median']:.4f} "
        f"(95% {summ['spill']['p95']:.4f}) · 가중치 0인 칸 {summ['zero_cells']['median']:.3f} · 얼굴 칸 중 0인 비율 최소 {min(st['face_cells_zero']):.3f} · "
        f"손실이 걸리는 정답 머리 {summ['hair_supervised']['median']:.3f}")
    log(f"  그림: {out / 'style_pairs.jpg'} · {out / 'dye_pairs.jpg'}")


STEPS = {"download": cmd_download, "index": cmd_index, "segment": cmd_segment, "embed": cmd_embed, "dye": cmd_dye, "check": cmd_check}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hairlora.prep", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    cfg = C.load_config()
    STEPS[args.step](cfg, args)


if __name__ == "__main__":
    main()
