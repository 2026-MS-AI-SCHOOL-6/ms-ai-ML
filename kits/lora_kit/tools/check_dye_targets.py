#!/usr/bin/env python
"""11-2 측정: 염색 쌍 정답(기본 증류판 4B 염색 결과에서 머리 자리만 가져온 그림)이 정확한가 (HANDOVER 11-2)

같은 쌍 · 같은 gen(raw 염색 결과)으로 정답 만드는 법 4가지를 비교한다.
  (a) 지금: (옛 머리 ∪ 새 머리)를 6px 넓힌 곳 − 남길 얼굴, 경계 8px 섞기   (prep.cmd_dye와 같은 함수 · 같은 씨앗)
  (b) raw gen 통째로 (합성 없음)
  (c) 12px 넓힘, 8px 섞기
  (d) SegFormer 머리 확률 0.3 넘는 곳(원본 ∪ gen)을 3px 넓힘 − 남길 얼굴, 4px 섞기
먼저 (a)를 다시 만들어 저장된 정답 PNG와 같은지 확인한다 (gen을 똑같이 다시 그렸는지).

잴 것 (d = ΔE(gen, 원본), measure.lab_img의 Lab 거리. 넓이는 모두 (a)의 region 넓이로 나눈다)
  놓친 변화: 얼굴 밖, 정답이 gen을 가져오지 않은 곳(섞기 가중치 < 0.5)인데 d > 15 → 되돌린 변화 (놓친 머리카락 후보)
             그중 region 바깥 24px 안의 비율(가닥이면 경계 가까이 몰린다), 원본에서 머리색처럼 보이는 화소의 비율
  테두리 물듦: 정답이 gen을 가져온 곳 중 머리(옛 ∪ 새)가 아닌 띠 → d 중앙값 · d > 10인 넓이
  머리 밖 변화: (옛 ∪ 새)를 15px 넓힌 곳 밖에서 정답이 원본과 다른 정도 (중앙값 · 90%점)
  얼굴 변화: 남길 얼굴 안에서 정답이 원본과 다른 정도 (중앙값)
  모양 변화: 옛 머리 중 새 머리에서 빠진 비율 · 새로 생긴 비율

학습과 같은 GPU에서 돌리므로 부담을 줄인다: 한 장씩 그리고 사이사이 쉰다(--pause), 저장 때 평가(eval.py)가 도는 동안은
기다린다, CPU 우선순위를 낮춘다. 키트 모듈은 고치지 않는다 (SegFormer 확률은 seg.labels와 같은 계산을 여기서 한다).

실행 (키트 venv):  /nvme/lora4b/venv/bin/python tools/check_dye_targets.py [--n 60] [--show 30] [--pause 2] [--out <폴더>]
결과: <out>/summary.json · rows.json · sheet_1~3.jpg · raw/<id>__<색>_gen.png · _tgt_d.png
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from hairlora import data as D  # noqa: E402
from hairlora import inputs as I  # noqa: E402
from hairlora import measure as MS  # noqa: E402
from hairlora import model as M  # noqa: E402
from hairlora import paths as C  # noqa: E402
from hairlora import seg as S  # noqa: E402
from hairlora import vocab as V  # noqa: E402
from hairlora.prep import _seed_of  # noqa: E402  (cmd_dye와 같은 씨앗)

LIGHT = ("blonde hair", "ash gray hair", "mint ash hair", "ash beige hair", "coral pink hair")
EXTRA = ("blonde hair", "ash gray hair", "mint ash hair")          # 색마다 3쌍 + 이 3색은 1쌍 더 → 19×3 + 3 = 60
DARK_L = 30.0          # 원본 머리 밝기(L*) 중앙값이 이보다 작으면 "원래 검은 머리"
D_MISS, D_BAND = 15.0, 10.0
METHODS = ("a", "b", "c", "d")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def eval_running():
    """학습의 저장 때 평가(eval.py --ckpt …)가 도는 중인가"""
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes()
        except OSError:
            continue
        if b"eval.py" in cmd and b"--ckpt" in cmd:
            return True
    return False


def seg_prob(model, img):
    """seg.labels와 같은 계산(좌우 뒤집기 평균, fp16 autocast) → (머리카락 확률, 클래스)"""
    x = torch.from_numpy(((img[None].astype(np.float32) - S.MEAN) / S.STD).transpose(0, 3, 1, 2).copy()).cuda()
    acc = 0
    with torch.no_grad():
        for fl in (False, True):
            xi = x.flip(-1) if fl else x
            with torch.autocast("cuda", dtype=torch.float16):
                lo = model(pixel_values=xi).logits
            p = F.interpolate(lo.float(), size=x.shape[-2:], mode="bilinear", align_corners=False).softmax(1)
            acc = acc + (p.flip(-1) if fl else p)
    lab = acc.argmax(1)[0].to(torch.uint8).cpu().numpy()
    return (acc[0, 2] / 2).float().cpu().numpy(), lab


def hair_L(img, old):
    return float(np.median(MS.lab_img(img)[old][:, 0])) if old.sum() >= 50 else float("nan")


def select(pairs, cand, root, segs, colors, n, seed):
    """색마다 고르게. 밝은 5색은 원래 검은 머리를 2쌍 이상 넣는다"""
    rng = np.random.default_rng(seed)
    picks = []
    for c in colors:
        tag = c["modelTag"]
        sub = pairs[pairs["color"] == c["id"]].reset_index(drop=True)
        if not len(sub):
            continue
        k = 3 + (tag in EXTRA)
        order = [int(j) for j in rng.permutation(len(sub))]
        if tag in LIGHT:
            seen = []
            for j in order:
                r = sub.iloc[j]
                cr = cand.loc[r["id"]]
                img, _, _ = D.load_photo(root, cr["image"], cr["mask"], cr["label"])
                seen.append((j, hair_L(img, segs.get(r["id"]))))
                if sum(L < DARK_L for _, L in seen) >= 2 and len(seen) >= k:
                    break
            dark = [x for x in seen if x[1] < DARK_L][:2]
            chosen = (dark + [x for x in seen if x not in dark])[:k]
            picks += [dict(sub.iloc[j]) for j, _ in chosen]
        else:
            picks += [dict(sub.iloc[j]) for j in order[:k]]
    if n < len(picks):
        picks = [picks[int(i)] for i in np.linspace(0, len(picks) - 1, n).round()]
    return picks


def nanq(v, q):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], np.float64)
    return round(float(np.percentile(v, q)), 4) if len(v) else None


def measure(img, gen, old, new, p_old, p_new, core, dilate_px):
    lo, lg = MS.lab_img(img), MS.lab_img(gen)
    d = np.linalg.norm(lg - lo, axis=-1)
    H = old | new
    region_a = I.dye_region(old, new, core, dilate_px)
    A = max(int(region_a.sum()), 1)
    hair_med = np.median(lo[old], axis=0) if old.sum() >= 50 else None
    hairlike = (np.linalg.norm(lo - hair_med, axis=-1) < 15) if hair_med is not None else np.zeros(d.shape, bool)
    out15 = ~I.dilate(H, 15) & ~core
    bg_noise = float(np.median(d[out15])) if out15.any() else float("nan")     # 머리에서 먼 곳도 모델이 조금씩 다시 그린 정도
    regions = {"a": (region_a, I.FEATHER), "b": (None, None), "c": (I.dye_region(old, new, core, 12), I.FEATHER),
               "d": (I.dilate((p_old > 0.3) | (p_new > 0.3), 3) & ~core, 4)}
    row, vis = {"region_px": A, "hair_px": int(H.sum()), "bg_noise_dE": round(bg_noise, 2),
                "shape_removed": round(float((old & ~new).sum() / max(old.sum(), 1)), 4),
                "shape_added": round(float((new & ~old).sum() / max(old.sum(), 1)), 4)}, {}
    for k, (reg, px) in regions.items():
        if reg is None:
            w, tgt = np.ones(d.shape, np.float32), gen
        else:
            w, tgt = I.feather(reg, px)[..., 0], I.blend(img, gen, reg, px)
        dt = np.linalg.norm(MS.lab_img(tgt) - lo, axis=-1)            # 정답이 원본에서 바뀐 정도
        missed = (d > D_MISS) & (w < 0.5) & ~core
        taken_nonhair = (w >= 0.5) & ~H & ~core
        row[f"{k}_missed"] = round(float(missed.sum() / A), 5)
        ring = (I.dilate(reg, 24) & ~reg & ~core) if reg is not None else np.zeros(d.shape, bool)
        row[f"{k}_missed_near"] = round(float((missed & ring).sum() / A), 5)                 # 머리 경계 24px 안에서 놓친 것만
        row[f"{k}_missed_near_hairlike"] = round(float((missed & ring & hairlike).sum() / A), 5)
        row[f"{k}_missed_near24"] = round(float((missed & ring).sum() / missed.sum()), 3) if missed.any() else None
        row[f"{k}_missed_hairlike"] = round(float((missed & hairlike).sum() / missed.sum()), 3) if missed.any() else None
        row[f"{k}_band_px"] = round(float(taken_nonhair.sum() / A), 4)
        row[f"{k}_band_dE_med"] = round(float(np.median(d[taken_nonhair])), 2) if taken_nonhair.any() else None
        row[f"{k}_band_excess"] = round(row[f"{k}_band_dE_med"] - bg_noise, 2) if taken_nonhair.any() and np.isfinite(bg_noise) else None
        row[f"{k}_band_gt10"] = round(float((taken_nonhair & (d > D_BAND)).sum() / A), 5)
        nonhair_band = taken_nonhair & ~hairlike
        row[f"{k}_band_nonhairlike_dE_med"] = round(float(np.median(d[nonhair_band])), 2) if nonhair_band.sum() >= 20 else None
        row[f"{k}_out_med"] = round(float(np.median(dt[out15])), 2) if out15.any() else None
        row[f"{k}_out_p90"] = round(float(np.percentile(dt[out15], 90)), 2) if out15.any() else None
        row[f"{k}_face_med"] = round(float(np.median(dt[core])), 2) if core.any() else None
        if k in ("a", "d"):
            vis[f"tgt_{k}"] = tgt
        if k == "a":
            vis.update(missed_a=missed, region_a=region_a, taken_a=(w >= 0.5), ring_a=ring)
    vis["d"] = d
    return row, vis


def edge_draw(rgb, mask, color, thick):
    out = np.ascontiguousarray(rgb.copy())
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, color, thick)
    return out


def sheet_rows(items, path, T=200, Z=100):
    """열: original | raw gen | target (a) | target (d) | change map | zoom original | zoom target (a)"""
    cols = ["original", "raw gen", "target (a) now", "target (d) prob", "red=dropped green=region", "zoom 2x original",
            "zoom 2x target (a)"]
    W, Hh = T * len(cols), 18 + len(items) * (T + 16)
    sheet = Image.new("RGB", (W, Hh), "white")
    dr = ImageDraw.Draw(sheet)
    for j, c in enumerate(cols):
        dr.text((j * T + 3, 3), c, fill="black")
    rs = lambda a: cv2.resize(a, (T, T), interpolation=cv2.INTER_AREA)            # noqa: E731
    for i, it in enumerate(items):
        img, gen, v, r = it["img"], it["gen"], it["vis"], it["row"]
        y0 = 18 + i * (T + 16)
        dr.text((3, y0 + 2), f"{r['id']} {r['color_tag']} rank {r['rank']} IoU {r['iou']:.2f} hairL {r['orig_hair_L']:.0f} | "
                f"dropped all {100 * r['a_missed']:.2f}% near-hair {100 * r['a_missed_near']:.2f}% | band dE {r['a_band_dE_med']} "
                f"(bg {r['bg_noise_dE']}) | repro {r['repro_mean']:.2f}", fill="black")
        gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32)
        cmap = (gray * 0.5 + 64).astype(np.uint8)
        ch = v["d"] > D_MISS
        cmap[ch & v["taken_a"]] = (255, 200, 0)
        cmap[v["missed_a"]] = (255, 0, 0)
        cmap = edge_draw(cmap, v["region_a"], (0, 200, 0), 2)
        cells = [img, gen, edge_draw(v["tgt_a"], v["region_a"], (255, 0, 255), 2), v["tgt_d"], cmap]
        # 확대 자리: 머리 경계 24px 안에서 놓친 변화가 가장 몰린 곳 (없으면 region 왼쪽 경계 가운데)
        near = v["missed_a"] & v["ring_a"]
        dens = cv2.blur(near.astype(np.float32), (61, 61))
        if near.any():
            cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
        else:
            ys, xs = np.where(v["region_a"])
            cy = int(np.median(ys))
            row_x = xs[np.abs(ys - cy) < 4]
            cx = int(row_x.min()) if len(row_x) else int(np.median(xs))
        zy, zx = int(np.clip(cy - Z // 2, 0, 512 - Z)), int(np.clip(cx - Z // 2, 0, 512 - Z))
        zt = v["tgt_a"].astype(np.float32).copy()
        zt[v["missed_a"]] = zt[v["missed_a"]] * 0.4 + np.array([255, 0, 0], np.float32) * 0.6
        zt = edge_draw(zt.astype(np.uint8), v["region_a"], (255, 0, 255), 1)
        up = lambda a: cv2.resize(a[zy:zy + Z, zx:zx + Z], (T, T), interpolation=cv2.INTER_NEAREST)  # noqa: E731
        for j, a in enumerate([rs(x) for x in cells] + [up(img), up(zt)]):
            sheet.paste(Image.fromarray(a), (j * T, y0 + 16))
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--show", type=int, default=30)
    ap.add_argument("--pause", type=float, default=2.0, help="그리기 사이에 쉬는 초 (학습 GPU 부담 줄이기)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=112)
    args = ap.parse_args()
    os.nice(10)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    t_all = time.time()

    cfg = C.load_config()
    dc = cfg["dye"]
    root, prep = C.data_root(), C.prep_dir()
    out = Path(args.out or C.runs_dir() / "dye_check")
    (out / "raw").mkdir(parents=True, exist_ok=True)
    dye_dir = prep / "dye" / "train"
    pairs = pd.read_parquet(dye_dir / "pairs.parquet")
    cand = pd.read_parquet(prep / "dye_cand_train.parquet").set_index("id")
    colors = V.catalogue()["colors"]
    keys = {c["id"]: V.prompt_key(V.dye_prompt(c)) for c in colors}
    bad_key = int((pairs["key"] != pairs["color"].map(keys)).sum())
    segs = D.SegStore(prep / "seg", "train")
    picks = select(pairs, cand, root, segs, colors, args.n, args.seed)
    log(f"고른 쌍 {len(picks)} (지시문 키 불일치 {bad_key}) → {out}")

    dtype = C.pick_dtype(cfg["dtype"])
    pipe, _ = M.load_render_pipe(C.model_dir(cfg["distilled"]), dtype)
    m = S.load(C.segformer_ckpt())
    store = M.EmbedStore(prep / "embeds")
    log(f"모델 올림 · {time.time() - t_all:.0f}초 · GPU {torch.cuda.memory_allocated() / 2**30:.1f}GiB")

    rows, items, gpu_s, waited = [], [], 0.0, 0.0
    for i, r in enumerate(picks):
        cr = cand.loc[r["id"]]
        img, _, fp = D.load_photo(root, cr["image"], cr["mask"], cr["label"])
        old = segs.get(r["id"])
        pe = store.get(keys[r["color"]])[None].to("cuda", dtype)
        t_w = time.time()
        while eval_running():
            time.sleep(5)
        waited += time.time() - t_w
        t0 = time.time()
        g = torch.Generator("cpu").manual_seed(_seed_of(r["id"]))
        gen = np.asarray(pipe(image=Image.fromarray(img), prompt_embeds=pe, height=512, width=512, num_inference_steps=4,
                              guidance_scale=1.0, generator=g).images[0].convert("RGB"))
        p_new, lab_new = seg_prob(m, gen)
        p_old, _ = seg_prob(m, img)
        gpu_s += time.time() - t0
        new = lab_new == 2
        face = I.poly_mask(fp, img.shape)
        core = I.core_of(face, old)
        row, vis = measure(img, gen, old, new, p_old, p_new, core, dc["region_dilate"])
        saved = np.asarray(Image.open(dye_dir / r["target"]).convert("RGB")).astype(np.int16)
        diff = np.abs(vis["tgt_a"].astype(np.int16) - saved)
        iou_now = float((old & new).sum() / max((old | new).sum(), 1))
        row = {"id": r["id"], "color": r["color"], "color_tag": r["color_tag"], "rank": int(r["rank"]), "iou": float(r["iou"]),
               "picked_by": r.get("picked_by"), "orig_hair_L": round(hair_L(img, old), 1),
               "repro_mean": round(float(diff.mean()), 3), "repro_max": int(diff.max()), "repro_px_gt2": round(float((diff.max(-1) > 2).mean()), 5),
               "iou_now": round(iou_now, 3), "iou_gap": round(abs(iou_now - float(r["iou"])), 4), **row}
        rows.append(row)
        items.append({"img": img, "gen": gen, "vis": vis, "row": row})
        name = f"{r['id']}__{r['color']}"
        Image.fromarray(gen).save(out / "raw" / f"{name}_gen.png")
        Image.fromarray(vis["tgt_d"]).save(out / "raw" / f"{name}_tgt_d.png")
        log(f"{i + 1}/{len(picks)} {r['color_tag']:<18} 재현 {row['repro_mean']:.3f} · 놓침(a) {100 * row['a_missed']:.2f}% · "
            f"띠 ΔE {row['a_band_dE_med']} · GPU {time.time() - t0:.1f}초")
        if args.pause > 0 and i + 1 < len(picks):
            time.sleep(args.pause)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del pipe, m
    torch.cuda.empty_cache()

    summ = {"n": len(rows), "seconds": round(time.time() - t_all), "gpu_seconds": round(gpu_s, 1), "waited_for_eval_s": round(waited),
            "peak_GiB": round(peak, 1), "pause_s": args.pause, "bad_prompt_key": bad_key,
            "repro": {"mean_median": nanq([x["repro_mean"] for x in rows], 50), "mean_max": nanq([x["repro_mean"] for x in rows], 100),
                      "pairs_mean_gt_0.5": sum(x["repro_mean"] > 0.5 for x in rows), "iou_gap_max": nanq([x["iou_gap"] for x in rows], 100)},
            "dark_hair_pairs": sum(x["orig_hair_L"] < DARK_L for x in rows),
            "shape": {k: {"median": nanq([x[k] for x in rows], 50), "p90": nanq([x[k] for x in rows], 90)}
                      for k in ("shape_removed", "shape_added")},
            "methods": {}}
    for k in METHODS:
        summ["methods"][k] = {f: {"median": nanq([x[f"{k}_{f}"] for x in rows], 50), "p90": nanq([x[f"{k}_{f}"] for x in rows], 90)}
                              for f in ("missed", "missed_near", "missed_near_hairlike", "missed_near24", "missed_hairlike", "band_px",
                                        "band_dE_med", "band_excess", "band_gt10", "band_nonhairlike_dE_med", "out_med", "out_p90", "face_med")}
    summ["bg_noise_dE"] = {"median": nanq([x["bg_noise_dE"] for x in rows], 50), "p90": nanq([x["bg_noise_dE"] for x in rows], 90)}
    groups = {"light5": [x for x in rows if x["color_tag"] in LIGHT], "other14": [x for x in rows if x["color_tag"] not in LIGHT],
              "dark_hair": [x for x in rows if x["orig_hair_L"] < DARK_L]}
    summ["a_by_group"] = {g: {"n": len(v), "missed_median": nanq([x["a_missed"] for x in v], 50), "missed_p90": nanq([x["a_missed"] for x in v], 90),
                              "missed_near_median": nanq([x["a_missed_near"] for x in v], 50), "missed_near_p90": nanq([x["a_missed_near"] for x in v], 90),
                              "band_dE_median": nanq([x["a_band_dE_med"] for x in v], 50), "band_excess_median": nanq([x["a_band_excess"] for x in v], 50)}
                          for g, v in groups.items()}
    ma = summ["methods"]["a"]
    am, ab = ma["missed"]["median"], ma["band_dE_med"]["median"]
    an, ae = ma["missed_near"]["median"], ma["band_excess"]["median"]
    summ["reference_rule"] = {"a_missed_median_lt_1pct": am is not None and am < 0.01, "a_band_dE_median_lt_5": ab is not None and ab < 5,
                              "a_missed_near_median_lt_1pct": an is not None and an < 0.01, "a_band_excess_median_lt_5": ae is not None and ae < 5}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    score = [x["row"]["a_missed"] + x["row"]["a_band_gt10"] for x in items]
    show = [items[i] for i in np.argsort(score)[::-1][: args.show]]                 # 놓침 + 물듦이 큰 순 (나쁜 쪽부터)
    for s in range(0, len(show), 10):
        sheet_rows(show[s:s + 10], out / f"sheet_{s // 10 + 1}.jpg")
    log(f"끝 · {summ['seconds']}초 (GPU {summ['gpu_seconds']}초 · 평가 기다림 {summ['waited_for_eval_s']}초 · 최대 {summ['peak_GiB']}GiB)")
    log(f"재현: 다시 만든 정답(a)과 저장된 PNG의 평균 화소 차 중앙 {summ['repro']['mean_median']} · 최대 {summ['repro']['mean_max']} "
        f"(0.5 넘는 쌍 {summ['repro']['pairs_mean_gt_0.5']}/{len(rows)}) · IoU 차 최대 {summ['repro']['iou_gap_max']}")
    for k in METHODS:
        mm = summ["methods"][k]
        log(f"({k}) 놓침 전체 {mm['missed']} · 경계 24px 안 {mm['missed_near']} · 띠 ΔE {mm['band_dE_med']} · 띠 초과 {mm['band_excess']} · "
            f"띠 d>10 {mm['band_gt10']} · 머리 밖 {mm['out_med']['median']}/{mm['out_p90']['median']} · 얼굴 {mm['face_med']['median']}")
    log(f"배경 다시 그린 정도(머리에서 먼 곳 ΔE) {summ['bg_noise_dE']}")
    log(f"참고 기준: {summ['reference_rule']} · 그림 {out}/sheet_*.jpg")


if __name__ == "__main__":
    main()
