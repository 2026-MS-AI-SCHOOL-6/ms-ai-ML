#!/usr/bin/env python
"""eval_methods · 팀 공용 머리카락 분리 채점

  점수 = J&F = (J + F) / 2
    J  영역 IoU: 칠한 머리카락이 정답과 얼마나 겹치나
    F  경계 F1 (±3px): 칠한 윤곽이 정답 윤곽을 3px 안에서 따라가나
  들어온 데이터셋의 사진 전부를 채점해 평균을 낸다 (데이터셋이 몇 개든, 사진이 몇 장이든).

터미널
  python eval_methods.py --pred 예측폴더                              # hairseg-v1-10k 시험 1,000장 정답과 비교
  python eval_methods.py --pred 예측폴더 --gt 정답폴더                  # 내 데이터셋 (정답 라벨 형식은 자동 판별)
  python eval_methods.py --pred A --gt 정답A --pred B --gt 정답B        # 데이터셋 여러 개를 한 번에
  python eval_methods.py --show 실행폴더                              # 저장된 점수 다시 보기
  python eval_methods.py --compare 실행폴더A 실행폴더B                  # 두 실행을 같은 사진끼리 비교
  python eval_methods.py --selftest                                 # 채점 코드 자체 시험
  예측 마스크는 정답과 같은 파일 이름(확장자 빼고)의 PNG입니다. 0/255 또는 0/1, 머리카락 = 255(또는 1).

파이썬
  import eval_methods as em

  def predict(image):                   # image: (H, W, 3) uint8 RGB numpy 배열
      ...                               # 각자 모델
      return mask                       # (H, W). bool, 0~1 확률(0.5 이상 = 머리카락), 0/1·0/255 정수, torch.Tensor

  r = em.evaluate(predict, name="unet-v3")                     # 기본: hairseg-v1-10k 시험 1,000장
  r = em.evaluate(predict, name="unet-v3",
                  data=[em.hairseg("test"), em.folder("figaro/gt", images="figaro/img")])
  r["jf"], r["j"], r["f"]                                      # 점수 (모든 사진 평균)
  em.jf_score(gt, pred)                                        # 사진 한 장 (j_score, f_score도 있음)

정답 라벨 형식 (labels)
  "auto"     기본. 값 2가 있으면 hairseg(2 머리카락·255 무시), 아니면 이진 마스크(1 또는 128 이상 = 머리카락)
  "hairseg"  0 배경·1 얼굴·2 머리카락·255 무시 (hairseg-v1-10k)
  "binary"   이진 마스크 (최댓값이 1 이하면 1, 아니면 128 이상 = 머리카락). 무시 영역 없음
  {"hair": [값, ...], "ignore": [값, ...]}   다른 데이터셋의 라벨 번호를 직접 지정
의존성: numpy, pillow, opencv-python (팀 환경 ML에 있음).
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

__all__ = ["j_score", "f_score", "jf_score", "to_mask", "label_to_hair", "hairseg", "folder", "evaluate", "evaluate_folder",
           "compare", "show", "print_score", "selftest", "TOL", "METRIC_VERSION", "MODULE_VERSION"]

MODULE_VERSION = "2.0.0"
METRIC_VERSION = "jf3-v1"     # 지표 정의가 바뀌면 올린다 (예전 점수와 섞이지 않게)
TOL = 3                       # 경계 허용 거리 (px)
MANIFEST_SHA256 = "1378381be276af7f78cae56d313df5bf111a3f60a3051f8612e1252f9de77cd4"
TEST_FINGERPRINT = "f02e58905b15223ae07df9a55e704d2c1176782bc73d23bd5d80ca63b16a3119"   # 시험 1,000장의 id+사진+정답 바이트
DATA_CANDIDATES = ["/mnt/hairseg-v1-10k", "~/workspace/p/data/hairseg-v1-10k"]     # 환경 변수 HAIR_EVAL_DATA가 먼저
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
K3 = np.ones((3, 3), np.uint8)


# ================================================================ 마스크·라벨 변환

def to_mask(out, shape=None):
    """모델 출력을 머리카락 bool 마스크로 바꾼다.

      bool          그대로 (True = 머리카락)
      float         0~1 확률. 0.5 이상 = 머리카락. NaN·inf나 0~1 밖 값이면 오류 (로짓이면 sigmoid를 먼저)
      정수           최댓값이 1 이하면 1, 아니면 128 이상 = 머리카락 (0/1 마스크와 0/255 마스크 모두)
      torch.Tensor  numpy로 바꿔 위 규칙대로. 크기 1인 축((1, H, W) 등)은 지운다
    shape를 주면 크기가 다를 때 오류를 낸다 (모델이 다른 해상도로 돌면 원래 크기로 되돌려 주세요).
    """
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    a = np.squeeze(np.asarray(out))
    if shape is not None and a.shape != tuple(shape):
        raise ValueError(f"마스크 크기가 {a.shape}입니다. 입력 사진과 같은 {tuple(shape)} (세로, 가로)로 돌려주세요")
    if a.dtype == bool:
        return a
    if np.issubdtype(a.dtype, np.floating):
        if not np.isfinite(a).all():
            raise ValueError("마스크에 NaN 또는 inf가 있습니다")
        if a.size and (a.min() < 0 or a.max() > 1):
            raise ValueError(f"float 마스크는 0~1 확률이어야 합니다 (지금 {a.min():.3g}~{a.max():.3g}). 로짓이면 sigmoid를 적용해 주세요")
        return a >= 0.5
    if np.issubdtype(a.dtype, np.integer):
        if a.size and (a.min() < 0 or a.max() > 255):
            raise ValueError(f"정수 마스크는 0~255여야 합니다 (지금 {a.min()}~{a.max()})")
        return a == 1 if (a.max() if a.size else 0) <= 1 else a >= 128
    raise TypeError(f"마스크 자료형 {a.dtype}은 받을 수 없습니다 (bool, float 0~1, 정수 0/1·0/255)")


def label_to_hair(gt, labels="auto", ignore=None):
    """정답 라벨을 (머리카락 bool, 계산에 쓰는 픽셀 bool)로 바꾼다.

      labels  "auto"(기본) · "hairseg" · "binary" · {"hair": [값...], "ignore": [값...]}  (모듈 설명 참고)
              gt가 bool이면 labels와 상관없이 그대로 머리카락 마스크로 본다
      ignore  (선택) 추가로 뺄 픽셀의 bool 마스크
    """
    g = np.squeeze(np.asarray(gt))
    if g.ndim != 2:
        raise ValueError(f"정답은 (H, W) 한 채널이어야 합니다 (지금 {g.shape})")
    if g.dtype == bool:
        hair, valid = g, np.ones(g.shape, bool)
    elif np.issubdtype(g.dtype, np.integer):
        mode = labels
        if mode == "auto":
            mode = "hairseg" if (g == 2).any() else "binary"
        if mode == "hairseg":
            hair, valid = g == 2, g != 255
        elif mode == "binary":
            hair, valid = (g == 1) if g.max() <= 1 else (g >= 128), np.ones(g.shape, bool)
        elif isinstance(mode, dict):
            hair = np.isin(g, list(mode.get("hair", [])))
            valid = ~np.isin(g, list(mode.get("ignore", [])))
        else:
            raise ValueError(f'labels는 "auto", "hairseg", "binary" 또는 {{"hair": [...], "ignore": [...]}} 입니다 (지금 {labels!r})')
    else:
        raise TypeError("정답은 정수 라벨 지도 또는 머리카락 bool 마스크여야 합니다")
    if ignore is not None:
        ig = np.squeeze(np.asarray(ignore, bool))
        if ig.shape != g.shape:
            raise ValueError(f"ignore 크기 {ig.shape}가 정답 크기 {g.shape}와 다릅니다")
        valid = valid & ~ig
    return hair & valid, valid


def _prepare(gt, pred, labels, ignore):
    G, valid = label_to_hair(gt, labels, ignore)
    return G, to_mask(pred, G.shape) & valid, valid


# ================================================================ 지표 (사진 한 장)

def _inner_boundary(m):
    """마스크 안쪽 경계 = m − (3×3 침식한 m). 사진 테두리는 경계로 치지 않는다"""
    return m & ~cv2.erode(m.astype(np.uint8), K3, borderType=cv2.BORDER_REPLICATE).astype(bool)


def _dist_to(b):
    """모든 픽셀에서 가장 가까운 b 픽셀까지의 유클리드 거리 (px)"""
    if not b.any():
        return np.full(b.shape, np.inf, np.float32)
    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _j(G, P):
    union = int((G | P).sum())
    return float((G & P).sum() / union) if union else 1.0


def _f(G, P, valid, tol):
    h, w = G.shape
    yy, xx = np.ogrid[:h, :w]
    d_void = np.minimum(np.minimum(yy + 1, h - yy), np.minimum(xx + 1, w - xx)).astype(np.float32)
    if not valid.all():
        d_void = np.minimum(d_void, cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
    keep = d_void > tol + 1
    gb, pb = _inner_boundary(G) & keep, _inner_boundary(P) & keep
    bp = float((_dist_to(gb)[pb] <= tol).mean()) if pb.any() else (1.0 if not gb.any() else 0.0)
    br = float((_dist_to(pb)[gb] <= tol).mean()) if gb.any() else (1.0 if not pb.any() else 0.0)
    return (2 * bp * br / (bp + br) if bp + br else 0.0), bp, br


def j_score(gt, pred, labels="auto", ignore=None):
    """J: 머리카락 영역의 IoU (겹친 넓이 ÷ 합친 넓이). 0~1, 클수록 좋다.

        J = |P ∩ G| / |P ∪ G|

      G = 정답 머리카락 픽셀, P = 예측 머리카락 픽셀. 무시 픽셀은 둘 다에서 먼저 뺀다.
      둘 다 비어 있으면 1.0. 넓은 안쪽이 점수를 좌우해서 윤곽이 몇 px 틀려도 조금만 깎인다 → 윤곽은 f_score로 본다.

    인자
      gt      정답: 정수 라벨 지도(labels 규칙대로 읽음) 또는 머리카락 bool 마스크
      pred    예측: to_mask가 받는 형식 (bool, 0~1 확률, 0/1·0/255 정수, torch.Tensor). gt와 같은 크기
      labels  정답 라벨 형식 "auto" · "hairseg" · "binary" · {"hair": [...], "ignore": [...]}
      ignore  (선택) 추가로 뺄 픽셀 bool 마스크

    예) gt = np.asarray(Image.open("/mnt/hairseg-v1-10k/test/masks/<id>.png"))
        em.j_score(gt, pred)          # 이 사진 한 장의 J
    """
    G, P, _ = _prepare(gt, pred, labels, ignore)
    return _j(G, P)


def f_score(gt, pred, tol=TOL, labels="auto", ignore=None, return_parts=False):
    """F: 경계 F1 (허용 ±tol px, 기본 3). 예측 윤곽이 정답 윤곽을 얼마나 정확히 따라가나. 0~1, 클수록 좋다.

        경계 B(M) = M − (3×3 침식한 M)                                  마스크 안쪽 테두리 픽셀
        경계 정밀도 Pb = |{p ∈ B(P) : d(p, B(G)) ≤ tol}| / |B(P)|      예측 윤곽 중 정답 윤곽 tol 안에 있는 비율
        경계 재현율 Rb = |{g ∈ B(G) : d(g, B(P)) ≤ tol}| / |B(G)|      정답 윤곽 중 예측 윤곽 tol 안에 있는 비율
        F = 2·Pb·Rb / (Pb + Rb)

      d는 유클리드 거리(px). 무시 영역과 사진 테두리에서 (tol + 1)px 안의 윤곽은 진짜 머리 경계가 아니라서 양쪽 다 뺀다.
      윤곽이 둘 다 없으면 1.0, 한쪽만 없으면 0.0. 넉넉하게 칠하든 빡빡하게 칠하든 같은 거리만큼 비슷하게 깎고,
      윤곽 전체가 tol 밖으로 밀리면 0이 된다. tol을 바꾼 F는 기본(±3px) 점수와 비교할 수 없다.

    인자: j_score와 같다. return_parts=True면 (F, Pb, Rb)를 돌려준다.
    예) em.f_score(gt, pred)          # 이 사진 한 장의 F
    """
    G, P, valid = _prepare(gt, pred, labels, ignore)
    f, bp, br = _f(G, P, valid, tol)
    return (f, bp, br) if return_parts else f


def jf_score(gt, pred, tol=TOL, labels="auto", ignore=None, return_parts=False):
    """J&F: 점수. 영역(J)과 윤곽(F)을 같은 무게로 평균한다 (영상 분리 벤치마크 DAVIS와 같은 방식). 0~1, 클수록 좋다.

        J&F = (J + F) / 2

      데이터셋 점수는 사진마다 J&F를 내서 평균한다 (J 평균과 F 평균을 평균한 것과 같다).
      IoU만 쓰면 넉넉하게 칠한 모델이 덜 깎이는데, F가 넉넉·빡빡을 비슷하게 깎아 그 치우침을 줄인다.

    인자: j_score와 같다. return_parts=True면 (J&F, J, F)를 돌려준다.
    예) em.jf_score(gt, pred)                              # 이 사진 한 장의 J&F
        jf, j, f = em.jf_score(gt, pred, return_parts=True)
        (참고: SAM3 그대로의 hairseg 시험 1,000장 점수는 J&F 0.777 · J 0.867 · F 0.688)
    """
    G, P, valid = _prepare(gt, pred, labels, ignore)
    j, f = _j(G, P), _f(G, P, valid, tol)[0]
    return ((j + f) / 2, j, f) if return_parts else (j + f) / 2


# ================================================================ 데이터셋

def _find_hairseg(data_dir=None):
    cands = [data_dir] if data_dir else [os.environ.get("HAIR_EVAL_DATA"), *DATA_CANDIDATES]
    for c in cands:
        if c and (Path(c).expanduser() / "manifest.csv").is_file():
            return Path(c).expanduser()
    tried = ", ".join(str(c) for c in cands if c)
    raise FileNotFoundError(f"hairseg-v1-10k를 찾지 못했습니다 (찾아본 곳: {tried}). 팀 키트의 bash 2_unzip.sh로 /mnt에 풀거나, "
                            "data_dir= 또는 환경 변수 HAIR_EVAL_DATA로 위치를 알려 주세요")


def hairseg(split="test", data_dir=None, check=True):
    """hairseg-v1-10k의 한 나누기를 데이터셋으로 (기본 test 1,000장, "val"·"train"도 됨). 정답 라벨은 hairseg 형식.

    check=True면 파일이 팀 공식본과 같은지 확인하고, 다르면 결과에 주의 문구를 남긴다 (test는 사진·정답까지 확인).
    """
    root = _find_hairseg(data_dir)
    rows = sorted((r for r in csv.DictReader(open(root / "manifest.csv", encoding="utf-8")) if r["split"] == split), key=lambda r: r["id"])
    if not rows:
        raise ValueError(f'hairseg-v1-10k에 split="{split}"가 없습니다 (test·val·train)')
    warning = None
    if check:
        same = hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest() == MANIFEST_SHA256
        if same and split == "test":
            h = hashlib.sha256()
            for r in rows:
                h.update(r["id"].encode())
                h.update((root / r["image"]).read_bytes())
                h.update((root / r["mask"]).read_bytes())
            same = h.hexdigest() == TEST_FINGERPRINT
        if not same:
            warning = f"{root}의 파일이 팀 공식본과 다릅니다. 다른 사람 점수와 비교하지 마세요 (팀 키트로 다시 풀기)"
    items = [{"id": r["id"], "image": root / r["image"], "gt": root / r["mask"]} for r in rows]
    return {"name": f"hairseg-{split}", "labels": "hairseg", "items": items, "warning": warning}


def _by_stem(folder_path):
    d = Path(folder_path).expanduser()
    if not d.is_dir():
        raise FileNotFoundError(f"폴더가 없습니다: {d}")
    out = {}
    for p in sorted(d.iterdir()):
        if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."):
            if p.stem in out:
                raise ValueError(f"{d}에 같은 이름의 파일이 둘 있습니다: {out[p.stem].name}, {p.name}")
            out[p.stem] = p
    return out


def folder(gts, images=None, labels="auto", name=None):
    """내 데이터셋: 정답 폴더(와 사진 폴더). 확장자를 뺀 파일 이름이 같은 것끼리 짝짓는다.

      gts     정답 마스크 폴더 (PNG 권장. 라벨 형식은 labels 규칙대로)
      images  사진 폴더. evaluate(모델을 돌릴 때)에만 필요하고, 저장한 마스크를 채점할 때는 없어도 된다
      labels  "auto"(기본) · "hairseg" · "binary" · {"hair": [...], "ignore": [...]}
      name    결과에 쓸 데이터셋 이름 (기본: 정답 폴더 이름)
    """
    g = _by_stem(gts)
    if not g:
        raise ValueError(f"{gts}에 정답 파일이 없습니다 ({', '.join(IMAGE_EXTS)})")
    img = _by_stem(images) if images else {}
    if images:
        missing = [s for s in g if s not in img]
        if missing:
            raise FileNotFoundError(f"{images}에 정답과 짝이 맞는 사진이 {len(missing)}장 없습니다 (예: {missing[:3]})")
    items = [{"id": s, "image": img.get(s), "gt": p} for s, p in g.items()]
    if not name:
        p = Path(gts).expanduser().resolve()
        generic = p.name.lower() in ("masks", "mask", "gt", "gts", "labels", "label", "annotations", "annotation")
        name = f"{p.parent.name}/{p.name}" if generic else p.name      # 예: test/masks
    return {"name": name, "labels": labels, "items": items, "warning": None}


def _datasets(data):
    if data is None:
        return [hairseg("test")]
    ds = data if isinstance(data, (list, tuple)) else [data]
    names = [d["name"] for d in ds]
    if len(set(names)) != len(names):
        raise ValueError(f"데이터셋 이름이 겹칩니다: {names} (folder(..., name=)으로 다르게 지어 주세요)")
    return list(ds)


# ================================================================ 결과 정리·출력

def _avg(rows, key):
    v = [r[key] for r in rows]
    return float(np.mean(v)) if v else float("nan")


def _result(name, datasets, per, run_dir, extra=None):
    res = {"name": name, "made": datetime.now().strftime("%Y-%m-%d %H:%M"), "module_version": MODULE_VERSION,
           "metric_version": METRIC_VERSION, "tolerance_px": TOL,
           "jf": _avg(per, "jf"), "j": _avg(per, "j"), "f": _avg(per, "f"), "n": len(per),
           "datasets": [], "n_errors": sum(1 for r in per if r["error"]), "per_image": per, "run_dir": str(run_dir)}
    for d in datasets:
        rows = [r for r in per if r["dataset"] == d["name"]]
        res["datasets"].append({"name": d["name"], "n": len(rows), "jf": _avg(rows, "jf"), "j": _avg(rows, "j"), "f": _avg(rows, "f"),
                                "labels": d["labels"] if isinstance(d["labels"], str) else json.dumps(d["labels"]), "warning": d["warning"]})
    res.update(extra or {})
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "per_image.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "id", "jf", "j", "f", "error"])
        for r in per:
            w.writerow([r["dataset"], r["id"], f"{r['jf']:.6f}", f"{r['j']:.6f}", f"{r['f']:.6f}", r["error"]])
    (run_dir / "summary.json").write_text(json.dumps({k: v for k, v in res.items() if k != "per_image"}, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    return res


def _bold(s):
    return f"\033[1m{s}\033[0m" if sys.stdout.isatty() else s


def print_score(res):
    """점수를 출력한다: 맨 위에 점수(J&F), 그 아래 J·F와 데이터셋별 평균"""
    line = "─" * 64
    ds = res["datasets"]
    print(line)
    head = f"  {res['name']} · 점수 J&F {res['jf']:.3f}"
    print(_bold(head) + (f"  (데이터셋 {len(ds)}개 · 모든 사진 {res['n']}장 평균)" if len(ds) > 1 else ""))
    if len(ds) == 1:
        print(f"    J (영역 IoU) {res['j']:.3f} · F (경계 F1 ±{res['tolerance_px']}px) {res['f']:.3f} · {ds[0]['name']} {ds[0]['n']}장")
    else:
        print(f"    J (영역 IoU) {res['j']:.3f} · F (경계 F1 ±{res['tolerance_px']}px) {res['f']:.3f}")
        w = max(len(d["name"]) for d in ds)
        for d in ds:
            print(f"    {d['name']:<{w}}  {d['n']:>5}장   J&F {d['jf']:.3f}   J {d['j']:.3f}   F {d['f']:.3f}")
    for d in ds:
        if d.get("warning"):
            print(f"  주의: {d['warning']}")
    if res.get("n_errors"):
        print(f"  주의: 모델 오류 {res['n_errors']}장은 빈 마스크로 채점했습니다 (per_image.csv의 error 칸)")
    print(line)
    print(f"  J&F = (J + F) / 2 · 사진마다 낸 값의 평균 · 결과 {res['run_dir']}")


def show(run_dir):
    """저장된 실행 폴더의 점수를 다시 출력하고 요약 dict를 돌려준다"""
    d = Path(run_dir).expanduser()
    res = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    res["run_dir"] = str(d)
    print_score(res)
    return res


# ================================================================ 채점 실행

def _run_dir(out_dir, name):
    safe = re.sub(r"[^0-9A-Za-z가-힣._-]+", "_", name).strip("_") or "run"
    d = Path(out_dir).expanduser() / f"{safe}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    n = 1
    while d.exists():
        d = d.with_name(f"{d.name}-{n}")
        n += 1
    return d


def _read_gt(path):
    return np.asarray(Image.open(path))


def evaluate(predict, name="model", data=None, out_dir="eval_runs", limit=None, batch_size=1, save_masks=True, on_error="raise",
             verbose=True):
    """모델(predict 함수)을 데이터셋에 돌려 채점하고 점수를 돌려준다.

      predict     predict(image) -> mask. image는 (H, W, 3) uint8 RGB, mask는 같은 (H, W) (to_mask가 받는 형식)
      data        None(기본: hairseg-v1-10k 시험 1,000장) · hairseg(...) · folder(...) · 그 목록 (여러 데이터셋)
      limit       데이터셋마다 앞에서 N장만 (연결 확인용)
      batch_size  1보다 크면 predict가 사진 리스트를 받아 마스크 리스트를 돌려줘야 한다
      save_masks  예측 마스크를 결과 폴더 masks/<데이터셋>/<id>.png(0/255)로 저장 (기본 True)
      on_error    "raise"(기본: 멈춤) · "zero"(그 사진은 빈 마스크로 채점하고 계속)
    돌려주는 값: {"jf", "j", "f", "n", "datasets": [데이터셋별 평균], "per_image": [...], "run_dir"}
      결과 폴더: summary.json · per_image.csv(사진별 J&F·J·F) · masks/
    """
    if on_error not in ("raise", "zero"):
        raise ValueError('on_error는 "raise" 또는 "zero"')
    datasets = _datasets(data)
    for d in datasets:
        if any(it["image"] is None for it in d["items"]):
            raise ValueError(f"{d['name']}: 사진 폴더가 없어 모델을 돌릴 수 없습니다 (folder(..., images=사진폴더))")
    run_dir = _run_dir(out_dir, name)
    per, t_start = [], time.perf_counter()
    total = sum(min(len(d["items"]), limit or len(d["items"])) for d in datasets)
    for d in datasets:
        items = d["items"][:limit] if limit else d["items"]
        if save_masks:
            (run_dir / "masks" / d["name"]).mkdir(parents=True, exist_ok=True)
        for b in range(0, len(items), batch_size):
            batch = items[b:b + batch_size]
            imgs = [np.asarray(Image.open(it["image"]).convert("RGB")).copy() for it in batch]
            t0, err = time.perf_counter(), ""
            try:
                outs = predict(imgs) if batch_size > 1 else [predict(imgs[0])]
                if len(outs) != len(batch):
                    raise ValueError(f"predict가 {len(batch)}장을 받고 {len(outs)}개를 돌려줬습니다")
            except Exception as e:
                if on_error == "raise":
                    raise RuntimeError(f"{d['name']}/{batch[0]['id']}에서 predict가 실패했습니다: {type(e).__name__}: {e}") from e
                outs, err = [None] * len(batch), f"{type(e).__name__}: {e}"
            sec = (time.perf_counter() - t0) / len(batch)
            for it, img, out in zip(batch, imgs, outs):
                e_row, pred = err, np.zeros(img.shape[:2], bool)
                if out is not None:
                    try:
                        pred = to_mask(out, img.shape[:2])
                    except (ValueError, TypeError) as e:
                        if on_error == "raise":
                            raise type(e)(f"{d['name']}/{it['id']}: {e}") from None
                        e_row = f"{type(e).__name__}: {e}"
                if save_masks:
                    Image.fromarray(np.where(pred, 255, 0).astype(np.uint8)).save(run_dir / "masks" / d["name"] / f"{it['id']}.png")
                jf, j, f = jf_score(_read_gt(it["gt"]), pred, labels=d["labels"], return_parts=True)
                per.append({"dataset": d["name"], "id": it["id"], "jf": jf, "j": j, "f": f, "error": e_row, "seconds": sec})
            if verbose and (len(per) % 100 < batch_size or len(per) == total):
                el = time.perf_counter() - t_start
                print(f"  {len(per)}/{total}장 · {el / 60:.1f}분 · 남은 시간 약 {el / len(per) * (total - len(per)) / 60:.0f}분 · "
                      f"지금까지 J&F {_avg(per, 'jf'):.3f}", flush=True)
    res = _result(name, datasets, per, run_dir, {"sec_per_image": _avg(per, "seconds")})
    if verbose:
        print_score(res)
    return res


def _pred_dir_for(pred_dir, ds_name):
    p = Path(pred_dir).expanduser()
    for c in (p / "masks" / ds_name, p / ds_name):        # evaluate가 저장한 실행 폴더도 그대로 받는다
        if c.is_dir():
            return c
    return p


def evaluate_folder(pred, data=None, name=None, out_dir="eval_runs", limit=None, verbose=True):
    """저장해 둔 예측 마스크를 채점한다 (모델 없이).

      pred  예측 폴더 하나, 또는 데이터셋 수만큼의 폴더 목록. 파일 이름은 정답과 같게 (확장자 빼고), PNG 권장
      data  evaluate와 같다 (기본: hairseg-v1-10k 시험 1,000장)
    돌려주는 값은 evaluate와 같다.
    """
    datasets = _datasets(data)
    preds = pred if isinstance(pred, (list, tuple)) else [pred] * len(datasets)
    if len(preds) != len(datasets):
        raise ValueError(f"예측 폴더 {len(preds)}개와 데이터셋 {len(datasets)}개의 수가 다릅니다")
    name = name or Path(preds[0]).expanduser().resolve().name
    per = []
    for d, pd in zip(datasets, preds):
        pdir = _pred_dir_for(pd, d["name"])
        files = _by_stem(pdir)
        items = d["items"][:limit] if limit else d["items"]
        missing = [it["id"] for it in items if it["id"] not in files]
        if missing:
            raise FileNotFoundError(f"{pdir}에 {d['name']}의 예측이 {len(missing)}장 없습니다 (예: {missing[:3]}). 파일 이름은 정답과 같게")
        for it in items:
            gt = _read_gt(it["gt"])
            pr = np.asarray(Image.open(files[it["id"]]).convert("L"))
            jf, j, f = jf_score(gt, pr, labels=d["labels"], return_parts=True)
            per.append({"dataset": d["name"], "id": it["id"], "jf": jf, "j": j, "f": f, "error": ""})
    res = _result(name, datasets, per, _run_dir(out_dir, name), {"pred": [str(_pred_dir_for(pd, d["name"])) for d, pd in zip(datasets, preds)]})
    if verbose:
        print_score(res)
    return res


# ================================================================ 비교

def _load(run):
    if isinstance(run, dict):
        return run["name"], {(r["dataset"], r["id"]): r for r in run["per_image"]}
    d = Path(run).expanduser()
    name = json.loads((d / "summary.json").read_text(encoding="utf-8"))["name"]
    rows = {}
    for r in csv.DictReader(open(d / "per_image.csv", encoding="utf-8")):
        rows[(r["dataset"], r["id"])] = {"jf": float(r["jf"]), "j": float(r["j"]), "f": float(r["f"])}
    return name, rows


def compare(run_a, run_b, verbose=True):
    """두 실행(실행 폴더 또는 evaluate 결과)을 같은 사진끼리 비교한다.

    같은 사진만 골라 평균을 다시 내고, 차이(A − B)가 우연으로 날 수 있는 크기인지 함께 알려 준다
    (같은 사진끼리 짝지어 2,000번 다시 뽑아 본 95% 범위가 0을 포함하면 "같은 수준").
    """
    na, a = _load(run_a)
    nb, b = _load(run_b)
    keys = sorted(set(a) & set(b))
    if not keys:
        raise ValueError("두 실행에 같은 사진이 없습니다 (데이터셋 이름과 id가 같아야 합니다)")
    out = {"a": na, "b": nb, "n_common": len(keys)}
    for k in ("jf", "j", "f"):
        out[f"a_{k}"] = float(np.mean([a[x][k] for x in keys]))
        out[f"b_{k}"] = float(np.mean([b[x][k] for x in keys]))
    d = np.array([a[x]["jf"] - b[x]["jf"] for x in keys])
    idx = np.random.default_rng(0).integers(0, len(d), size=(2000, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    out["diff_jf"] = float(d.mean())
    out["clear"] = bool(lo > 0 or hi < 0)
    if out["clear"]:
        win = na if d.mean() > 0 else nb
        out["verdict"] = f"{win}가 J&F {abs(d.mean()):.3f} 높습니다 (우연으로 보기 어려운 차이)"
    else:
        out["verdict"] = f"차이 {d.mean():+.3f}: 같은 수준입니다 (우연으로도 날 수 있는 차이)"
    if verbose:
        w = max(len(na), len(nb))
        print(f"  A {na:<{w}}  J&F {out['a_jf']:.3f}   (J {out['a_j']:.3f} · F {out['a_f']:.3f})")
        print(f"  B {nb:<{w}}  J&F {out['b_jf']:.3f}   (J {out['b_j']:.3f} · F {out['b_f']:.3f})")
        print(f"  → {out['verdict']} · 같은 사진 {len(keys)}장 기준")
    return out


# ================================================================ 자체 시험

def selftest(data_dir=None):
    """답을 아는 경우로 지표·라벨 변환·데이터셋·채점 흐름을 시험한다. 통과하면 True (hairseg-v1-10k가 필요)"""
    ok_all = True

    def check(cond, msg):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(("  통과 " if cond else "  실패 ") + msg)

    hs = hairseg("test", data_dir, check=False)
    disk = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    pick = [hs["items"][0], next(it for it in hs["items"] if it["id"].startswith("lapa"))]
    for it in pick:
        gt = _read_gt(it["gt"])
        hair, valid = gt == 2, gt != 255
        sid = it["id"]
        check(jf_score(gt, hair, return_parts=True) == (1.0, 1.0, 1.0), f"{sid}: 정답 그대로 → J = F = J&F = 1")
        check(jf_score(gt, np.zeros_like(hair), return_parts=True) == (0.0, 0.0, 0.0), f"{sid}: 빈 예측 → 0")
        sh = np.zeros_like(hair)
        sh[:, 2:] = hair[:, :-2]
        jf, j, f = jf_score(gt, sh, return_parts=True)
        check(f > 0.99 and j < 1, f"{sid}: 2px 옆으로 → F ≈ 1 ({f:.3f}), J < 1 ({j:.3f})")
        f5 = f_score(gt, cv2.dilate(hair.astype(np.uint8), disk(5)).astype(bool))
        check(f5 < 0.2, f"{sid}: 5px 넓힘 → F 급락 ({f5:.3f})")
        check(jf_score(gt, hair | ~valid) == 1.0, f"{sid}: 무시 영역(255)에 칠한 것은 점수에 영향 없음")
        pr = cv2.dilate(hair.astype(np.uint8), disk(2)).astype(bool)
        jf, j, f = jf_score(gt, pr, return_parts=True)
        check(abs(jf - (j + f) / 2) < 1e-12 and j == j_score(gt, pr) and f == f_score(gt, pr), f"{sid}: J&F = (J + F) / 2, 세 함수 값이 서로 맞음")
        same = [jf_score(gt, pr, labels="hairseg"), jf_score(hair, pr, ignore=~valid),
                jf_score(gt, pr, labels={"hair": [2], "ignore": [255]}), jf_score(gt, pr.astype(np.float32) * 0.8),
                jf_score(np.where(hair, 255, 0).astype(np.uint8), pr, labels="binary", ignore=~valid)]
        check(all(x == jf for x in same), f"{sid}: 라벨 형식(auto·hairseg·bool·직접 지정·이진 0/255)과 예측 형식을 바꿔도 같은 값")
    b = np.zeros((64, 64), bool)
    b[10:30, 5:50] = True
    for x, msg in ((b, "bool"), (b.astype(np.float32) * 0.9, "확률"), (b.astype(np.uint8) * 255, "0/255"), (b.astype(np.uint8), "0/1"),
                   (b[None], "(1, H, W)")):
        check(np.array_equal(to_mask(x, b.shape), b), f"to_mask: {msg}")
    for x, msg in ((np.zeros((32, 32), bool), "크기가 다르면 오류"), (np.full((64, 64), np.nan, np.float32), "NaN이면 오류"),
                   (np.full((64, 64), 3.0, np.float32), "0~1 밖 float이면 오류"), (np.full((64, 64), "x"), "문자열이면 오류")):
        try:
            to_mask(x, b.shape)
            check(False, f"to_mask: {msg}")
        except (ValueError, TypeError):
            check(True, f"to_mask: {msg}")
    # 내 데이터셋(folder) 두 개를 한 번에: 정답을 아는 모델 → 1점, 빈 모델 → 0점, 저장한 마스크 채점 = 모델 채점
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        lookup = {}
        for k, chunk in enumerate((hs["items"][:4], hs["items"][4:7])):
            for sub in ("img", "gt"):
                (tmp / f"ds{k}" / sub).mkdir(parents=True)
            for it in chunk:
                img = np.asarray(Image.open(it["image"]).convert("RGB"))
                gt = _read_gt(it["gt"])
                Image.fromarray(img).save(tmp / f"ds{k}" / "img" / f"{it['id']}.png")
                Image.fromarray(np.where(gt == 2, 255, 0).astype(np.uint8)).save(tmp / f"ds{k}" / "gt" / f"{it['id']}.png")
                lookup[hashlib.sha256(img.tobytes()).hexdigest()] = gt == 2
        data = [folder(tmp / f"ds{k}" / "gt", images=tmp / f"ds{k}" / "img", name=f"ds{k}") for k in range(2)]
        perfect = evaluate(lambda im: lookup[hashlib.sha256(im.tobytes()).hexdigest()], "perfect", data, tmp / "runs", verbose=False)
        empty = evaluate(lambda im: np.zeros(im.shape[:2], bool), "empty", data, tmp / "runs", verbose=False)
        check(perfect["jf"] == 1.0 and perfect["n"] == 7 and [d["n"] for d in perfect["datasets"]] == [4, 3],
              "evaluate: 데이터셋 2개(4장·3장), 정답을 아는 모델 → 1점, 7장 모두 채점")
        check(empty["jf"] == 0.0, "evaluate: 빈 마스크 모델 → 0점")
        again = evaluate_folder([perfect["run_dir"], perfect["run_dir"]], data, "again", tmp / "runs", verbose=False)
        check(again["jf"] == perfect["jf"] and again["n"] == 7, "evaluate_folder: 저장한 마스크 채점 = 모델 채점")
        c = compare(perfect["run_dir"], again["run_dir"], verbose=False)
        check(c["diff_jf"] == 0 and not c["clear"], "compare: 같은 결과끼리 → 차이 0, 같은 수준")
        c = compare(perfect["run_dir"], empty["run_dir"], verbose=False)
        check(c["clear"] and c["diff_jf"] == 1.0, "compare: 1점 vs 0점 → 확실한 차이")
        bad = evaluate(lambda _im: np.zeros((8, 8), bool), "bad", data, tmp / "runs", on_error="zero", verbose=False)
        check(bad["n_errors"] == 7 and bad["jf"] == 0.0, 'evaluate: on_error="zero"면 크기가 틀린 출력도 0점으로 기록하고 계속')
    print("자체 시험:", "모두 통과" if ok_all else "실패가 있습니다")
    return ok_all


def main():
    ap = argparse.ArgumentParser(description="eval_methods: 머리카락 분리 채점 (점수 J&F = (J + F) / 2, 경계 ±3px)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="예) python eval_methods.py --pred my_masks                     (hairseg 시험 1,000장)\n"
                                        "    python eval_methods.py --pred my_masks --gt 정답폴더       (내 데이터셋)")
    ap.add_argument("--pred", action="append", help="예측 마스크 폴더 (여러 데이터셋이면 --gt와 짝지어 여러 번)")
    ap.add_argument("--gt", action="append", help="정답 폴더. 없으면 hairseg-v1-10k (기본 test)")
    ap.add_argument("--labels", default="auto", choices=["auto", "hairseg", "binary"], help="정답 라벨 형식 (기본 auto)")
    ap.add_argument("--split", default="test", help="--gt 없이 쓸 hairseg 나누기 (test·val·train)")
    ap.add_argument("--data", help="hairseg-v1-10k 폴더 (기본: HAIR_EVAL_DATA → /mnt/hairseg-v1-10k → ~/workspace/p/data/hairseg-v1-10k)")
    ap.add_argument("--name", help="실행 이름 (기본: 예측 폴더 이름)")
    ap.add_argument("--out", default="eval_runs", help="결과를 둘 폴더 (기본 ./eval_runs)")
    ap.add_argument("--show", metavar="RUN", help="저장된 실행의 점수 다시 보기")
    ap.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), help="두 실행을 같은 사진끼리 비교")
    ap.add_argument("--selftest", action="store_true", help="채점 코드 자체 시험")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a.data) else 1)
    if a.show:
        show(a.show)
        return
    if a.compare:
        compare(*a.compare)
        return
    if not a.pred:
        ap.error("--pred, --show, --compare, --selftest 중 하나가 필요합니다. 모델을 바로 채점하려면 파이썬에서 evaluate(predict)를 쓰세요")
    if a.gt:
        if len(a.gt) != len(a.pred):
            ap.error(f"--pred {len(a.pred)}개와 --gt {len(a.gt)}개를 같은 수로 짝지어 주세요")
        data = [folder(g, labels=a.labels) for g in a.gt]
    else:
        if len(a.pred) != 1:
            ap.error("--gt 없이는 --pred를 하나만 줄 수 있습니다 (hairseg 시험셋과 비교)")
        data = [hairseg(a.split, a.data)]
    evaluate_folder(a.pred, data, a.name, a.out)


if __name__ == "__main__":
    main()
