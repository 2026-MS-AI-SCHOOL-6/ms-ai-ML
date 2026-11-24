"""그린 결과 재기: 기장 등급 · 머리색 · 염색 모양 유지 · 얼굴 근처 흐림 (2026-11-15~16 T4 시험과 같은 자)"""
import cv2
import numpy as np

from . import inputs as I

CUTS = (-0.54, -0.20, 0.47, 1.21)        # preprocess.py와 같은 기장 경계 (턱 아래 길이 ÷ 얼굴 높이)
LENGTH_ORDER = list(I.LENGTHS)
PAD = np.array([124, 116, 105])          # hairseg-v1-10k가 사진 밖을 채운 색 (선명한 얼굴 평가 사진)


def clean_hair(hair, orig=None):
    """기장을 잴 머리카락만: 사진 밖 채움 화소를 빼고, 가장 큰 덩어리와 25px 안으로 붙은 덩어리(300px 이상)만"""
    h = hair.copy()
    if orig is not None:
        h &= ~(np.abs(orig.astype(int) - PAD).max(-1) <= 3)
    n, lab, st, _ = cv2.connectedComponentsWithStats(h.astype(np.uint8), 8)
    if n <= 2:
        return h
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    near = cv2.dilate((lab == big).astype(np.uint8), I.ellipse(25)).astype(bool)
    keep = [i for i in range(1, n) if i == big or (st[i, cv2.CC_STAT_AREA] >= 300 and near[lab == i].any())]
    return np.isin(lab, keep)


def length_class(hair, chin, fh):
    """머리카락 아래끝이 턱 아래로 내려온 길이 ÷ 얼굴 높이 → (등급, 잰 값). 머리를 못 찾으면 ("none", nan)"""
    ys = np.where(hair.any(1))[0]
    if not len(ys):
        return "none", float("nan")
    L = (ys.max() - chin) / fh
    c = CUTS
    cls = LENGTH_ORDER[0 if L < c[0] else 1 if L < c[1] else 2 if L < c[2] else 3 if L < c[3] else 4]
    return cls, float(L)


def class_gap(got, want):
    if got not in LENGTH_ORDER:
        return None
    return LENGTH_ORDER.index(got) - LENGTH_ORDER.index(want)


# ---------------------------------------------------------------- 색
def lab_img(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.stack([lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128], -1)


def hex_rgb(h):
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def targets(colors):
    """카탈로그 색 → Lab (hexCode 견본)"""
    return {c["id"]: lab_img(np.uint8([[hex_rgb(c["hexCode"])]]))[0, 0] for c in colors}


def _hue(a, b):
    return float(np.degrees(np.arctan2(b, a)) % 360)


def score_color(med, cid, tgt):
    """잰 머리색(Lab) vs 카탈로그: 가까운 순위(rank, 1이 가장 가까움) · ΔE · 색상각 차이(색이 뚜렷한 목표만)"""
    d = {k: float(np.linalg.norm(med - v)) for k, v in tgt.items()}
    order = sorted(d, key=d.get)
    t = tgt[cid]
    ct, cm = float(np.hypot(t[1], t[2])), float(np.hypot(med[1], med[2]))
    r = {"rank": order.index(cid) + 1, "dE": round(d[cid], 1), "L": round(float(med[0]), 1), "C": round(cm, 1), "nearest": order[0]}
    if ct >= 15:
        r["chromatic"] = True
        r["no_color"] = cm < 5
        dh = abs(_hue(med[1], med[2]) - _hue(t[1], t[2]))
        r["dh"] = round(min(dh, 360 - dh), 1) if cm >= 5 else None
    return r


def hair_color(img, region):
    return np.median(lab_img(img)[region], axis=0)


def struct_corr(a, b, reg):
    """머릿결 무늬(밝기에서 큰 흐름을 뺀 잔무늬)의 상관. 1 = 가닥이 그대로"""
    hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 4)                                   # noqa: E731
    x, y = hp(lab_img(a)[..., 0])[reg], hp(lab_img(b)[..., 0])[reg]
    if len(x) < 50 or x.std() < 1e-3 or y.std() < 1e-3:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 3)


# ---------------------------------------------------------------- 얼굴 근처 흐림
def texture(img):
    """잔무늬 세기: 회색조 − 살짝 흐린 것(σ=1)의 절댓값을 3×3 평균. K-Hairstyle 흐린 얼굴 안은 약 0.24, 보통 피부 · 배경은 1~4"""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.blur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0)), (3, 3))


def blur_share(img, region, thr=0.5):
    """region 안에서 흐림처럼 매끈한 화소의 비율 (모자이크 · 흐림이 생겼는지 보는 자)"""
    if region.sum() < 100:
        return None
    return round(float((texture(img)[region] < thr).mean()), 3)
