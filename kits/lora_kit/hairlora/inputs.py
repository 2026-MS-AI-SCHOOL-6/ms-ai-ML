"""입력 만들기 규칙. 학습(입력 사진 · 손실 가중치)과 서비스(손님 사진 · 되붙이기)가 이 파일 하나를 같이 쓴다 (2026-11-16 확정)

스타일 그리기 입력 = 원본에서 "가린 곳"을 회색 128로 칠한 사진
  가린 곳 = (최장 길이 틀 ∪ 옛 머리를 15px 넓힌 곳) − 남길 얼굴
    - 최장 길이 틀: train 사람 중 3% 이상이 LONG 머리를 둔 자리 (erase_zones.npz, 얼굴 상자 기준 좌표). 요청 기장과 상관없이 누구에게나 같다
    - 옛 머리: 팀 SegFormer가 찾은 머리카락 (학습 = 서비스)
    - 남길 얼굴 = 눈썹~턱 영역을 4px 안으로 줄인 곳 중 머리카락이 아닌 곳. 얼굴은 칠하지 않고 그대로 둔다
      학습: K-Hairstyle 라벨 polygon2 (원본부터 흐림 처리된 영역). 서비스: 손님 얼굴의 눈썹~턱 (예: dlib 68점의 턱선 · 눈썹 점을 감싼 다각형)
  얼굴 상자 = 눈썹~턱 영역의 상자 (마스크로 아래가 가려진 얼굴은 높이를 너비로 짐작). 틀을 이 상자에 맞춰 놓는다
염색만 입력 = 원본 그대로 (얼굴도 그대로)
손실 가중치 (16×16px 칸마다, 학습에 쓰는 값 32×32칸과 같은 격자)
  화소 가중치: 정답 머리카락(라벨 + 4px) 2 · 가린 곳 중 머리 아닌 곳 1 · 나머지 0.5 → 칸마다 평균
  흐린 얼굴(polygon2를 4px 넓힌 곳)이 한 화소라도 닿는 칸은 0 (모자이크와 그 가장자리를 배우지 않게)
되붙이기 (평가 · 서비스) = (새 머리 ∪ 옛 머리 15px) − 남길 얼굴만 결과에서 가져오고, 나머지는 원본 (경계 8px 섞기)
근거: plan_LoRA.md 3절 · 9절, research.md 6-5절
"""
from pathlib import Path

import cv2
import numpy as np

DIL = 15            # 옛 머리 넓히기 (px, 512px 사진)
CORE_ERODE = 4      # 남길 얼굴을 안으로 줄이는 폭 (px)
FILL = 128          # 가린 곳의 회색
FEATHER = 8         # 되붙일 때 경계를 섞는 폭 (px)
ZONE = "LONG"       # 최장 길이 틀
CELL = 16           # 학습 값 한 칸 = 16×16px (VAE 8배 축소 + 2×2 묶기)
BLUR_MARGIN = 4     # 흐린 얼굴 가장자리 여유 (px). 흐림 덩어리의 각진 테두리까지 0으로 (2026-11-16 train 1,000장 측정: 바깥 4px부터 원래 무늬)
HAIR_MARGIN = 4     # 정답 머리카락 넓히기 (px)
W_HAIR, W_HIDDEN, W_VISIBLE = 2.0, 1.0, 0.5
MASK_ASPECT = 0.7   # 얼굴 영역 높이 ÷ 너비가 이보다 작으면 마스크로 아래가 가려진 얼굴 (preprocess.py와 같은 값)
FACE_ASPECT = 1.0   # 가려진 얼굴은 높이를 너비 × 이 값으로 짐작한다
LENGTHS = ("VERY_SHORT", "SHORT", "CHIN_LENGTH", "SHOULDER_LENGTH", "LONG")
ZONES_FILE = Path(__file__).with_name("erase_zones.npz")


def ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask, r):
    return cv2.dilate(mask.astype(np.uint8), ellipse(r)).astype(bool) if r > 0 else mask.astype(bool)


def bbox(polys):
    """다각형 목록 [[[x, y], ...], ...] → (x0, y0, x1, y1). 점이 없으면 None"""
    pts = [p for poly in polys or [] for p in poly]
    if not pts:
        return None
    a = np.asarray(pts, dtype=np.float64)
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())


def face_ok(polys):
    b = bbox(polys)
    return b is not None and b[2] - b[0] >= 4 and b[3] - b[1] >= 4


def poly_mask(polys, shape):
    m = np.zeros(shape[:2], np.uint8)
    for p in polys or []:
        if len(p):
            cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
    return m.astype(bool)


def face_box(polys):
    """눈썹~턱 다각형 → 얼굴 상자. 마스크로 아래가 가려진 얼굴(높이/너비 < 0.7)은 높이를 너비로 짐작한다"""
    x0, y0, x1, y1 = bbox(polys)
    fw, fh = x1 - x0, y1 - y0
    if fh / fw < MASK_ASPECT:
        y1 = y0 + FACE_ASPECT * fw
    return x0, y0, x1, y1


def chin_and_height(box):
    """기장 재기용: (턱 y, 얼굴 높이). preprocess.chin_drop과 같은 정의"""
    return box[3], box[3] - box[1]


class Zones:
    """기장마다 머리가 올 수 있는 범위 (얼굴 상자 기준 격자). 이 키트는 LONG(최장 길이 틀)만 쓴다"""

    def __init__(self, path=ZONES_FILE):
        z = np.load(path)
        self.canon = (int(z["canon"][0]), int(z["canon"][1]))          # (가로, 세로) = (160, 200)
        self.u = (float(z["u_range"][0]), float(z["u_range"][1]))      # 얼굴 너비 단위, 얼굴 가운데가 0
        self.v = (float(z["v_range"][0]), float(z["v_range"][1]))      # 얼굴 높이 단위, 얼굴 상자 위가 0
        self.zone = {ln: z[ln].astype(bool) for ln in LENGTHS}

    def to_canon(self, box):
        x0, y0, x1, y1 = box
        fw, fh, cx = x1 - x0, y1 - y0, (x0 + x1) / 2
        su, sv = self.canon[0] / (self.u[1] - self.u[0]), self.canon[1] / (self.v[1] - self.v[0])
        return np.array([[su / fw, 0, -cx * su / fw - self.u[0] * su], [0, sv / fh, -y0 * sv / fh - self.v[0] * sv]], np.float64)

    def warp_from(self, canon_mask, box, shape):
        return cv2.warpAffine(canon_mask.astype(np.uint8), cv2.invertAffineTransform(self.to_canon(box)), (shape[1], shape[0]),
                              flags=cv2.INTER_NEAREST) > 0

    def max_zone(self, box, shape):
        return self.warp_from(self.zone[ZONE], box, shape)


def core_of(face_mask, hair):
    """남길 얼굴: 눈썹~턱 영역을 CORE_ERODE px 안으로 줄인 곳 중 머리카락이 아닌 곳. 입력에서 칠하지 않고 그대로 둔다"""
    return cv2.erode(face_mask.astype(np.uint8), ellipse(CORE_ERODE)).astype(bool) & ~hair.astype(bool)


def style_hole(hair, face_mask, box, zones):
    """가린 곳 (bool). hair: SegFormer 머리카락, face_mask: 눈썹~턱 영역, box: face_box"""
    shape = hair.shape
    return (zones.max_zone(box, shape) | dilate(hair, DIL)) & ~core_of(face_mask, hair)


def style_input(img, hole, fill=FILL):
    x = img.copy()
    x[hole] = fill
    return x


def cells(mask_or_weight, cell=CELL):
    """(H, W) → (H/cell, W/cell) 칸 평균"""
    a = np.asarray(mask_or_weight, np.float32)
    h, w = a.shape
    return a.reshape(h // cell, cell, w // cell, cell).mean((1, 3))


def blur_cells(blur_mask, cell=CELL, margin=BLUR_MARGIN):
    """흐린 얼굴(polygon2)을 margin px 넓힌 곳이 한 화소라도 닿는 칸 (bool, 칸 격자)"""
    return cells(dilate(blur_mask, margin), cell) > 0


def style_weights(target_hair, hole, blur_mask):
    """스타일 쌍의 칸 가중치 (32×32 float32). target_hair: 라벨 머리카락(정답), hole: 가린 곳, blur_mask: polygon2"""
    w = np.full(hole.shape, W_VISIBLE, np.float32)
    w[hole] = W_HIDDEN
    w[dilate(target_hair, HAIR_MARGIN)] = W_HAIR
    cw = cells(w)
    cw[blur_cells(blur_mask)] = 0.0
    return cw


def dye_region(old_hair, new_hair, core, r=6):
    """염색 쌍에서 결과를 가져올 곳: (옛 머리 ∪ 새 머리)를 r px 넓힌 곳 − 남길 얼굴"""
    return dilate(old_hair | new_hair, r) & ~core


def dye_weights(region, blur_mask):
    """염색 쌍의 칸 가중치: 염색한 머리 자리 2 · 나머지 0.5 · 흐린 얼굴이 닿는 칸 0"""
    w = np.full(region.shape, W_VISIBLE, np.float32)
    w[region] = W_HAIR
    cw = cells(w)
    cw[blur_cells(blur_mask)] = 0.0
    return cw


def feather(mask, px=FEATHER):
    region = dilate(mask, 2).astype(np.float32)
    return cv2.GaussianBlur(region, (0, 0), px / 3)[..., None]


def blend(orig, gen, mask, px=FEATHER):
    w = feather(mask, px)
    return (orig.astype(np.float32) * (1 - w) + gen.astype(np.float32) * w).round().astype(np.uint8)


def paste_back(orig, gen, new_hair, old_hair, core):
    """평가 · 서비스의 마지막 단계: (새 머리 ∪ 옛 머리 15px) − 남길 얼굴만 결과에서 가져온다. 얼굴은 늘 원본"""
    return blend(orig, gen, (new_hair | dilate(old_hair, DIL)) & ~core)
