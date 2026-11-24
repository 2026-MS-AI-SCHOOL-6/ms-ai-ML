"""덧뚫기 (학습 때만): 스타일 쌍의 가린 곳에 다른 학습 사진(중단발 · 롱)의 머리 모양을 이 사람 얼굴 상자에 맞춰 더 뚫는다 (2026-11-18)

왜
  지금 규칙(inputs.style_hole = 롱 틀 ∪ 머리 15px)에서는 '롱 틀 밖으로 튀어나온 회색 = 그 사람 머리'가 늘 맞는다.
  그래서 모델이 회색 모양으로 기장을 읽고 지시문을 덜 따른다(윤곽 단서: B final 줄이기 5/12).
  다른 사람 머리 모양을 덧뚫으면 튀어나온 회색이 머리일 수도, 배경일 수도 있게 된다.
  덧뚫은 자리의 정답은 이 사람의 배경 · 옷 · 몸이라 '회색을 배경으로 채우기'도 배운다.
  학습 3,000장 측정(lab/mask_policy_study.py): 회색만 보고 기장 5등급 맞히기 지금 53% → 2개 덧뚫기 28% (바닥선 25%)
서비스 입력(service_input.py · inputs.style_hole)은 바꾸지 않는다. 학습 데이터(data.style_example)에서만 쓴다.
켜기: python train.py --set train.distract_k=3 (기본 0 = 끔 = 키트 원래 동작). 학습 스타일 쌍에만 쓰고 검증 손실 · 저장 때 평가는 지금 규칙 T 그대로

모음 (build_pool → prep/distract_pool.npz)
  - 대상: 학습 사진 중 중단발 · 롱
  - 내용: 머리(measure.clean_hair로 떨어진 잡음 제거)를 15px 넓혀 얼굴 상자 기준 격자(160×200)로 옮긴 것
  - 함께 둔 정보: 원래 사진 테두리의 격자 위 사각형, 머리가 닿은 테두리(아래 · 왼쪽 · 오른쪽 · 위), 격자 위 넓이
  - 불량 제외 (MAX_CANON_AREA): 격자 위 넓이가 0.30을 넘는 것(상위 약 1%)은 쓰지 않는다.
    뒷모습 · 옆모습이라 얼굴 상자가 작거나 엉뚱하게 잡혀 머리가 크게 부푼 것들이다(전체 검사 그림 pool_largest12.jpg)
뽑기 (Distractor.augment)
  - 잘린 줄 막기: 원래 사진 테두리에서 잘린 머리를 쓰면, 그 잘린 줄이 이 사진 안에 곧은 선으로 남아 '가짜 구멍' 티가 난다.
    머리가 닿은 쪽 테두리가 이 사진 테두리보다 안쪽(TOL칸 넘게)이면 그 항목은 뽑지 않는다
  - 개수: K개를 합친다
  - 경계: 격자(1칸 ≈ 3~5px)에서 옮기면 계단처럼 각지는데, 진짜 머리 15px 경계는 매끈하다.
    '각진 회색 = 가짜'를 배우지 않게 선형 보간 → 칸 크기의 0.6배로 흐림 → 반으로 잘라 매끈하게 만든다
  - 상한: 결과가 상한(지운 넓이 · 늘어난 넓이 · 남는 곳)을 넘으면 TRIES번까지 다시 뽑는다. 그래도 넘으면 개수를 하나씩 줄인다
    전체 26,303장 검사(상한 없음): 3번 중 가장 나쁜 뽑기에서 332장(1.26%)이 남는 곳 < 10% · 지운 넓이 > 85% · 늘어난 넓이 > 25%p
    (지금 규칙 T만으로는 0장, 최대 76%) → 상한 0.80 · 0.25 · 0.15
"""
import cv2
import numpy as np

from . import inputs as I
from . import measure as MS

SRC_LENGTHS = ("SHOULDER_LENGTH", "LONG")
POOL_NAME = "distract_pool.npz"   # prep 폴더 안 (lab/distract_check.py가 만듦)
SETTINGS = ("MAX_AREA", "MAX_ADD", "MIN_VISIBLE", "MAX_CANON_AREA", "TOL", "EDGE_SIGMA", "TRIES")   # 학습 저장 상태에 함께 적는 값
K = 2                # 덧뚫을 머리 개수 (학습은 train.distract_k로 정함. 2026-11-18 사용자 결정 K=3)
TOL = 2              # 잘린 줄 허용 (격자 칸, 1칸 = 얼굴 높이의 0.04 ≈ 5px)
MAX_AREA = 0.80     # 지운 넓이 상한 (사진 비율). 지금 규칙 T의 최대는 0.76
MAX_ADD = 0.25      # 덧뚫기로 늘어난 넓이 상한
MIN_VISIBLE = 0.15  # 가린 곳 · 남길 얼굴 밖에 남는 넓이 하한. T의 최소는 0.136 (그런 사진은 덧뚫지 않고 T 그대로)
MAX_CANON_AREA = 0.30   # 모음에서 뺄 큰 머리 (격자 위 넓이)
EDGE_SIGMA = 0.6        # 경계 흐림 = 격자 칸 크기(px)의 이 배
TRIES = 4


def canon_rect(M, shape):
    """사진 테두리 → 격자 위 사각형 (c0, r0, c1, r1). to_canon은 축 정렬 확대 + 이동뿐이다"""
    h, w = shape[:2]
    return np.array([M[0, 2], M[1, 2], M[0, 0] * w + M[0, 2], M[1, 1] * h + M[1, 2]], np.float32)


def pool_entry(hair, box, zones):
    """학습 사진 하나의 SegFormer 머리 → (격자 위 머리 15px bool (200, 160), 테두리 사각형, 닿은 테두리 (아래, 왼, 오른, 위))"""
    hair = MS.clean_hair(hair)
    dh = I.dilate(hair, I.DIL)
    M = zones.to_canon(box)
    gw, gh = zones.canon
    canon = cv2.warpAffine(dh.astype(np.uint8), M, (gw, gh), flags=cv2.INTER_NEAREST) > 0
    touch = np.array([dh[-1].any(), dh[:, 0].any(), dh[:, -1].any(), dh[0].any()])
    return canon, canon_rect(M, dh.shape), touch


class Distractor:
    def __init__(self, path, zones=None, k=K, max_area=MAX_AREA, max_add=MAX_ADD, min_visible=MIN_VISIBLE, tries=TRIES,
                 max_canon_area=MAX_CANON_AREA, smooth=True):
        z = np.load(path)
        keep = z["area"] <= max_canon_area if max_canon_area is not None else np.ones(len(z["area"]), bool)
        self.packed, self.rect, self.touch = z["masks"][keep], z["rect"][keep], z["touch"].astype(bool)[keep]
        self.src_ids = z["ids"][keep]
        self.smooth = smooth
        self.zones = zones or I.Zones()
        self.gw, self.gh = self.zones.canon
        self.k, self.max_area, self.max_add, self.min_visible, self.tries = k, max_area, max_add, min_visible, tries

    def __len__(self):
        return len(self.packed)

    def mask(self, j):
        return np.unpackbits(self.packed[j])[: self.gw * self.gh].reshape(self.gh, self.gw).astype(bool)

    def eligible(self, rect_t, tol=TOL):
        """이 사진(rect_t)에 써도 잘린 줄이 안 보이는 항목 (bool N)"""
        c0, r0, c1, r1 = rect_t
        s = self.rect
        bad = (self.touch[:, 0] & (s[:, 3] < r1 - tol)) | (self.touch[:, 1] & (s[:, 0] > c0 + tol)) | \
              (self.touch[:, 2] & (s[:, 2] < c1 - tol)) | (self.touch[:, 3] & (s[:, 1] > r0 + tol))
        return ~bad

    def extra(self, box, shape, rng, k, ok=None):
        """뽑은 k개를 합쳐 이 사진 좌표로 → (bool (H, W), 뽑은 번호들)"""
        cand = np.flatnonzero(ok) if ok is not None else np.arange(len(self))
        if k <= 0 or len(cand) == 0:
            return np.zeros(shape[:2], bool), []
        js = rng.choice(cand, size=min(k, len(cand)), replace=False)
        u = np.zeros((self.gh, self.gw), bool)
        for j in js:
            u |= self.mask(j)
        return self.warp(u, box, shape), [int(j) for j in js]

    def warp(self, u, box, shape):
        """격자 bool → 사진 bool. smooth면 선형 보간 + 칸 크기 맞춤 흐림으로 계단 경계를 없앤다"""
        if not self.smooth:
            return self.zones.warp_from(u, box, shape)
        M = self.zones.to_canon(box)
        w = cv2.warpAffine(u.astype(np.uint8) * 255, cv2.invertAffineTransform(M), (shape[1], shape[0]), flags=cv2.INTER_LINEAR)
        cell = max(1.0 / M[0, 0], 1.0 / M[1, 1])                       # 격자 1칸 = 사진 몇 px
        return cv2.GaussianBlur(w, (0, 0), EDGE_SIGMA * cell) > 127

    def augment(self, hole, box, core, rng, check_edges=True):
        """hole: inputs.style_hole 결과 (남길 얼굴 이미 빠짐) → (덧뚫은 hole, 정보 dict)"""
        shape = hole.shape
        ok = self.eligible(canon_rect(self.zones.to_canon(box), shape)) if check_edges else None
        base = float(hole.mean())
        for k in range(self.k, 0, -1):
            for _ in range(self.tries):
                ex, js = self.extra(box, shape, rng, k, ok)
                new = (hole | ex) & ~core
                area = float(new.mean())
                vis = float((~new & ~core).mean())
                if (self.max_area is None or area <= self.max_area) and (self.max_add is None or area - base <= self.max_add) and \
                        (self.min_visible is None or vis >= self.min_visible):
                    return new, {"k": len(js), "ids": js, "area": area, "added": area - base, "visible": vis}
        return hole, {"k": 0, "ids": [], "area": base, "added": 0.0, "visible": float((~hole & ~core).mean())}
