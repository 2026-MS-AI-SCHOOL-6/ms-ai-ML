"""서비스 선택 모드(/v1/transform)의 klein 입력 만들기 — T 규칙 (2026-11-16 사용자 확정). 학습(lora4b_kit)과 같은 함수를 쓴다

같은 폴더에 둘 것: inputs.py · erase_zones.npz (lora4b_kit/hairlora에서 그대로 복사한 학습 파일. 고치지 않는다)
입력: 512×512 RGB 사진 + 팀 SegFormer-B5(좌우 뒤집기 TTA)의 머리카락(클래스 2) · 얼굴(클래스 1) bool 마스크
출력: klein에 넣을 사진(지운 곳 = 회색 128)과 지운 곳 마스크

규칙 = 학습 입력과 같은 "(최장 길이 틀 ∪ 머리 15px) − 남길 얼굴"을 회색 128로 칠함
  학습은 얼굴로 K-Hairstyle 라벨 polygon2(눈썹~턱)를 썼다. 서비스에는 그 라벨이 없으므로 SegFormer 얼굴을 눈썹~턱으로 맞춘다.
  SegFormer 얼굴은 이마 · 귀까지 들어가서 눈썹~턱보다 높이 1.36배, 너비 1.16배다(선명한 얼굴 23명, dlib 눈썹~턱과 견줌).
  그래서 턱 = SegFormer 얼굴 아래끝, 높이 = SegFormer 높이 ÷ 1.36, 너비 = SegFormer 너비 ÷ 1.16(가운데 기준)으로 상자를 만들고,
  그 위(이마)와 좌우 밖(귀)은 남기지 않는다 → 이마는 회색으로 지워진다.
  학습 입력에서도 이마는 286/286장 모두 지워져 있었다. 이마를 보여 주면 옛 머리선 · 앞머리 모양이 새어
  새 머리가 그 모양을 따라간다(F 규칙 시험: 이마를 새 머리가 덮은 비율 3~4%, 단발 기장 3/6 ↔ T 14~23%, 5/6).
"""
import cv2
import numpy as np

try:
    from . import inputs as I          # 패키지 안에서
except ImportError:                    # 같은 폴더에서 바로 import할 때
    import inputs as I

FACE_H = 1.36      # SegFormer 얼굴 높이 ÷ 눈썹~턱 높이
FACE_W = 1.16      # SegFormer 얼굴 너비 ÷ 눈썹~턱 너비
MIN_FACE = 0.005   # 얼굴이 사진의 0.5% 미만이면 못 찾은 것으로 본다 (서버 참고 사진 모드 REF_MIN_FACE와 같은 값. 서버가 정함)
_ZONES = None


class NoFace(ValueError):
    """얼굴을 찾지 못함 → 서버는 422로 돌려준다"""


def zones():
    global _ZONES
    if _ZONES is None:
        _ZONES = I.Zones()             # erase_zones.npz (최장 길이 틀)
    return _ZONES


def main_component(mask):
    """가장 큰 덩어리만 (뒤에 찍힌 다른 사람 얼굴을 뺀다). 키트 hairlora/seg.py의 main_component와 같다"""
    n, lb, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return mask.astype(bool) if n <= 2 else lb == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def seg_face_box(face, H=FACE_H, W=FACE_W):
    """SegFormer 얼굴(가장 큰 덩어리, bool) → 학습 규칙의 눈썹~턱 상자 (x0, y0, x1, y1)와 남길 얼굴 후보 마스크"""
    ys, xs = np.where(face)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    cx, w, h = (x0 + x1) / 2, (x1 - x0) / W, (y1 - y0) / H
    box = (cx - w / 2, y1 - h, cx + w / 2, float(y1))
    keep = face.copy()
    keep[: int(round(box[1])), :] = False                          # 이마 (눈썹 선 위)
    keep[:, : max(int(round(box[0])), 0)] = False                  # 귀 쪽
    keep[:, int(round(box[2])) + 1:] = False
    return box, keep


def transform_input(img, hair, face_seg):
    """img: (512, 512, 3) uint8 RGB · hair · face_seg: SegFormer bool (512, 512) → (klein 입력 uint8, 지운 곳 bool)
    얼굴을 못 찾으면 NoFace"""
    img = np.asarray(img)
    hair, face_seg = np.asarray(hair, bool), np.asarray(face_seg, bool)
    if img.shape[:2] != hair.shape or hair.shape != face_seg.shape:
        raise ValueError(f"크기가 다릅니다: 사진 {img.shape[:2]} · 머리 {hair.shape} · 얼굴 {face_seg.shape}")
    if face_seg.mean() < MIN_FACE:
        raise NoFace(f"사진에서 얼굴을 찾지 못했습니다 (사진의 {face_seg.mean():.2%})")
    face = main_component(face_seg)
    box, keep = seg_face_box(face)
    hole = I.style_hole(hair, keep, box, zones())   # (틀 ∪ 머리 15px) − (keep을 4px 줄인 곳 중 머리 아닌 곳)
    return I.style_input(img, hole), hole            # 회색 128 (inputs.FILL)
