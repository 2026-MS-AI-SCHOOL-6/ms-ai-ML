"""그리기 모델 임시 대체: HairFastGAN (AIRI-Institute, NeurIPS 2024, MIT). LoRA 결과가 나오기 전까지 쓴다.

HairFastGAN은 글자 대신 참고 사진 두 장(모양·색)을 받아 머리를 옮겨 그린다. 그래서 태그를 참고 사진으로 바꾼다.
  모양: HAIRFAST_DIR/refs/shape/ 에서 스타일 id로 찾는다 (<id>__<기장id>__<컬id> → <id>__<기장id> → <id>, webp·png·jpg)
        기본으로 넣는 것은 앱 화면의 마네킹 카드라서, 기장·컬별 사진을 넣기 전에는 기장·컬 태그가 반영되지 않는다
  색:   모양 참고 사진의 머리를 DB hexCode 색으로 다시 칠한 것 (LAB 색 공간에서 밝기 결은 남기고 색만 옮김)
참고 사진 모드 (/v1/reference, run_reference): 태그 대신 손님이 올린 참고 사진 한 장을 모양·색 참고로 같이 쓴다.
  엔진이 SegFormer로 참고 사진의 머리·얼굴·턱 아래만 남기고(머리 위·옆 배경은 흰색) 넘긴다. 얼굴을 남기는 이유: HairFastGAN이
  참고 사진의 얼굴 방향을 손님 얼굴에 맞춰 돌린 뒤, 머리 모양을 얼굴 기준으로 읽는다 (models/Alignment.py)
  컬러를 고르면 색 참고만 참고 사진의 머리를 그 hexCode로 칠한 것으로 바꾼다 (API의 straight면 참고 사진 색 그대로)
염색 모드 (/v1/dye, run_dye): 손님 사진을 모양 참고로, 손님 머리를 hexCode로 칠한 사진을 색 참고로 → 머리 모양은 그대로, 색만
씨앗: 원본은 부를 때마다 씨앗을 3407로 고정한다(utils/seed.py). 처음 요청은 그대로 3407, 재생성은 엔진이 정한 42 + 재시도 횟수.
  무작위가 들어가는 곳은 StyleGAN·SEAN의 잡음뿐이라 씨앗을 바꿔도 머리결 정도만 달라진다 (머리 모양·색은 그대로)
흐름: 얼굴 맞추기(dlib 68점, FFHQ 1024) → HairFastGAN → 원래 자리로 되돌리기 → 원본과 섞기 (HAIRFAST_PASTE)
  face(기본) 생성한 정사각형을 통째로 쓰고, 원본·생성본 모두 얼굴인 곳만 원본 픽셀을 쓴다.
             머리 경계는 SegFormer가 아니라 HairFastGAN이 정하므로 경계를 놓쳐도 머리가 잘리거나 남지 않는다
  hair       SegFormer로 찾은 옛 머리 ∪ 새 머리만 붙인다 (얼굴·배경은 원본. 경계를 놓치면 잘리거나 남는다)
  full       생성한 정사각형 전체 (얼굴도 생성본)
  1024 정사각형을 그대로 돌려주지 않는 이유: 얼굴 기준으로 돌리고 확대한 구도라 FE 결과 화면(전후 비교 슬라이더)과 맞지 않는다
코드·가중치는 tools/setup_hairfast.py가 HAIRFAST_DIR에 받아 CPU·GPU 겸용으로 고쳐 둔다.
"""

import contextlib
import logging
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .hair_ops import blend, dilate, erode, paste_back, scaled_px, soften
from .painter import PaintJob, PaintOutput
from .prompts import Catalog

log = logging.getLogger("ml")

SIZE = 1024                      # HairFastGAN(StyleGAN2 FFHQ)의 크기
DEFAULT_SEED = 3407              # 원본 HairFastGAN의 기본 씨앗 (utils/seed.py의 seed_setter). 처음 요청은 이것 그대로
EXTS = (".webp", ".png", ".jpg", ".jpeg")
CARD_BOX = (0.145, -0.088, 0.71)  # 마네킹 카드에서 머리가 FFHQ 얼굴 크기쯤 되게 자르는 곳 (왼쪽, 위, 한 변, 카드 비율)
PASTES = {                        # 합성 방식 (HAIRFAST_PASTE). 맨 위 설명 참고
    "face": "생성본 + 원본 얼굴",
    "hair": "머리만 붙이기",
    "full": "생성본 그대로",
}


class NoFace(ValueError):
    """사진에서 얼굴을 찾지 못함 (422)"""


class MissingRef(LookupError):
    """참고 사진이 없음 (422)"""


# ---------------------------------------------------------------- 얼굴 맞추기 (FFHQ)

def ffhq_quad(lm: np.ndarray) -> np.ndarray:
    """68점 → FFHQ 자르기 사각형 (왼위·왼아래·오른아래·오른위). NVlabs ffhq-dataset, HairFastGAN과 같은 식"""
    eye_left, eye_right = lm[36:42].mean(0), lm[42:48].mean(0)
    eye_avg, eye_to_eye = (eye_left + eye_right) * 0.5, eye_right - eye_left
    eye_to_mouth = (lm[48] + lm[54]) * 0.5 - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    return np.stack([c - x - y, c - x + y, c + x + y, c + x - y]).astype(np.float64)


def _padding(quad: np.ndarray, w: int, h: int) -> tuple[list[int] | None, float]:
    """warp_quad가 사진 밖을 채울 폭 (왼·위·오른·아래, 채우지 않으면 None)과 사각형 한 변. FFHQ와 같은 규칙:
    사각형이 사진 밖으로 나가면 네 변 모두 한 변의 30% 이상 채운다"""
    qsize = float(np.hypot(*(quad[3] - quad[0])))
    border = max(round(qsize * 0.1), 3)
    lo, hi = np.floor(quad.min(0)).astype(int), np.ceil(quad.max(0)).astype(int)
    pad = [max(-lo[0] + border, 0), max(-lo[1] + border, 0), max(hi[0] - w + border, 0), max(hi[1] - h + border, 0)]
    if max(pad) <= border - 4:
        return None, qsize
    return [max(int(p), round(qsize * 0.3)) for p in pad], qsize


def _pad_mask(pad: list[int], w: int, h: int) -> np.ndarray:
    """채운 사진(h+위+아래, w+왼+오른)에서 바깥 끝 1 → 원래 사진 테두리 0 → 사진 안쪽은 음수 (FFHQ)"""
    hh, ww = h + pad[1] + pad[3], w + pad[0] + pad[2]
    yy, xx = np.ogrid[:hh, :ww]
    return np.maximum(1.0 - np.minimum(xx / pad[0], (ww - 1 - xx) / pad[2]),
                      1.0 - np.minimum(yy / pad[1], (hh - 1 - yy) / pad[3])).astype(np.float32)


def warp_quad(img: Image.Image, quad: np.ndarray, size: int = SIZE) -> Image.Image:
    """사각형을 size×size로 펴서 자른다. 사진 밖은 FFHQ처럼 반사로 채우고 흐린다 (검은 테두리가 생기지 않게)"""
    import cv2

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    pad, qsize = _padding(quad, w, h)
    if pad is not None:
        arr = np.pad(arr, ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), "reflect")
        mask = _pad_mask(pad, w, h)[..., None]
        blur = cv2.GaussianBlur(arr, (0, 0), qsize * 0.02)
        arr += (blur - arr) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
        arr += (np.median(arr, axis=(0, 1)) - arr) * np.clip(mask, 0.0, 1.0)
        quad = quad + [pad[0], pad[1]]
    src = Image.fromarray(np.uint8(np.clip(np.rint(arr), 0, 255)))
    return src.transform((size, size), Image.QUAD, (quad + 0.5).flatten().tolist(), Image.BICUBIC)


def edge_trust(quad: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """warp_quad가 원래 사진을 흐리지 않고 넣은 정도 (사진 크기, 0~1). 사진 밖을 채울 때는 테두리 안쪽(한 변의 10%)까지
    흐리게 섞으므로, 그 근처의 생성본은 뿌옇거나 바깥 거울상이 번져 있다 (증명사진에서 어깨가 깎인 것처럼 보임)"""
    w, h = size
    pad, _ = _padding(quad, w, h)
    if pad is None:
        return np.ones((h, w), np.float32)
    mask = _pad_mask(pad, w, h)[pad[1]:pad[1] + h, pad[0]:pad[0] + w]
    return 1.0 - np.clip(mask * 3.0 + 1.0, 0.0, 1.0)


def unwarp(result: Image.Image, quad: np.ndarray, out_size: tuple[int, int]) -> tuple[Image.Image, np.ndarray]:
    """warp_quad의 반대: 1024 결과를 원래 사진 자리로 되돌린다 → (사진, 덮인 곳 bool)"""
    import cv2

    n = result.size[0]
    du, dv = (quad[3] - quad[0]) / n, (quad[1] - quad[0]) / n   # 결과 1픽셀 이동 → 원래 사진에서의 이동
    m = np.array([[du[0], dv[0], quad[0][0] + 0.5 * (du[0] + dv[0])],
                  [du[1], dv[1], quad[0][1] + 0.5 * (du[1] + dv[1])]], dtype=np.float64)
    back = cv2.warpAffine(np.asarray(result.convert("RGB")), m, out_size, flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.ones((n, n), np.float32), m, out_size, flags=cv2.INTER_LINEAR) > 0.99
    return Image.fromarray(back), valid


class FaceAligner:
    def __init__(self, predictor_path: Path):
        import dlib

        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(predictor_path))

    def landmarks(self, img: Image.Image) -> np.ndarray | None:
        arr = np.asarray(img.convert("RGB"))
        dets = self.detector(arr, 1)
        if not dets:
            return None
        d = max(dets, key=lambda r: r.width() * r.height())  # 여럿이면 가장 큰 얼굴
        return np.array([[p.x, p.y] for p in self.predictor(arr, d).parts()], dtype=np.float64)

    def align(self, img: Image.Image) -> tuple[Image.Image, np.ndarray]:
        lm = self.landmarks(img)
        if lm is None:
            raise NoFace("사진에서 얼굴을 찾지 못했습니다. 얼굴이 잘 보이는 정면 사진을 올려 주세요.")
        quad = ffhq_quad(lm)
        return warp_quad(img, quad), quad


# ---------------------------------------------------------------- 참고 사진

def card_crop(img: Image.Image) -> Image.Image:
    """마네킹 카드: 머리가 FFHQ 얼굴 크기쯤 되게 확대한다 (위쪽 빈 곳은 흰색)"""
    w, h = img.size
    left, top, side = CARD_BOX
    box = (round(left * w), round(top * h), round((left + side) * w), round((top + side) * h))
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255))
    canvas.paste(img.convert("RGB"), (-box[0], -box[1]))
    return canvas.resize((SIZE, SIZE), Image.LANCZOS)


def card_hair(img: Image.Image) -> np.ndarray:
    """카드의 가발: 흰 배경·흰 마네킹이 아닌 곳 (어둡거나 색이 있는 픽셀)"""
    import cv2

    lab = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[..., 0] * 100 / 255
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    mask = ((light < 72) | (chroma > 14)).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)


def recolor(img: Image.Image, hexcode: str, hair: np.ndarray) -> Image.Image:
    """머리(hair)만 hexcode 색으로. LAB에서 평균을 목표 색으로 옮기고 결(평균과의 차이)은 줄여서 남긴다"""
    import cv2

    if not hair.any():
        return img.copy()
    rgb = [int(hexcode.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    target = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    lab = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    for c, keep in ((0, 0.6), (1, 0.5), (2, 0.5)):
        ch = lab[..., c]
        ch[hair] = np.clip(target[c] + (ch[hair] - ch[hair].mean()) * keep, 0, 255)
    return Image.fromarray(cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB))


def erase(img: Image.Image, hole: np.ndarray, source: np.ndarray | None = None) -> Image.Image:
    """hole을 둘레 색으로 메운다: 피라미드 push-pull (반씩 줄여 가며 아는 픽셀의 평균을 구하고, 키우면서 구멍만 채움).
    줄일 때 넷 중 하나라도 아는 칸이면 그 단계에서는 다 아는 칸으로 친다(무게 4배, 최대 1). 그래서 가까운 둘레 색이
    먼저 채워지고, 먼 곳(얼굴·옷)의 평균은 둘레에 아는 픽셀이 없을 때만 섞인다.
    source: 메울 때 참고할 픽셀 (기본: 구멍 밖 전부). 정사각형 밖에 남는 옛 머리를 지울 때 쓴다.
    큰 구멍도 줄무늬 없이 흐린 배경처럼 채운다 (OpenCV Telea는 큰 구멍에 줄무늬·다각형 얼룩이 생김)"""
    import cv2

    known = ~hole if source is None else source & ~hole
    if not hole.any() or not known.any():
        return img
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    value, weight = arr, known.astype(np.float32)
    levels = [(value, weight)]  # (아는 픽셀의 평균 색, 무게 0~1). 가장 촘촘한 단계부터
    while min(weight.shape) > 2:
        size = (max(1, weight.shape[1] // 2), max(1, weight.shape[0] // 2))
        total = cv2.resize(value * weight[..., None], size, interpolation=cv2.INTER_AREA)
        share = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
        value = total / np.maximum(share, 1e-6)[..., None]
        weight = np.minimum(share * 4.0, 1.0)
        levels.append((value, weight))
    mean = arr[known].mean(0)  # 가장 거친 단계에서도 모르는 칸은 아는 픽셀 전체의 평균
    fill = value * weight[..., None] + mean * (1 - weight[..., None])
    for value, weight in reversed(levels[:-1]):
        up = cv2.resize(fill, (weight.shape[1], weight.shape[0]), interpolation=cv2.INTER_LINEAR)
        fill = value * weight[..., None] + up * (1 - weight[..., None])  # 아는 만큼 이 단계 색, 나머지는 한 단계 거친 값
    out = arr.copy()
    out[hole] = fill[hole]
    return Image.fromarray(np.uint8(np.clip(np.rint(out), 0, 255)))


def compose(job: PaintJob, back: Image.Image, valid: np.ndarray, segmenter,
            quad: np.ndarray | None = None) -> dict[str, Image.Image]:
    """원래 자리로 되돌린 생성본(back)을 원본(job.work)과 섞는다 → {합성 방식: 사진}. 경계 모델이 없으면 full만.
    quad는 얼굴 맞추기 사각형(사진 가장자리를 흐리게 채웠는지 보려고 쓴다). 픽셀 값은 512 기준이고 사진 크기에 맞춰 늘린다."""
    work = job.work
    # 정사각형 테두리: 안쪽 12px부터 테두리까지 서서히 원본으로 (밖은 생성본이 없어서 원본).
    # 생성본의 맨 바깥 몇 줄이 스타일에 따라 회색으로 나와서, 8px이면 옅은 선이 남는다
    edge = scaled_px(12, work)
    inside = soften(erode(valid, edge), edge / 2)
    if segmenter is None or getattr(segmenter, "name", "none") == "none":
        return {"full": blend(work, back, inside)}
    # 바탕: 옛 머리(14px 넓힘, 얼굴 제외)를 둘레 색으로 메운 원본. HairFastGAN은 FFHQ 정사각형 안만 그려서
    # 정수리·긴 머리가 정사각형 밖으로 나가면 그 부분의 옛 머리가 그대로 남는다 (떠 있는 머리 띠).
    # 넓히는 것은 경계 모델이 머리 가장자리의 가는 띠를 놓치는 경우까지 덮으려는 것.
    # 메울 때 얼굴은 참고하지 않는다 (피부색이 섞이면 정수리 위에 누런 회색 띠가 남는다)
    old_zone = dilate(job.hair, scaled_px(14, work)) & ~job.face
    base = erase(work, old_zone, source=~dilate(job.face, scaled_px(2, work)))
    new = segmenter.predict(back)
    # 사진 가장자리(턱 아래): 정사각형이 사진 밖으로 나가면 얼굴 맞추기가 바깥을 거울상으로 채우고 테두리 안쪽까지 흐리게
    # 섞어서, 그 근처 생성본이 뿌옇게 번진다 (증명사진에서 어깨가 깎인 것처럼 보임). 그래서 턱 아래의 배경·옷은
    # 가장자리로 갈수록 원본을 쓴다. 머리·얼굴 자리는 그대로 생성본 (새 머리가 끊기지 않게, 옛 머리는 메운 것이라).
    # 턱 위에는 하지 않는다: 위쪽 끝은 머리가 닿는 곳이고, 경계 모델이 거기 닿은 머리를 자주 놓쳐서
    # 배경으로 잘못 보고 원본 머리를 되살린다 (FE 자르기 창의 처음 위치 그대로 자른 사진에서 확인)
    rows = np.where(job.face.any(1))[0]
    if quad is not None and rows.size:
        below = np.zeros(valid.shape, bool)
        below[rows.max() + scaled_px(8, work):] = True
        trust = 1.0 - (1.0 - edge_trust(quad, work.size)) * soften(below, scaled_px(8, work))
        protect = soften(dilate(new.hair, scaled_px(4, work)) | old_zone | job.face, scaled_px(3, work))
        inside = inside * np.maximum(trust, protect)
    out = {}
    # face: 원본과 생성본 모두 얼굴인 곳만 원본. 3px 깎아서 얼굴 안쪽(두 사진이 거의 같은 곳)에서 섞이게 한다.
    #       새 앞머리가 이마를 덮으면 생성본 쪽이 얼굴이 아니라서 앞머리가 그대로 나온다
    keep = erode(job.face & new.face, scaled_px(3, work))
    out["face"] = blend(base, back, inside * (1 - soften(keep, scaled_px(2, work))))
    # hair: 새 머리(6px 넓힘) ∪ 옛 머리 자리만 생성본. 나머지(얼굴·배경)는 원본
    changed = (dilate(new.hair, scaled_px(6, work)) | old_zone) & valid
    out["hair"] = paste_back(base, back, changed, feather_px=scaled_px(4, work))
    out["full"] = blend(base, back, inside)
    return out


def strip(images: list[tuple[Image.Image, str]], size: int = 256) -> Image.Image:
    """그림 확인용: 사진들을 가로로 잇고 위에 이름을 쓴다"""
    out = Image.new("RGB", (size * len(images), size), "white")
    draw = ImageDraw.Draw(out)
    for i, (im, label) in enumerate(images):
        out.paste(im.convert("RGB").resize((size, size)), (i * size, 0))
        draw.rectangle((i * size, 0, i * size + size, 18), fill=(0, 0, 0))
        draw.text((i * size + 4, 3), label, fill=(255, 255, 255))
    return out


# ---------------------------------------------------------------- 모델

@contextlib.contextmanager
def _checkpoints_on(device: str):
    """원본 체크포인트는 CUDA에서 저장됐다 → 지금 장치로 읽는다. torch 2.6+의 weights_only 기본값(True)도 원본처럼 끈다
    (AIRI 공식 체크포인트라 신뢰). 모델을 만드는 동안만 바꾸고 되돌린다."""
    import torch

    original = torch.load

    def load(f, *args, **kwargs):
        if not args and "map_location" not in kwargs:
            kwargs["map_location"] = device
        kwargs.setdefault("weights_only", False)
        return original(f, *args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


class HairFastPainter:
    name = "hairfast"
    default_seed = DEFAULT_SEED

    def __init__(self, root: Path, catalog: Catalog, paste: str = "face"):
        import torch

        if not (root / "hair_swap.py").exists():
            raise FileNotFoundError(f"HAIRFAST_DIR에 HairFastGAN 코드가 없습니다: {root} (tools/setup_hairfast.py로 준비)")
        if not catalog.styles or not catalog.colors:
            raise ValueError("data/prompts.json에 styles·colors 목록이 없습니다 (참고 사진·색을 찾을 수 없음)")
        if paste not in PASTES:
            raise ValueError(f"HAIRFAST_PASTE는 {' | '.join(PASTES)} 중 하나여야 합니다 (지금 값: {paste})")
        self.torch, self.root, self.catalog, self.paste = torch, root, catalog, paste
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.refs = root / "refs" / "shape"
        self.cache: dict = {}
        self._aligned: tuple | None = None  # (사진 키, 맞춘 얼굴, 사각형): 같은 사진이 다시 오면 다시 쓴다
        self._ref_aligned: tuple | None = None  # (참고 사진 키, 맞춘 참고 사진, 사각형): 같은 참고 사진이면 다시 쓴다
        # 원본 코드는 'pretrained_models/...' 상대 경로와 저장소 맨 위 패키지(models·utils)를 쓴다.
        # 서버의 다른 경로는 모두 절대 경로라서, 작업 폴더를 이 폴더로 옮겨도 된다.
        os.environ["TORCH_HOME"] = str(root / "pretrained_models" / "torch")  # BiSeNet이 받는 ResNet-18 (미리 받아 둠)
        os.chdir(root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        with _checkpoints_on(self.device):
            from hair_swap import HairFast, get_parser

            self.model = HairFast(get_parser().parse_args(["--device", self.device]))
        self.aligner = FaceAligner(root / "pretrained_models" / "ShapeAdaptor" / "shape_predictor_68_face_landmarks.dat")
        log.info("HairFastGAN 준비: %s, 모양 참고 사진 %d장, 합성 %s", self.device,
                 len(list(self.refs.glob("*"))) if self.refs.exists() else 0, self.paste)

    def describe(self) -> dict:
        refs = sorted(p.stem for p in self.refs.glob("*") if p.suffix.lower() in EXTS) if self.refs.exists() else []
        styles = [s["id"] for s in self.catalog.styles]
        return {"model": self.name, "device": self.device, "paste": self.paste, "shape_refs": len(refs),
                "styles_without_ref": [s for s in styles if not any(r.split("__")[0] == s for r in refs)]}

    def shape_path(self, style_id: str, length_id: str = "", curl_id: str = "") -> Path | None:
        """이 조합에 쓸 모양 참고 사진 파일 (<id>__<기장>__<컬> → <id>__<기장> → <id>). 없으면 None"""
        for stem in (f"{style_id}__{length_id}__{curl_id}", f"{style_id}__{length_id}", style_id):
            for ext in EXTS:
                path = self.refs / f"{stem}{ext}"
                if path.exists():
                    return path
        return None

    def shape_key(self, style_id: str, length_id: str, curl_id: str) -> str | None:
        """같은 결과가 나오는 조합을 묶는 열쇠 = 쓰는 모양 참고 사진 파일 (컬러는 따로)"""
        path = self.shape_path(style_id, length_id, curl_id)
        return str(path) if path else None

    # -------------------------------------------------- 참고 사진

    def _prepare(self, img: Image.Image) -> tuple[Image.Image, str]:
        """얼굴이 있는 사진은 FFHQ로 맞추고, 얼굴이 없으면(마네킹 카드) 머리 크기만 맞춘다"""
        lm = self.aligner.landmarks(img)
        if lm is not None:
            return warp_quad(img, ffhq_quad(lm)), "photo"
        return card_crop(img), "card"

    def _shape(self, style_id: str, length_id: str, curl_id: str) -> tuple[Image.Image, str, Path]:
        path = self.shape_path(style_id, length_id, curl_id)
        if path is None:
            raise MissingRef(f"모양 참고 사진이 없습니다: {self.refs / style_id}.webp "
                             "(tools/setup_hairfast.py --cards 로 넣거나 refs/shape/에 사진을 넣어 주세요)")
        if path not in self.cache:
            self.cache[path] = self._prepare(Image.open(path))
        img, kind = self.cache[path]
        return img, kind, path

    def _hair(self, img: Image.Image, kind: str, segmenter) -> np.ndarray:
        if kind == "card":
            return card_hair(img)
        return segmenter.predict(img).hair if segmenter is not None else np.zeros(img.size[::-1], bool)

    def _reference(self, job: PaintJob) -> tuple[Image.Image, np.ndarray]:
        """참고 사진 모드: 올린 참고 사진을 FFHQ 1024로 맞춘다 → (맞춘 참고 사진, 참고 사진의 사각형). 얼굴 점은 오려내기 전
        사진에서 찾고, 같은 사각형으로 오려낸 사진(머리·얼굴만)을 편다. 같은 참고 사진이 다시 오면 맞춘 것을 다시 쓴다"""
        key = job.reference_key
        if key is not None and self._ref_aligned is not None and self._ref_aligned[0] == key:
            return self._ref_aligned[1], self._ref_aligned[2]
        lm = self.aligner.landmarks(job.reference)
        if lm is None:
            raise NoFace("참고 사진에서 얼굴을 찾지 못했습니다. 얼굴과 머리 모양이 함께 보이는 정면 사진을 올려 주세요.")
        quad = ffhq_quad(lm)
        aligned = warp_quad(self._ref_source(job), quad)
        self._ref_aligned = (key, aligned, quad) if key is not None else None
        return aligned, quad

    @staticmethod
    def _ref_source(job: PaintJob) -> Image.Image:
        """모델에 넘길 참고 사진 (작업 크기): 오려냈으면 오려낸 것, 아니면 참고 사진 그대로"""
        return job.reference_cut if job.reference_cut is not None else job.reference

    def _color(self, job: PaintJob) -> dict:
        color = self.catalog.find("color", job.tags.get("color", ""))
        if color is None:
            raise MissingRef(f"카탈로그에 없는 컬러입니다: {job.tags.get('color')}")
        return color

    # -------------------------------------------------- 그리기

    def _face(self, job: PaintJob) -> tuple[Image.Image, np.ndarray]:
        """손님 얼굴을 FFHQ 1024로 맞춘다 → (맞춘 얼굴, 원래 사진의 사각형). 같은 사진이면 다시 쓴다"""
        if job.work_key is not None and self._aligned is not None and self._aligned[0] == job.work_key:
            return self._aligned[1], self._aligned[2]
        face, quad = self.aligner.align(job.work)
        self._aligned = (job.work_key, face, quad) if job.work_key is not None else None
        return face, quad

    def _draw(self, job: PaintJob, face: Image.Image, quad: np.ndarray, shape: Image.Image, colored: Image.Image,
              notes: list[str], segmenter) -> PaintOutput:
        """HairFastGAN(얼굴, 모양 참고, 색 참고) → 원래 자리로 되돌려 원본과 섞는다.
        같은 그림은 같은 텐서로 넘긴다 (HairFastGAN이 그 그림의 계산을 한 번만 한다. 염색 모드는 얼굴 = 모양 참고).
        씨앗은 엔진이 정한 값 (처음 요청은 원본 기본값 3407 그대로, 재생성은 42 + 재시도 횟수)"""
        import torchvision.transforms.functional as TF

        face_t = TF.to_tensor(face)
        shape_t = face_t if shape is face else TF.to_tensor(shape)
        color_t = shape_t if colored is shape else TF.to_tensor(colored)
        with self.torch.inference_mode():
            out = self.model(face_t, shape_t, color_t, seed=job.seed)
        raw = TF.to_pil_image(out.detach().float().clamp(0, 1).cpu())

        back, valid = unwarp(raw, quad, job.work.size)
        variants = compose(job, back, valid, segmenter, quad)
        paste = self.paste if self.paste in variants else "full"
        if paste != self.paste:
            notes.append(f"경계 모델이 없어 '{PASTES['full']}'로 합성 (설정: {PASTES[self.paste]})")
        model_input = strip([(face, "aligned face"), (shape, "shape ref"), (colored, "color ref"), (raw, "HairFastGAN out")])
        return PaintOutput(variants[paste], model_input=model_input, raw=raw, notes=notes, pasted=True,
                           variants=variants, paste=paste, inputs={"face": face, "shape": shape})

    def run(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """태그 모드 (/v1/transform): 태그 → 스타일 카드(모양)·hexCode로 칠한 카드(색)"""
        cat = self.catalog
        style, length, curl, color = (cat.find(t, job.tags[t]) for t in ("style", "length", "curl", "color"))
        if style is None or color is None:
            raise MissingRef(f"카탈로그에 없는 태그입니다: style={job.tags['style']}, color={job.tags['color']}")
        face, quad = self._face(job)

        notes = []
        shape, shape_kind, path = self._shape(style["id"], length["id"] if length else "", curl["id"] if curl else "")
        notes.append(f"모양 참고: {path.name}")
        if path.stem == style["id"]:
            notes.append("기장·컬은 참고 사진대로 그려짐 (기장·컬별 참고 사진을 넣기 전까지 태그 미반영)")
        key = ("color", path, color["hexCode"])
        colored = self.cache.get(key)
        if colored is None:
            colored = self.cache[key] = recolor(shape, color["hexCode"], self._hair(shape, shape_kind, segmenter))
        notes.append(f"색 참고: 모양 참고 사진을 {color['hexCode']}({color.get('name', '')})로 칠함")
        return self._draw(job, face, quad, shape, colored, notes, segmenter)

    def run_dye(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """염색 모드 (/v1/dye): 손님 사진을 모양 참고로, 손님 머리(엔진이 SegFormer로 찾은 곳)를 hexCode로 칠한
        사진을 색 참고로 넘긴다 → 머리 모양은 그대로 두고 색만 바꾼다"""
        color = self._color(job)
        face, quad = self._face(job)
        colored = warp_quad(recolor(job.work, color["hexCode"], job.hair), quad)  # 얼굴 맞추기와 같은 사각형
        notes = ["모양 참고: 손님 사진 그대로 (머리 모양 유지)",
                 f"색 참고: 손님 머리를 {color['hexCode']}({color.get('name', '')})로 칠함"]
        return self._draw(job, face, quad, face, colored, notes, segmenter)

    def run_reference(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """참고 사진 모드 (/v1/reference): 올린 참고 사진 한 장을 모양·색 참고로 같이 쓴다.
        컬러를 고르면 색 참고만 참고 사진의 머리(엔진이 SegFormer로 찾은 곳)를 그 hexCode로 칠한 것으로 바꾼다"""
        if job.reference is None:
            raise MissingRef("참고 사진이 없습니다")
        face, quad = self._face(job)
        ref, ref_quad = self._reference(job)
        how = "SegFormer로 머리·얼굴·턱 아래만 남김" if job.reference_cut is not None else "오려내지 않음"
        if not job.tags.get("color"):
            return self._draw(job, face, quad, ref, ref, [f"모양·색 참고: 올린 참고 사진 ({how})"], segmenter)
        color = self._color(job)
        hair = job.reference_hair if job.reference_hair is not None else np.zeros(job.reference.size[::-1], bool)
        colored = warp_quad(recolor(self._ref_source(job), color["hexCode"], hair), ref_quad)
        notes = [f"모양 참고: 올린 참고 사진 ({how})",
                 f"색 참고: 참고 사진의 머리를 {color['hexCode']}({color.get('name', '')})로 칠함"]
        return self._draw(job, face, quad, ref, colored, notes, segmenter)
