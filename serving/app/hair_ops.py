"""사진·마스크 처리 (numpy와 Pillow만 쓴다)"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def work_size(width: int, height: int, max_side: int, multiple: int = 16) -> tuple[int, int]:
    """긴 변을 max_side 이하로 줄이고 양 변을 multiple의 배수로 맞춘 작업 크기 (키우지는 않는다)"""
    scale = min(1.0, max_side / max(width, height))
    return (max(multiple, int(width * scale) // multiple * multiple),
            max(multiple, int(height * scale) // multiple * multiple))


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    """마스크를 정사각형 모양으로 px만큼 넓힌다 (가로·세로로 나눠 최댓값 필터)"""
    if px <= 0:
        return mask.copy()
    k = 2 * px + 1
    m = np.pad(mask, px)
    m = np.lib.stride_tricks.sliding_window_view(m, k, axis=1).max(axis=-1)
    return np.lib.stride_tricks.sliding_window_view(m, k, axis=0).max(axis=-1)


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    """마스크를 px만큼 깎는다. 사진 테두리 밖은 마스크 안으로 본다 (테두리에 닿은 곳은 깎이지 않음)"""
    return mask.copy() if px <= 0 else ~dilate(~mask, px)


def soften(mask: np.ndarray, px: float) -> np.ndarray:
    """bool 마스크 → 0~1 가중치. 경계를 px(가우스 반경)만큼 흐린다"""
    alpha = Image.fromarray(mask.astype(np.uint8) * 255)
    if px > 0:
        alpha = alpha.filter(ImageFilter.GaussianBlur(px))
    return np.asarray(alpha, dtype=np.float32) / 255


def blend(original: Image.Image, generated: Image.Image, weight: np.ndarray) -> Image.Image:
    """픽셀마다 weight(0~1)만큼 생성 결과, 나머지는 원본"""
    a = np.asarray(original.convert("RGB"), dtype=np.float32)
    b = np.asarray(generated.convert("RGB"), dtype=np.float32)
    return Image.fromarray(np.uint8(np.clip(np.rint(a + (b - a) * weight[..., None]), 0, 255)))


def scaled_px(px: int, image: Image.Image, base: int = 512) -> int:
    """512 기준 픽셀 값을 사진 크기에 맞춘다"""
    return round(px * max(image.size) / base)


def remove_hair(image: Image.Image, hair: np.ndarray, dilate_px: int, fill: tuple[int, int, int]):
    """머리카락 영역을 넓혀서 fill 색으로 칠한다 → (머리를 지운 사진, 지운 영역)"""
    region = dilate(hair, scaled_px(dilate_px, image))
    arr = np.array(image.convert("RGB"))
    arr[region] = fill
    return Image.fromarray(arr), region


def convex_fill(mask: np.ndarray) -> np.ndarray:
    """마스크를 볼록 껍질로 채운다 (머리·얼굴 사이의 귀, 경계 모델이 놓친 정수리처럼 안쪽으로 파인 곳까지).
    줄마다 맨 왼쪽·오른쪽 점만으로 껍질을 구한다 (안쪽 점은 그 둘 사이에 있어 껍질이 같다)"""
    ys = np.flatnonzero(mask.any(1))
    if ys.size == 0:
        return mask.copy()
    rows = mask[ys]
    left = rows.argmax(1)
    right = mask.shape[1] - 1 - rows[:, ::-1].argmax(1)
    pts = sorted(set(zip(left.tolist(), ys.tolist(), strict=True)) | set(zip(right.tolist(), ys.tolist(), strict=True)))

    def half(points):  # 단조 사슬 (Andrew): 아래·위 껍질을 하나씩
        out = []
        for p in points:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    hull = half(pts) + half(pts[::-1]) if len(pts) > 2 else pts
    if len(hull) < 3:  # 점·선뿐이면 채울 것이 없다
        return mask.copy()
    canvas = Image.new("L", (mask.shape[1], mask.shape[0]), 0)
    ImageDraw.Draw(canvas).polygon(hull, fill=255, outline=255)
    return mask | (np.asarray(canvas) > 0)


def cutout(image: Image.Image, keep: np.ndarray, feather_px: float, fill=(255, 255, 255)) -> Image.Image:
    """keep만 남기고 나머지를 fill 색으로 칠한다 (참고 사진에서 머리·얼굴만 오려낼 때). 경계는 feather_px만큼 흐리게"""
    return blend(Image.new("RGB", image.size, fill), image, soften(keep, feather_px))


def paste_back(original: Image.Image, generated: Image.Image, changed: np.ndarray, feather_px: int) -> Image.Image:
    """바뀐 곳(changed)만 생성 결과를 쓰고 나머지는 원본 픽셀을 쓴다. 경계는 feather_px만큼 흐리게 섞는다"""
    alpha = Image.fromarray(changed.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(feather_px))
    return Image.composite(generated.convert("RGB"), original.convert("RGB"), alpha)


def caption(image: Image.Image, text: str) -> Image.Image:
    """사진 아래에 검은 띠를 깔고 글자를 쓴다 (스텁 결과 표시용)"""
    img = image.convert("RGB").copy()
    w, h = img.size
    bar = max(16, h // 12)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, h - bar, w, h), fill=(0, 0, 0))
    size = bar * 0.45
    length = ImageFont.load_default(size=size).getlength(text)
    if length > w * 0.95:  # 띠 폭을 넘으면 글자를 줄인다
        size = max(6.0, size * w * 0.95 / length)
    draw.text((w // 2, h - bar // 2), text, fill=(255, 255, 255), font=ImageFont.load_default(size=size), anchor="mm")
    return img
