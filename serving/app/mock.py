"""FE 흉내: FE가 사진을 BE로 보내기 전에 하는 처리를 ML에서 따라 한다.
Swagger·curl로 올린 사진을 FE → BE로 오는 사진과 같은 모양(512×512 JPEG)으로 바꿔서, Swagger 시험이 실제 흐름과 같은 조건이 되게 한다.

FE(JS) 코드를 같이 쓸 수 없어서 옮겨 적은 사본이다. FE가 바뀌면 같이 고친다.
  FE src/components/PhotoCropModal.jsx  자르기 창: 정사각형만 고른다 (처음 상자는 가운데 80%, 사용자가 옮긴다)
  FE src/utils/cropImage.js             cropImage: 고른 정사각형 → JPEG 0.92
                                        resizeImage: 512×512로 줄여 → JPEG 0.92 (AI 시작 때, src/services/transformAPI.js)
BE는 받은 파일을 그대로 ML에 넘긴다 (BE src/services/imageService.js). 그래서 이미 FE 모양인 사진은 바꾸지 않는다.

다른 점 하나: FE에서는 사용자가 정사각형으로 자르지만, 시험 사진은 자르지 않는다 (잘라 보니 어깨·정수리가 잘려 나왔다).
짧은 쪽을 가장자리 픽셀로 늘려 채워 정사각형으로 만든다. 그냥 512×512로 늘리면 세로 사진의 얼굴이 옆으로 넓어진다
(413×531 증명사진이면 29%).
"""

import io

import numpy as np
from PIL import Image

SIZE = 512     # resizeImage(blob, 512)
QUALITY = 92   # canvas.toBlob(..., "image/jpeg", 0.92)


def is_fe_photo(img: Image.Image, fmt: str) -> bool:
    """FE → BE로 온 사진 모양인지 (512×512 JPEG)"""
    return img.size == (SIZE, SIZE) and fmt == "JPEG"


def _jpeg(img: Image.Image) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=QUALITY)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def pad_square(a: np.ndarray) -> np.ndarray:
    """짧은 쪽을 가장자리 색으로 채워 정사각형으로 (세로 사진은 양옆, 가로 사진은 위아래).
    줄마다 바깥 몇 줄의 중앙값 색을 늘린다: 맨 가장자리 한 줄만 늘리면 스크린샷·스캔 사진의 테두리 선이 띠로 번진다"""
    h, w = a.shape[:2]
    if h == w:
        return a
    if h < w:  # 가로 사진: 돌려서 세로 사진처럼 채우고 되돌린다
        return pad_square(a.transpose(1, 0, 2)).transpose(1, 0, 2)
    k = max(1, min(6, w // 20))
    left = (h - w) // 2
    side_l = np.median(a[:, :k], axis=1).astype(a.dtype)[:, None, :]
    side_r = np.median(a[:, -k:], axis=1).astype(a.dtype)[:, None, :]
    return np.concatenate([np.repeat(side_l, left, axis=1), a, np.repeat(side_r, h - w - left, axis=1)], axis=1)


def fe_photo(img: Image.Image) -> Image.Image:
    """FE가 보내는 모양으로: 정사각형으로 만들어 JPEG로 저장(cropImage) → 512×512로 줄여 다시 JPEG로 저장(resizeImage).
    정사각형은 자르지 않고 짧은 쪽을 가장자리 색으로 채워 만든다 (pad_square)"""
    square = pad_square(np.asarray(img.convert("RGB")))
    return _jpeg(_jpeg(Image.fromarray(square)).resize((SIZE, SIZE), Image.LANCZOS))
