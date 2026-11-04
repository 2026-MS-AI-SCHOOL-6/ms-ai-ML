"""ms-ai-ML 추론 서버 스텁: 받은 사진 가운데에 "ML passed" 도장을 찍어서 돌려준다."""

import io
import os
from typing import Annotated

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

# 내 PC에서는 local.env, 서버에서는 CI가 만든 .env 를 읽는다 (지금은 필요한 값 없음)
load_dotenv("local.env" if os.path.exists("local.env") else ".env")

# 이 형식으로 들어온 사진은 같은 형식으로, 나머지는 PNG로 돌려준다
KEEP_FORMATS = {"JPEG", "PNG", "WEBP"}

STAMP_TEXT = "ML passed"
STAMP_RED = (230, 30, 30)
WHITE = (255, 255, 255)
# 글자 크기 100일 때의 문구 폭. 사진 크기에 맞춰 글자 크기를 정할 때 쓴다 (Pillow 기본 글꼴이라 글꼴 파일 불필요)
TEXT_WIDTH_AT_100 = ImageFont.load_default(size=100).getlength(STAMP_TEXT)

app = FastAPI(
    title="ms-ai-ML 추론 서버 (스텁)",
    version="0.1.0",
    description='받은 사진 가운데에 "ML passed" 도장을 찍어서 돌려준다. 나중에 실제 모델로 교체한다.',
)


@app.get("/health")
def health():
    return {"status": "ok"}


def stamp(img: Image.Image) -> None:
    """사진 가운데에 빨간 원형 도장을 찍고, 그 안에 STAMP_TEXT 를 흰 글자로 쓴다."""
    w, h = img.size
    r = max(20, min(w, h) // 5)
    cx, cy = w // 2, h // 2
    draw = ImageDraw.Draw(img)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=STAMP_RED, outline=WHITE, width=max(2, r // 12))
    # 문구 폭이 도장 지름의 80%가 되도록 글자 크기를 정한다
    font = ImageFont.load_default(size=max(6, int(100 * 1.6 * r / TEXT_WIDTH_AT_100)))
    draw.text((cx, cy), STAMP_TEXT, fill=WHITE, font=font, anchor="mm")


@app.post(
    "/v1/infer",
    response_class=Response,
    responses={200: {"content": {"image/*": {}}, "description": '가운데에 "ML passed" 도장이 찍힌 사진'}},
)
def infer(image: Annotated[UploadFile, File(description="사진 파일")]):
    try:
        src = Image.open(image.file)
        fmt = src.format if src.format in KEEP_FORMATS else "PNG"
        # 휴대폰 사진의 회전 정보(EXIF)를 실제 픽셀에 반영한다
        img = ImageOps.exif_transpose(src)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="이미지 파일을 읽을 수 없습니다.")

    img = img.convert("RGB" if fmt == "JPEG" else "RGBA")
    stamp(img)

    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=90)
    return Response(content=buf.getvalue(), media_type=f"image/{fmt.lower()}")
