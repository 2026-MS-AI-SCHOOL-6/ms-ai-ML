"""ms-ai-ML 추론 서버.

  GET  /health          헬스체크. 서버가 떠 있으면 200, 모델 준비 상태는 본문의 state·ready로 본다
  POST /v1/infer        연결 테스트 (기존 그대로): 받은 사진 가운데에 "ML passed" 도장을 찍어 돌려준다
  POST /v1/transform    추론 (BE가 부름): 사진 + 태그(style·length·curl·color) → 새 머리를 그린 사진.
                        받은 태그 네 개를 응답 헤더 X-Style·X-Length·X-Curl·X-Color로 그대로 돌려준다 (로그용)
  POST /v1/test/styles  시험: 사진 한 장 → 모든 스타일 · 기장 · 컬 (컬러 하나)   (app/batch.py)
  POST /v1/test/colors  시험: 사진 한 장 → 모든 스타일 · 기장 × 컬러 (기본 컬)  (app/batch.py)

/v1/transform 은 /v1/infer 와 같은 구조다 (multipart의 image 파일 → 사진). 태그 네 개만 더 받는다.
/v1/transform 과 시험 묶음은 사진을 FE가 보내는 모양(정사각형 512×512 JPEG)으로 맞춘 뒤 처리한다 (read_photo, app/mock.py).
BE를 거친 요청은 FE가 이미 그 모양으로 보내서 그대로고, Swagger에 올린 사진만 바뀐다 → Swagger 시험이 FE → BE → ML과 같은 조건.
Swagger(/docs)에서는 태그 칸이 DB modelTag 드롭다운이고, 고른 스타일에 있는 기장만·고른 스타일·기장에 있는 컬만 보인다
(app/static/docs/combos.js). 서버는 글자로 받아 조합 JSON에서 찾는다
(BE가 보낸 값의 대소문자·띄어쓰기는 무시, 없는 조합은 422와 함께 고를 수 있는 기장·컬을 알려 준다).
"""

import io
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from . import batch, mock
from .config import load_settings
from .engine import Engine, NotReady, UnknownCombo
from .hairfast import MissingRef, NoFace
from .prompts import KINDS, TAGS, Catalog, load_catalog

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ml")

# 이 형식으로 들어온 사진은 같은 형식으로, 나머지는 PNG로 돌려준다 (/v1/infer)
KEEP_FORMATS = {"JPEG", "PNG", "WEBP"}

STAMP_TEXT = "ML passed"
STAMP_RED = (230, 30, 30)
WHITE = (255, 255, 255)
# 글자 크기 100일 때의 문구 폭. 사진 크기에 맞춰 글자 크기를 정할 때 쓴다 (Pillow 기본 글꼴이라 글꼴 파일 불필요)
TEXT_WIDTH_AT_100 = ImageFont.load_default(size=100).getlength(STAMP_TEXT)

engine = Engine(load_settings())


def _read_catalog() -> Catalog | None:
    """Swagger 목록용 카탈로그 (서버를 띄울 때 한 번 읽는다. 모델 적재와 상관없이 바로 보인다)"""
    path = engine.s.prompts_file
    try:
        return load_catalog(path) if path and path.exists() else None
    except Exception as e:  # 목록이 깨져도 서버는 뜨게 한다 (적재 단계에서 다시 오류를 알린다)
        log.warning("카탈로그를 읽지 못했습니다: %s", e)
        return None


CATALOG = _read_catalog()

# Swagger에서 처음 보이는 값: 조합 JSON의 첫 조합 (드롭다운 첫 값끼리는 없는 조합일 수 있어서)
FIRST = dict(zip(("style", "length", "curl"), CATALOG.shapes[0], strict=True)) if CATALOG and CATALOG.shapes else {}
if CATALOG and CATALOG.colors:
    FIRST["color"] = CATALOG.colors[0]["modelTag"]


def _tag_form(tag: str, what: str):
    """Swagger에는 DB modelTag 드롭다운으로 보이고, 값 검사는 서버가 한다 (FastAPI가 막지 않게 글자로 받음)"""
    rows = getattr(CATALOG, KINDS[tag]) if CATALOG else []
    extra = {"enum": [r["modelTag"] for r in rows], "default": FIRST.get(tag)} if rows else None
    names = ", ".join(f"{r['modelTag']}={r['name']}" for r in rows)
    return Form(description=f"{what} modelTag (BE가 DB에서 찾아 보내는 값). {names}".strip(), json_schema_extra=extra)


# 받은 태그를 응답 헤더로 그대로 돌려줄 때 헤더에 못 쓰는 글자(한글·줄바꿈 등)는 %XX로 바꾼다. modelTag는 영어라 그대로
HEADER_SAFE = "".join(chr(c) for c in range(0x20, 0x7F) if chr(c) != "%")
ECHO_DOC = {f"X-{t.capitalize()}": {"description": f"받은 {t} 값 그대로 (로그용)", "schema": {"type": "string"}}
            for t in TAGS}


def tag_headers(tags: dict) -> dict:
    return {f"X-{t.capitalize()}": quote(str(tags.get(t, "")), safe=HEADER_SAFE) for t in TAGS}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()  # 모델은 백그라운드에서 올린다. 그동안에도 /health 와 /v1/infer 는 동작한다
    yield


app = FastAPI(
    title="ms-ai-ML 추론 서버",
    version="0.5.0",
    description=(
        "머리카락 오려내기(SegFormer-B5) → 태그대로 새 머리 그리기 (FLUX.2 klein 9B, LoRA가 나오기 전까지는 HairFastGAN). "
        "모델 준비 상태는 /health 의 state로 본다.\n\n"
        "- **/v1/transform**: BE가 부르는 경로. Swagger에서는 태그 네 개를 드롭다운에서 골라 바로 시험한다 "
        "(고를 수 없는 조합이면 422와 함께 고를 수 있는 기장·컬을 알려 준다). "
        "받은 태그는 응답 헤더 X-Style·X-Length·X-Curl·X-Color로 그대로 돌아온다.\n"
        "- **사진**: FE처럼 정사각형 512×512 JPEG로 맞춘 뒤 처리한다 (자르지 않고 짧은 쪽을 가장자리 픽셀로 채워 정사각형으로). "
        "FE → BE로 온 사진은 이미 그 모양이라 그대로다.\n"
        "- **시험 묶음**: 사진 한 장으로 여러 조합을 한 번에 그려 한 장으로 본다. "
        "/v1/test/styles (모든 스타일·기장·컬, 컬러 하나), /v1/test/colors (모든 스타일·기장 × 컬러, 컬은 기본 컬)."
    ),
    lifespan=lifespan,
    docs_url=None,  # /docs는 아래에서 조합표 보조 스크립트를 넣어 직접 준다
)

DOCS_STATIC = Path(__file__).resolve().parent / "static" / "docs"


@app.get("/docs", include_in_schema=False)
def docs() -> HTMLResponse:
    """FastAPI 기본 Swagger UI + 조합표(data/prompts.json의 shapes)와 보조 스크립트(app/static/docs/combos.js).
    /v1/transform에서 고른 스타일에 있는 기장만, 고른 스타일·기장에 있는 컬만 드롭다운에 보인다."""
    page = get_swagger_ui_html(openapi_url=app.openapi_url, title=f"{app.title} - Swagger UI")
    shapes = json.dumps([list(s) for s in (CATALOG.shapes if CATALOG else [])], ensure_ascii=False).replace("</", "<\\/")
    extra = f'<script>window.VI_SHAPES = {shapes};</script>\n<script src="/docs/static/combos.js"></script>\n'
    return HTMLResponse(page.body.decode("utf-8").replace("</body>", extra + "</body>"))


app.mount("/docs/static", StaticFiles(directory=DOCS_STATIC), name="docs-static")


@app.get("/health")
async def health():
    return engine.health()


def read_image(upload: UploadFile) -> tuple[Image.Image, str]:
    """업로드한 사진 → (회전 정보를 반영한 사진, 돌려줄 형식)"""
    try:
        src = Image.open(upload.file)
        fmt = src.format if src.format in KEEP_FORMATS else "PNG"
        # 휴대폰 사진의 회전 정보(EXIF)를 실제 픽셀에 반영한다
        img = ImageOps.exif_transpose(src)
        img.load()  # 잘린 파일은 여기서 걸러 400으로 돌려준다
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(status_code=400, detail="이미지 파일을 읽을 수 없습니다.") from e
    return img, fmt


def read_photo(upload: UploadFile) -> tuple[Image.Image, str]:
    """합성·시험 경로의 사진 읽기 → (사진, "JPEG"). FE → BE로 온 모양(512×512 JPEG)이 아니면
    FE가 하는 처리를 흉내 내서 그 모양으로 바꾼다 (app/mock.py)"""
    img, fmt = read_image(upload)
    if mock.is_fe_photo(img, fmt):
        return img, fmt
    log.info("사진을 FE가 보내는 모양으로 바꿈: %dx%d %s → %dx%d JPEG", *img.size, fmt, mock.SIZE, mock.SIZE)
    return mock.fe_photo(img), "JPEG"


def image_response(img: Image.Image, fmt: str, headers: dict | None = None) -> Response:
    img = img.convert("RGB" if fmt == "JPEG" else "RGBA")
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=90)
    return Response(content=buf.getvalue(), media_type=f"image/{fmt.lower()}", headers=headers)


# ---------------------------------------------------------------- 1. 연결 테스트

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
    summary="연결 테스트: 도장 찍기",
    responses={200: {"content": {"image/*": {}}, "description": '가운데에 "ML passed" 도장이 찍힌 사진'}},
)
def infer(image: Annotated[UploadFile, File(description="사진 파일")]):
    img, fmt = read_image(image)
    img = img.convert("RGB" if fmt == "JPEG" else "RGBA")
    stamp(img)
    return image_response(img, fmt)


# ---------------------------------------------------------------- 2. 추론 (BE)

@app.post(
    "/v1/transform",
    response_class=Response,
    summary="추론: 머리카락 오려내기 → 태그대로 새 머리 그리기 (받은 태그는 응답 헤더로 그대로)",
    responses={
        200: {"content": {"image/jpeg": {}}, "description": "새 머리를 그린 사진 (512×512 JPEG, FE가 보내는 모양과 같음)",
              "headers": {**ECHO_DOC,
                          "X-Elapsed-Ms": {"description": "처리 시간", "schema": {"type": "string"}},
                          "X-Models": {"description": "쓴 모델", "schema": {"type": "string"}}}},
        400: {"description": "이미지 파일을 읽을 수 없음"},
        422: {"description": "태그가 비었거나, 서버 조합 JSON에 없는 조합, 얼굴을 찾지 못함 (이때도 X-Style 등 헤더가 붙는다)"},
        500: {"description": "합성 중 오류 (VRAM 부족, 숫자 넘침 등)"},
        503: {"description": "모델을 불러오는 중이거나 불러오지 못함 (/health 의 state 참고)"},
    },
)
def transform(
    image: Annotated[UploadFile, File(description="사진 파일. FE처럼 정사각형 512×512 JPEG로 맞춘 뒤 처리한다 "
                                                  "(자르지 않고 짧은 쪽을 가장자리 픽셀로 채워 정사각형으로. 이미 512×512 JPEG면 그대로)")],
    style: Annotated[str, _tag_form("style", "스타일")],
    length: Annotated[str, _tag_form("length", "기장")],
    curl: Annotated[str, _tag_form("curl", "컬")],
    color: Annotated[str, _tag_form("color", "컬러")],
):
    tags = {"style": style, "length": length, "curl": curl, "color": color}
    echo = tag_headers(tags)
    log.info("합성 요청: style=%r length=%r curl=%r color=%r", style, length, curl, color)
    empty = [name for name, value in tags.items() if not value.strip()]
    if empty:
        raise HTTPException(status_code=422, detail=f"태그 값이 비어 있습니다: {', '.join(empty)}", headers=echo)
    try:
        img, fmt = read_photo(image)
    except HTTPException as e:
        e.headers = {**(e.headers or {}), **echo}
        raise

    started = time.perf_counter()
    out, info = _call(engine.transform, img, tags, headers=echo)
    elapsed = round((time.perf_counter() - started) * 1000)
    log.info("합성 끝 %dms (오려내기 %dms, 그리기 %dms): style=%r length=%r curl=%r color=%r",
             elapsed, info["seg_ms"], info["paint_ms"], style, length, curl, color)
    return image_response(out, fmt, headers={**echo, "X-Elapsed-Ms": str(elapsed), "X-Models": engine.models_header()})


def _call(fn, *args, headers: dict | None = None):
    """엔진 오류 → HTTP 상태: 준비 중 503, 조합·얼굴·참고 사진 문제 422, 그 밖 500 (headers는 응답에 함께 붙인다)"""
    extra = headers or {}
    try:
        return fn(*args)
    except NotReady as e:
        raise HTTPException(status_code=503, detail=str(e), headers={**extra, "Retry-After": "30"}) from e
    except (UnknownCombo, NoFace, MissingRef) as e:
        raise HTTPException(status_code=422, detail=str(e), headers=extra or None) from e
    except Exception as e:
        log.exception("합성 실패: %s", args[1] if len(args) > 1 else "")
        raise HTTPException(status_code=500, detail=f"합성 중 오류가 발생했습니다: {e}", headers=extra or None) from e


# ---------------------------------------------------------------- 3. 시험

# 사진 한 장 → 여러 조합 (Swagger '시험' 묶음, app/batch.py). 사진은 /v1/transform과 같이 FE 모양으로 맞춘다
app.include_router(batch.make_router(engine, CATALOG, read_photo))
