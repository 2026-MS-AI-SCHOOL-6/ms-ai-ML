"""ms-ai-ML 추론 서버.

  GET  /health          헬스체크. 서버가 떠 있으면 200, 모델 준비 상태는 본문의 state·ready로 본다
  POST /v1/infer        연결 테스트 (기존 그대로): 받은 사진 가운데에 "ML passed" 도장을 찍어 돌려준다
  합성 연산 3개. 처음 요청은 /v1/{연산}, 재생성은 /v1/{연산}/retry (같은 입력 + 재시도 횟수 retry)
  POST /v1/transform    선택 모드 (BE가 부름): 사진 + 태그(style·length·curl·color) → 새 머리를 그린 사진.
                        받은 태그 네 개를 응답 헤더 X-Style·X-Length·X-Curl·X-Color로 그대로 돌려준다 (로그용)
  POST /v1/dye          염색 모드: 사진 + 컬러 → 머리 모양은 그대로 두고 색만 바꾼 사진
  POST /v1/reference    참고 사진 모드: 원본 사진 + 참고 헤어스타일 사진 + 컬러(straight = 참고 사진 색 그대로) → 참고 사진의 머리를 옮긴 사진
                        (SegFormer로 참고 사진의 머리·얼굴만 오려내고 HairFastGAN으로 옮김)
  POST /v1/transform/retry · /v1/dye/retry · /v1/reference/retry   재생성
  씨앗: 처음 요청은 그리는 모델의 기본 씨앗(HairFastGAN 3407, klein PAINT_SEED 기본 0), 재생성은 42 + retry(없으면 42)라서 둘의 그림이 다르다.
        쓴 씨앗은 응답 헤더 X-Seed
  POST /v1/test/styles  시험: 사진 한 장 → 모든 스타일 · 기장 · 컬 (컬러 하나)   (app/batch.py)
  POST /v1/test/colors  시험: 사진 한 장 → 모든 스타일 · 기장 × 컬러 (기본 컬)  (app/batch.py)

/v1/transform 은 /v1/infer 와 같은 구조다 (multipart의 image 파일 → 사진). 태그 네 개만 더 받는다.
합성 연산·시험 묶음은 사진을 FE가 보내는 모양(정사각형 512×512 JPEG)으로 맞춘 뒤 처리한다 (read_photo, app/mock.py).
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
from .engine import (
    BadPhoto,
    Engine,
    ModeOff,
    NotReady,
    RefStages,
    UnknownCombo,
)
from .hairfast import MissingRef, NoFace
from .prompts import KINDS, TAGS, Catalog, load_catalog
from .sheet import make_grid, overlay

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


NO_COLOR = "straight"  # 참고 사진 모드에서 색을 바꾸지 않을 때 보내는 값 (참고 사진 색 그대로)


def _ref_color_form():
    """참고 사진 모드의 컬러 칸 (꼭 보냄): straight = 색을 바꾸지 않음(참고 사진 색 그대로), 그 밖에는 DB modelTag 컬러.
    Swagger 드롭다운 맨 위에 straight가 미리 골라져 있다 (고르지 않은 '--' 대신 명시적인 값)"""
    rows = CATALOG.colors if CATALOG else []
    names = ", ".join(f"{r['modelTag']}={r['name']}" for r in rows)
    return Form(description=f"컬러. {NO_COLOR} = 색을 바꾸지 않음 (참고 사진 색 그대로), 그 밖에는 컬러 modelTag "
                            f"(BE가 DB에서 찾아 보내는 값). {names}".strip(),
                json_schema_extra={"enum": [NO_COLOR] + [r["modelTag"] for r in rows], "default": NO_COLOR})


def _retry_form():
    """재생성 경로(/v1/{연산}/retry)의 재시도 횟수 칸"""
    return Form(ge=0, description="재시도 횟수 (BE가 센다). 씨앗 = 42 + retry → 응답 헤더 X-Seed. 비우면 0 (씨앗 42)")


SEED_DOC = {"X-Seed": {"description": "이번 결과에 쓴 씨앗. 처음 요청은 그리는 모델의 기본 씨앗(HairFastGAN 3407, klein PAINT_SEED 기본 0), 재생성은 42 + retry. "
                                      "같은 사진·입력·씨앗이면 같은 그림 (klein은 씨앗마다 다른 그림, HairFastGAN은 머리결 정도만 다름)",
                       "schema": {"type": "string"}}}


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
    version="0.6.0",
    description=(
        "머리카락 오려내기(SegFormer-B5) → 새 머리 그리기. v2: 선택·염색은 FLUX.2 klein 4B + 팀 LoRA, 참고 사진은 HairFastGAN. "
        "v1: 세 연산 모두 HairFastGAN. 모델 준비 상태는 /health 의 state로 본다.\n\n"
        "합성 연산은 세 가지이고, 처음 요청은 `/v1/{연산}`, 재생성은 `/v1/{연산}/retry`(같은 입력 + 재시도 횟수 `retry`)로 보낸다.\n\n"
        "- **/v1/transform** (선택 모드): BE가 부르는 경로. Swagger에서는 태그 네 개를 드롭다운에서 골라 바로 시험한다 "
        "(고를 수 없는 조합이면 422와 함께 고를 수 있는 기장·컬을 알려 준다). "
        "받은 태그는 응답 헤더 X-Style·X-Length·X-Curl·X-Color로 그대로 돌아온다.\n"
        "- **/v1/dye** (염색 모드): 사진 + 컬러 → 머리 모양은 그대로 두고 색만 바꾼다.\n"
        "- **/v1/reference** (참고 사진 모드): 원본 사진 + 참고 헤어스타일 사진 (+ 컬러) → "
        "SegFormer로 참고 사진의 머리·얼굴만 오려내고 HairFastGAN이 그 머리를 원본 사진에 옮긴다. "
        "컬러가 straight(기본)면 참고 사진 색 그대로. output=sheet면 단계별 그림 한 장.\n"
        "- **재생성·씨앗**: 처음 요청은 그리는 모델의 기본 씨앗(HairFastGAN 3407, klein PAINT_SEED 기본 0), `/retry`는 42 + retry(BE가 센 횟수, 없으면 42)로 그려서 "
        "처음 요청과 재생성의 그림이 다르다. 쓴 씨앗은 응답 헤더 X-Seed로 돌려준다. 같은 사진·입력·씨앗이면 언제나 같은 그림이다. "
        "klein은 씨앗마다 다른 그림, HairFastGAN은 머리결 정도만 달라진다.\n"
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


# ---------------------------------------------------------------- 2. 합성: 연산 3개 × (처음 요청, 재생성)
#   /v1/transform  선택 모드: 태그대로 새 머리      /v1/dye  염색 모드: 머리 모양은 그대로, 색만
#   /v1/reference  참고 사진 모드 (아래 3장)
#   처음 요청은 /v1/{연산}으로 그리는 모델의 기본 씨앗(HairFastGAN 3407, klein PAINT_SEED 기본 0).
#   재생성은 /v1/{연산}/retry에 재시도 횟수를 더 보내 42 + retry (없으면 42) → 처음 요청과 다른 그림.
#   쓴 씨앗은 응답 헤더 X-Seed. 같은 사진·입력·씨앗이면 언제나 같은 그림이다

PHOTO_DOC = ("사진 파일. FE처럼 정사각형 512×512 JPEG로 맞춘 뒤 처리한다 "
             "(자르지 않고 짧은 쪽을 가장자리 픽셀로 채워 정사각형으로. 이미 512×512 JPEG면 그대로)")
TIME_DOC = {"X-Elapsed-Ms": {"description": "처리 시간", "schema": {"type": "string"}},
            "X-Models": {"description": "쓴 모델", "schema": {"type": "string"}},
            "X-Memory": {"description": "그린 직후 메모리 (MiB): gpu_mb(GPU에 있는 텐서), gpu_peak_mb(이 요청 중 최대), "
                                        "gpu_reserved_mb, gpu_left_mb(그리기 전보다 늘어난 양, 0이어야 함), ram_mb(프로세스 RAM), "
                                        "on_gpu(GPU에 있는 그리기 모델, v2), swap_ms(그리기 모델을 바꿔 올린 시간). "
                                        "반복 요청 검사는 tools/check_memory.py",
                         "schema": {"type": "string"}}}


def memory_header(memory: dict) -> str:
    """X-Memory 값: 'gpu_mb=7812; gpu_peak_mb=10240; ...; swap_ms=0' (CUDA가 없으면 GPU 값은 빠진다)"""
    return "; ".join(f"{k}={v}" for k, v in memory.items())


INPAINT_DOC = {"X-Inpaint": {"description": "klein 인페인트(PAINT_INPAINT=1)로 다시 그린 곳이 사진에서 차지한 비율 (예: 61%). "
                                            "off = 사진 전체를 다시 그림 (PAINT_INPAINT=0, 스텁·HairFastGAN, 염색에서 얼굴을 못 찾음)",
                             "schema": {"type": "string"}}}


def inpaint_header(repaint: float | None) -> str:
    """X-Inpaint 값: 인페인트로 다시 그린 곳의 비율 ('61%') 또는 'off' (사진 전체를 다시 그림)"""
    return "off" if repaint is None else f"{repaint:.0%}"


RETRY_DOC = (
    "처음 요청과 같은 입력에 BE가 센 재시도 횟수(`retry`)를 더 보낸다.\n\n"
    "- 씨앗 = 42 + retry → 응답 헤더 X-Seed. `retry`를 비우면 42.\n"
    "- 처음 요청은 그리는 모델의 기본 씨앗(HairFastGAN 3407, klein PAINT_SEED 기본 0)이라 재생성과 그림이 다르다.\n"
    "- 같은 사진·입력·retry면 언제나 같은 그림이다. klein(v2)은 씨앗마다 다른 그림, HairFastGAN(v1)은 머리결 정도만 달라진다.\n"
    "- 같은 사진이면 머리카락 찾기 결과를 다시 써서 그리기만 다시 한다."
)
TRANSFORM_DOC = {
    200: {"content": {"image/jpeg": {}}, "description": "새 머리를 그린 사진 (512×512 JPEG, FE가 보내는 모양과 같음)",
          "headers": {**ECHO_DOC, **TIME_DOC, **SEED_DOC, **INPAINT_DOC}},
    400: {"description": "이미지 파일을 읽을 수 없음"},
    422: {"description": "태그가 비었거나, 서버 조합 JSON에 없는 조합, 얼굴을 찾지 못함, retry가 0보다 작음(재생성) "
                         "(이때도 X-Style 등 헤더가 붙는다)"},
    500: {"description": "합성 중 오류 (VRAM 부족, 숫자 넘침 등)"},
    503: {"description": "모델을 불러오는 중이거나 불러오지 못함 (/health 의 state 참고)"},
}


def _transform(image: UploadFile, tags: dict, retry: int | None = None) -> Response:
    """선택 모드의 처음 요청(retry=None)·재생성 공통: 태그 확인 → 사진 맞추기 → 그리기 → 헤더(받은 태그, 시간, 모델, 씨앗)"""
    echo = tag_headers(tags)
    log.info("합성 요청 (retry=%s): style=%r length=%r curl=%r color=%r", retry, *tags.values())
    empty = [name for name, value in tags.items() if not value.strip()]
    if empty:
        raise HTTPException(status_code=422, detail=f"태그 값이 비어 있습니다: {', '.join(empty)}", headers=echo)
    try:
        img, fmt = read_photo(image)
    except HTTPException as e:
        e.headers = {**(e.headers or {}), **echo}
        raise

    started = time.perf_counter()
    out, info = _call(engine.transform, img, tags, retry, headers=echo, label=str(tags))
    elapsed = round((time.perf_counter() - started) * 1000)
    memory, inpaint = memory_header(info["memory"]), inpaint_header(info["repaint"])
    log.info("합성 끝 %dms (오려내기 %dms, 옮기기 %dms, 그리기 %dms, 씨앗 %d, 인페인트 %s): style=%r length=%r curl=%r "
             "color=%r | %s", elapsed, info["seg_ms"], info["swap_ms"], info["paint_ms"], info["seed"], inpaint,
             *tags.values(), memory)
    return image_response(out, fmt, headers={**echo, "X-Elapsed-Ms": str(elapsed), "X-Models": engine.models_header(),
                                             "X-Seed": str(info["seed"]), "X-Memory": memory, "X-Inpaint": inpaint})


@app.post(
    "/v1/transform",
    response_class=Response,
    summary="선택 모드: 머리카락 오려내기 → 태그대로 새 머리 그리기 (받은 태그는 응답 헤더로 그대로)",
    description=("BE가 부르는 처음 요청. 씨앗은 그리는 모델의 기본 씨앗: HairFastGAN 3407, klein PAINT_SEED 기본 0 "
                 "(응답 헤더 X-Seed). 재생성은 /v1/transform/retry (씨앗 42 + retry).\n\n"
                 "- v2(klein): 학습과 같은 규칙으로 지운 사진(최장 길이 틀 ∪ 머리 15px − 눈썹~턱 얼굴, 회색 128)에 새 머리를 그리고, "
                 "그린 512×512를 그대로 돌려준다. PAINT_INPAINT=1이면 회색 자리(8px 넓힘)만 다시 그리고 나머지는 원본대로 "
                 "(응답 헤더 X-Inpaint), 0이면 얼굴·옷·배경도 다시 그려짐. 얼굴을 못 찾으면 422.\n"
                 "- v1(HairFastGAN): 스타일 카드를 모양 참고로, hexCode로 칠한 카드를 색 참고로 옮겨 그린다."),
    responses=TRANSFORM_DOC,
)
def transform(
    image: Annotated[UploadFile, File(description=PHOTO_DOC)],
    style: Annotated[str, _tag_form("style", "스타일")],
    length: Annotated[str, _tag_form("length", "기장")],
    curl: Annotated[str, _tag_form("curl", "컬")],
    color: Annotated[str, _tag_form("color", "컬러")],
):
    return _transform(image, {"style": style, "length": length, "curl": curl, "color": color})


@app.post(
    "/v1/transform/retry",
    response_class=Response,
    summary="선택 모드 재생성: /v1/transform과 같은 입력 + 재시도 횟수 → 다른 씨앗으로 다시 그리기",
    description="FE의 '동일 스타일 재생성' 버튼이 부르는 경로. " + RETRY_DOC,
    responses=TRANSFORM_DOC,
)
def transform_retry(
    image: Annotated[UploadFile, File(description=PHOTO_DOC)],
    style: Annotated[str, _tag_form("style", "스타일")],
    length: Annotated[str, _tag_form("length", "기장")],
    curl: Annotated[str, _tag_form("curl", "컬")],
    color: Annotated[str, _tag_form("color", "컬러")],
    retry: Annotated[int, _retry_form()] = 0,
):
    return _transform(image, {"style": style, "length": length, "curl": curl, "color": color}, retry)


DYE_DOC = {
    200: {"content": {"image/jpeg": {}}, "description": "색만 바꾼 사진 (512×512 JPEG)",
          "headers": {"X-Color": {"description": "받은 color 값 그대로 (로그용)", "schema": {"type": "string"}},
                      **TIME_DOC, **SEED_DOC, **INPAINT_DOC}},
    400: {"description": "이미지 파일을 읽을 수 없음"},
    422: {"description": "컬러가 비었거나 목록에 없음, 얼굴·머리카락을 찾지 못함, retry가 0보다 작음(재생성)"},
    500: {"description": "합성 중 오류 (VRAM 부족 등)"},
    503: {"description": "모델을 불러오는 중이거나, 이 서버 설정에 염색 모드가 없음 (HairFastGAN 없음)"},
}


def _dye(image: UploadFile, color: str, retry: int | None = None) -> Response:
    """염색 모드의 처음 요청(retry=None)·재생성 공통"""
    echo = {"X-Color": quote(color, safe=HEADER_SAFE)}
    log.info("염색 요청 (retry=%s): color=%r", retry, color)
    if not color.strip():
        raise HTTPException(status_code=422, detail="컬러 값이 비어 있습니다", headers=echo)
    try:
        img, fmt = read_photo(image)
    except HTTPException as e:
        e.headers = {**(e.headers or {}), **echo}
        raise

    started = time.perf_counter()
    out, info = _call(engine.dye, img, color, retry, headers=echo, label=f"염색 {color}")
    elapsed = round((time.perf_counter() - started) * 1000)
    memory, inpaint = memory_header(info["memory"]), inpaint_header(info["repaint"])
    log.info("염색 끝 %dms (오려내기 %dms, 옮기기 %dms, 그리기 %dms, 씨앗 %d, 인페인트 %s): color=%r | %s",
             elapsed, info["seg_ms"], info["swap_ms"], info["paint_ms"], info["seed"], inpaint, color, memory)
    return image_response(out, fmt, headers={**echo, "X-Elapsed-Ms": str(elapsed), "X-Models": engine.models_header("dye"),
                                             "X-Seed": str(info["seed"]), "X-Memory": memory, "X-Inpaint": inpaint})


@app.post(
    "/v1/dye",
    response_class=Response,
    summary="염색 모드: 머리 모양은 그대로 두고 색만 바꾸기",
    description=(
        "사진과 컬러(DB modelTag)를 받아, 손님의 머리 모양은 그대로 두고 색만 바꾼다. 재생성은 /v1/dye/retry.\n\n"
        "- v1(HairFastGAN): 손님 사진을 모양 참고로, 손님 머리를 그 컬러의 hexCode로 칠한 사진을 색 참고로 넘긴다.\n"
        "- v2(klein): 원본 사진 그대로 + 염색 문장(Change this person's hair color to {색}...)으로 그리고, "
        "그린 512×512를 그대로 돌려준다. PAINT_INPAINT=1이면 선택 모드와 같은 회색 자리만 다시 그린다 "
        "(얼굴을 못 찾으면 거절하지 않고 사진 전체, 응답 헤더 X-Inpaint).\n"
        "- style·length·curl을 같이 보내도 쓰지 않는다. 씨앗은 그리는 모델의 기본값 (HairFastGAN 3407, klein 0, 응답 헤더 X-Seed)."
    ),
    responses=DYE_DOC,
)
def dye_mode(
    image: Annotated[UploadFile, File(description=PHOTO_DOC)],
    color: Annotated[str, _tag_form("color", "컬러")],
):
    return _dye(image, color)


@app.post(
    "/v1/dye/retry",
    response_class=Response,
    summary="염색 모드 재생성: /v1/dye와 같은 입력 + 재시도 횟수",
    description=RETRY_DOC,
    responses=DYE_DOC,
)
def dye_retry(
    image: Annotated[UploadFile, File(description=PHOTO_DOC)],
    color: Annotated[str, _tag_form("color", "컬러")],
    retry: Annotated[int, _retry_form()] = 0,
):
    return _dye(image, color, retry)


def _call(fn, *args, headers: dict | None = None, label: str = ""):
    """엔진 오류 → HTTP 상태: 준비 중·모드 없음 503, 조합·컬러·얼굴·머리카락 문제 422, 그 밖 500 (headers는 응답에 함께 붙인다)"""
    extra = headers or {}
    try:
        return fn(*args)
    except NotReady as e:
        raise HTTPException(status_code=503, detail=str(e), headers={**extra, "Retry-After": "30"}) from e
    except ModeOff as e:  # 설정 문제라 기다려도 안 바뀐다 (Retry-After 없음)
        raise HTTPException(status_code=503, detail=str(e), headers=extra or None) from e
    except (UnknownCombo, NoFace, MissingRef, BadPhoto) as e:
        raise HTTPException(status_code=422, detail=str(e), headers=extra or None) from e
    except Exception as e:
        log.exception("합성 실패: %s", label)
        raise HTTPException(status_code=500, detail=f"합성 중 오류가 발생했습니다: {e}", headers=extra or None) from e


# ---------------------------------------------------------------- 3. 참고 사진 모드

REF_OUTPUTS = ("jpeg", "sheet")  # 결과 사진(BE가 받을 것과 같음) | 단계별 그림 한 장(시험용)
REF_DOC = {
    200: {"content": {"image/jpeg": {}}, "description": "참고 사진의 머리를 옮긴 사진 (512×512 JPEG) 또는 단계별 그림 한 장",
          "headers": {**TIME_DOC, **SEED_DOC,
                      "X-Cutout": {"description": "참고 사진을 실제로 오려냈는지: yes | no (cutout=false, 얼굴 경계를 못 찾음, 경계 모델 없음)",
                                   "schema": {"type": "string"}}}},
    400: {"description": "사진 파일을 읽을 수 없음"},
    422: {"description": "원본·참고 사진에서 얼굴을 찾지 못함, 참고 사진에서 머리카락을 찾지 못함, 컬러가 없거나 비었음(straight를 보낼 것), 목록에 없는 컬러, "
                         "output 값이 틀림, retry가 0보다 작음(재생성)"},
    500: {"description": "합성 중 오류 (VRAM 부족 등)"},
    503: {"description": "모델을 불러오는 중이거나, 이 서버 설정에 참고 사진 모드가 없음 (HAIRFAST_DIR 없음), "
                         "또는 참고 사진 모델만 불러오지 못함 (/health의 reference_error)"},
}
REF_IMAGE_DOC = "원본 사진: 손님 얼굴 (머리를 받을 사람). FE처럼 정사각형 512×512 JPEG로 맞춘 뒤 처리한다"
REF_PHOTO_DOC = "참고 사진: 머리를 가져올 사람. 얼굴과 머리가 함께 보이는 사진 (같은 방식으로 512×512 JPEG로 맞춘다)"
OUTPUT_DOC = "jpeg = 결과 사진 (BE가 받을 것과 같음), sheet = 단계별 그림 한 장 (시험용)"
CUTOUT_DOC = ("true = SegFormer로 참고 사진의 머리·얼굴만 남겨 넘김 (기본), "
              "false = 참고 사진을 그대로 넘김 (오려내기의 효과를 비교하는 시험용)")


def reference_sheet(st: RefStages, elapsed_ms: int) -> Image.Image:
    """참고 사진 모드 단계별 한 장: 위에 보낸 사진들·참고 사진 경계·모델에 넘긴 참고 사진, 아래에 HairFastGAN 입출력과 결과"""
    head = ["참고 사진 모드 (SegFormer로 오려내기 → HairFastGAN)",
            (f"{engine.models_header('reference')}   ·   {elapsed_ms / 1000:.1f}초 "
             f"(경계 {st.seg_ms}ms, 그리기 {st.paint_ms}ms)   ·   컬러 {st.color or NO_COLOR + ' (참고 사진 색 그대로)'}"
             f"   ·   씨앗 {st.seed}"
             "   ·   경계 그림: 머리 빨강, 얼굴 파랑")]
    top = [("얼굴 사진", st.work), ("참고 사진", st.reference),
           ("참고 사진 경계", overlay(st.reference, st.ref_masks.hair, st.ref_masks.face)),
           ("모델에 넘긴 참고 사진", st.reference_cut)]
    out = st.out
    cells = [(im, cap) for cap, im in (("얼굴 맞춤 1024", out.inputs.get("face")), ("참고 맞춤 1024", out.inputs.get("shape")),
                                       ("HairFastGAN 출력", out.raw), ("최종 (원래 자리로)", st.final)) if im is not None]
    return make_grid(head, st.notes + out.notes, top, [], [(["모델 입력 · 출력"], cells)], tile=220)


def _reference(image: UploadFile, reference: UploadFile, color: str, output: str, cutout: bool,
               retry: int | None = None) -> Response:
    """참고 사진 모드의 처음 요청(retry=None)·재생성 공통. color가 straight면 색을 바꾸지 않는다 (엔진에는 빈 값)"""
    if output not in REF_OUTPUTS:
        raise HTTPException(status_code=422, detail=f"output은 {' | '.join(REF_OUTPUTS)} 중 하나여야 합니다 (지금 값: {output})")
    if not color.strip():
        raise HTTPException(status_code=422, detail=f"컬러 값이 비어 있습니다. 색을 바꾸지 않으려면 {NO_COLOR}를 보내 주세요")
    # 다른 태그처럼 대소문자·띄어쓰기는 무시한다 (Catalog.find와 같은 규칙)
    paint_color = "" if " ".join(color.split()).casefold() == NO_COLOR else color
    img, fmt = read_photo(image)
    try:
        ref, _ = read_photo(reference)
    except HTTPException as e:
        raise HTTPException(status_code=e.status_code, detail="참고 사진 파일을 읽을 수 없습니다.") from e

    log.info("참고 사진 합성 요청 (color=%r, retry=%s, output=%s, cutout=%s)", color, retry, output, cutout)
    started = time.perf_counter()
    if output == "sheet":
        st = _call(engine.reference_stages, img, ref, paint_color, cutout, retry, label="참고 사진 모드")
        info = {**engine.stage_info(st), "cutout": st.cut_applied}
    else:
        out, info = _call(engine.reference, img, ref, paint_color, cutout, retry, label="참고 사진 모드")
    elapsed = round((time.perf_counter() - started) * 1000)
    memory = memory_header(info["memory"])
    log.info("참고 사진 합성 끝 %dms (경계 %dms, 옮기기 %dms, 그리기 %dms, 오려냄 %s, 씨앗 %d) | %s",
             elapsed, info["seg_ms"], info["swap_ms"], info["paint_ms"], info["cutout"], info["seed"], memory)
    headers = {"X-Elapsed-Ms": str(elapsed), "X-Models": engine.models_header("reference"),
               "X-Cutout": "yes" if info["cutout"] else "no", "X-Seed": str(info["seed"]), "X-Memory": memory}
    if output == "sheet":
        return image_response(reference_sheet(st, elapsed), "JPEG", headers)
    return image_response(out, fmt, headers)


@app.post(
    "/v1/reference",
    response_class=Response,
    summary="참고 사진 모드: 참고 헤어스타일 사진의 머리를 원본 사진에 옮겨 그리기 (SegFormer + HairFastGAN)",
    description=(
        "원본 사진(`image`, 손님 얼굴 = 머리를 받을 사람)과 참고 사진(`reference`, 머리를 가져올 사람)을 받는다. "
        "참고 사진에서 SegFormer로 머리·얼굴·턱 아래만 남기고 (머리 위·옆 배경은 흰색) HairFastGAN이 그 머리 모양·색을 "
        "원본 사진에 옮긴다. 결과의 얼굴은 원본 픽셀을 쓴다. 재생성은 /v1/reference/retry.\n\n"
        "- `color`가 `straight`(기본)면 참고 사진 색 그대로. 컬러(DB modelTag)를 고르면 머리 모양은 참고 사진대로 두고 "
        "색만 그 컬러로 바꾼다 (참고 사진의 머리를 hexCode로 칠해 색 참고로 넘김).\n"
        "- 씨앗은 HairFastGAN 기본값 3407 (응답 헤더 X-Seed).\n"
        "- 두 사진 모두 /v1/transform처럼 FE 모양(512×512 JPEG)으로 맞춘 뒤 처리한다.\n"
        "- 참고 사진에도 얼굴이 보여야 한다. HairFastGAN이 참고 사진의 얼굴 방향을 손님 얼굴에 맞춰 돌린 뒤 "
        "머리 모양을 얼굴 기준으로 읽기 때문이다.\n"
        "- `output=sheet`면 오려낸 참고 사진과 HairFastGAN 입출력을 한 장으로 돌려준다 (시험용).\n"
        "- `cutout=false`면 오려내지 않고 참고 사진을 그대로 넘긴다 (오려내기의 효과를 비교하는 시험용). "
        "SegFormer가 흰머리·회색 머리를 놓치면 오려낼 때 그 머리도 지워진다.\n"
        "- v1·v2 모두 HairFastGAN으로 그린다."
    ),
    responses=REF_DOC,
)
def reference_mode(
    image: Annotated[UploadFile, File(description=REF_IMAGE_DOC)],
    reference: Annotated[UploadFile, File(description=REF_PHOTO_DOC)],
    color: Annotated[str, _ref_color_form()],
    output: Annotated[str, Form(description=OUTPUT_DOC, json_schema_extra={"enum": list(REF_OUTPUTS)})] = REF_OUTPUTS[0],
    cutout: Annotated[bool, Form(description=CUTOUT_DOC)] = True,
):
    return _reference(image, reference, color, output, cutout)


@app.post(
    "/v1/reference/retry",
    response_class=Response,
    summary="참고 사진 모드 재생성: /v1/reference와 같은 입력 + 재시도 횟수",
    description=RETRY_DOC,
    responses=REF_DOC,
)
def reference_retry(
    image: Annotated[UploadFile, File(description=REF_IMAGE_DOC)],
    reference: Annotated[UploadFile, File(description=REF_PHOTO_DOC)],
    color: Annotated[str, _ref_color_form()],
    retry: Annotated[int, _retry_form()] = 0,
    output: Annotated[str, Form(description=OUTPUT_DOC, json_schema_extra={"enum": list(REF_OUTPUTS)})] = REF_OUTPUTS[0],
    cutout: Annotated[bool, Form(description=CUTOUT_DOC)] = True,
):
    return _reference(image, reference, color, output, cutout, retry)


# ---------------------------------------------------------------- 4. 시험

# 사진 한 장 → 여러 조합 (Swagger '시험' 묶음, app/batch.py). 사진은 /v1/transform과 같이 FE 모양으로 맞춘다
app.include_router(batch.make_router(engine, CATALOG, read_photo))
