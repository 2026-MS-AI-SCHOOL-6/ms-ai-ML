"""시험 화면: FE 스튜디오와 같은 순서·모양으로 사진과 태그를 고르고, 이 추론 서버로 바로 보내 결과를 본다.

  GET  /test                 화면 (app/static/test/index.html). Swagger에는 링크가 없고 주소로 바로 연다
  GET  /test/static/...      화면이 쓰는 그림 (기장·컬 그림은 FE public/images/categories를 줄인 것)
  GET  /v1/test/catalog      고를 수 있는 것: 기장·스타일·컬·컬러, 가능한 조합(shapes), 모델 상태
  GET  /v1/test/card/{id}    스타일 카드 = HairFastGAN 모양 참고 사진 (HAIRFAST_DIR/refs/shape/<id>.*)
  POST /v1/test/run          /v1/transform과 같은 추론 → 단계별 사진을 JSON(data URL)으로

위 경로는 화면 전용이라 Swagger에서 숨긴다. Swagger에서는 /v1/transform(드롭다운)과 시험 묶음(app/batch.py)으로 시험한다.
고를 수 있는 값은 data/prompts.json(BE DB 카탈로그)에서 오고, 조합(shapes)에 있는 것만 보여 준다.
"""

import base64
import io
import time
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from .prompts import Catalog

STATIC = Path(__file__).resolve().parent / "static" / "test"
CARD_EXTS = (".webp", ".png", ".jpg", ".jpeg")

# FE src/data/hairCategoryAssets.js 와 같은 이름·그림. FE는 기장·컬을 DB 이름 대신 이 이름으로 보여 준다
LENGTH_UI = {
    "VERY_SHORT": ("베리숏", "very-short"),
    "SHORT": ("숏", "short"),
    "CHIN_LENGTH": ("턱선 길이", "chin-length"),
    "SHOULDER_LENGTH": ("어깨 길이", "shoulder-length"),
    "LONG": ("롱", "long"),
}
CURL_UI = {
    "STRAIGHT": ("스트레이트", "straight"),
    "J_CURL": ("J컬", "j-curl"),
    "C_CURL": ("C컬", "c-curl"),
    "S_CURL": ("S컬", "s-curl"),
}


def length_label(row: dict) -> str:
    return LENGTH_UI.get(row["id"], (row["name"],))[0]


def curl_label(row: dict) -> str:
    return CURL_UI.get(row["id"], (row["name"],))[0]


def data_url(img: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def card_path(hairfast_dir: Path | None, style_id: str) -> Path | None:
    if not hairfast_dir:
        return None
    for ext in CARD_EXTS:
        path = hairfast_dir / "refs" / "shape" / f"{style_id}{ext}"
        if path.exists():
            return path
    return None


def make_router(engine, catalog: Catalog | None, call, read_image) -> APIRouter:
    """main.py의 엔진·카탈로그·오류 변환(_call)·사진 읽기(read_image)를 받아 경로를 만든다"""
    router = APIRouter(include_in_schema=False)

    @router.get("/test")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @router.get("/v1/test/catalog")
    def test_catalog():
        if not catalog:
            raise HTTPException(status_code=503, detail="data/prompts.json을 읽지 못해 고를 목록이 없습니다")
        hf = engine.s.hairfast_dir
        ids = {kind: {r["modelTag"]: r["id"] for r in rows}
               for kind, rows in (("style", catalog.styles), ("length", catalog.lengths), ("curl", catalog.curls))}
        painter = engine.painter.describe()
        from .hairfast import PASTES

        return {
            "lengths": [{"id": r["id"], "name": r["name"], "label": length_label(r), "modelTag": r["modelTag"],
                         "image": f"/test/static/img/length/{LENGTH_UI[r['id']][1]}.webp" if r["id"] in LENGTH_UI else None}
                        for r in catalog.lengths],
            "curls": [{"id": r["id"], "name": r["name"], "label": curl_label(r), "modelTag": r["modelTag"],
                       "image": f"/test/static/img/curl/{CURL_UI[r['id']][1]}.webp" if r["id"] in CURL_UI else None}
                      for r in catalog.curls],
            "styles": [{"id": r["id"], "name": r["name"], "modelTag": r["modelTag"],
                        "card": f"/v1/test/card/{r['id']}" if card_path(hf, r["id"]) else None}
                       for r in catalog.styles],
            "colors": [{"id": r["id"], "name": r["name"], "modelTag": r["modelTag"], "hexCode": r.get("hexCode", "")}
                       for r in catalog.colors],
            "shapes": [{"style": ids["style"][s], "length": ids["length"][ln], "curl": ids["curl"][c]}
                       for s, ln, c in catalog.shapes
                       if s in ids["style"] and ln in ids["length"] and c in ids["curl"]],
            "engine": {"ready": engine.state == "ready", "state": engine.state, "stage": engine.stage,
                       "error": engine.error, "models": engine.models_header(), "painter": painter.get("model"),
                       "paste": painter.get("paste", ""), "pastes": PASTES},
        }

    @router.get("/v1/test/card/{style_id}")
    def test_card(style_id: str):
        # 카탈로그에 있는 id만 받는다 (파일 경로를 바깥에서 고르지 못하게)
        if not catalog or not any(s["id"] == style_id for s in catalog.styles):
            raise HTTPException(status_code=404, detail="없는 스타일입니다")
        path = card_path(engine.s.hairfast_dir, style_id)
        if path is None:
            raise HTTPException(status_code=404, detail="스타일 카드가 없습니다 (HAIRFAST_DIR/refs/shape)")
        return FileResponse(path, headers={"Cache-Control": "max-age=600"})

    @router.post("/v1/test/run")
    def test_run(
        image: Annotated[UploadFile, File()],
        style: Annotated[str, Form()],
        length: Annotated[str, Form()],
        curl: Annotated[str, Form()],
        color: Annotated[str, Form()],
        shape_image: Annotated[UploadFile | None, File()] = None,
        color_image: Annotated[UploadFile | None, File()] = None,
    ):
        tags = {"style": style, "length": length, "curl": curl, "color": color}
        img, _ = read_image(image)
        refs = [read_image(f)[0] if f is not None and f.filename else None for f in (shape_image, color_image)]
        started = time.perf_counter()
        st = call(engine.transform_stages, img, tags, *refs)
        elapsed = round((time.perf_counter() - started) * 1000)

        from .sheet import overlay

        out = st.out
        return {
            "tags": tags,
            "prompt": st.prompt,
            "models": engine.models_header(),
            "notes": out.notes,
            "elapsed_ms": elapsed, "seg_ms": st.seg_ms, "paint_ms": st.paint_ms,
            "paste": out.paste,
            "size": list(st.work.size),
            "images": {
                "input": data_url(st.work),
                "boundary": data_url(overlay(st.work, st.masks.hair, st.masks.face)),
                "result": data_url(st.final),
                "variants": {k: data_url(v) for k, v in out.variants.items()},
                "raw": data_url(out.raw) if out.raw is not None else None,
                "model_input": data_url(out.model_input) if out.model_input is not None else None,
            },
        }

    return router
