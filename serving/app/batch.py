"""시험 전용: 사진 한 장 → 여러 조합을 한 번에 (Swagger '시험' 묶음, 반복 시험용)

  POST /v1/test/styles  모든 스타일 · 기장 · 컬 (컬러는 하나 고름)     → BE DB 조합(shapes) 88개
  POST /v1/test/colors  모든 스타일 · 기장 × 컬러 (컬은 기본 컬 하나)  → 스타일·기장 49쌍 × 컬러 19개 = 931개
  컬러까지 모두 곱하면 1,672개라 둘로 나눴다. 기본 컬: 스트레이트, 없으면 C컬 → S컬 → J컬 (DEFAULT_CURLS)

태그 칸은 BE가 /v1/transform에 보내는 값과 같은 modelTag만 받는다 (Swagger 드롭다운도 그 목록).
결과가 같은 조합은 한 번만 그린다. HairFastGAN은 기장·컬별 참고 사진이 없으면 스타일 카드 하나를 쓰므로
같은 스타일이면 기장·컬이 달라도 결과가 같다 (Engine.shape_key). klein·스텁은 조합마다 그린다.
응답은 한 장(JPEG: 맨 위에 보낸 사진·경계 추출, 아래에 결과 표) 또는 ZIP(그 한 장 + 결과 원본 + manifest.csv).
한 조합씩 GPU를 잡았다 놓아서 그 사이에 BE 요청이 끼어들 수 있다. 요청을 끊으면(브라우저 닫기) 다음 조합에서 멈춘다.
진행 상황은 /health의 batch와 서버 로그에 나온다. 한 번에 하나만 돈다 (409).
"""

import csv
import io
import logging
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image

from .engine import NotReady
from .hairfast import NoFace
from .prompts import Catalog
from .sheet import make_grid, overlay, tile_size

log = logging.getLogger("ml")

DEFAULT_CURLS = ("STRAIGHT", "C_CURL", "S_CURL", "J_CURL")  # /v1/test/colors의 컬: 앞에서부터 그 스타일·기장에 있는 것
OUTPUTS = ("jpeg", "zip")  # 결과 표 한 장 | ZIP(한 장 + 결과 원본 + manifest.csv)

# 표에 쓰는 기장·컬 이름: FE src/data/hairCategoryAssets.js와 같다 (FE는 기장·컬을 DB 이름 대신 이 이름으로 보여 준다)
LENGTH_NAMES = {"VERY_SHORT": "베리숏", "SHORT": "숏", "CHIN_LENGTH": "턱선 길이", "SHOULDER_LENGTH": "어깨 길이", "LONG": "롱"}
CURL_NAMES = {"STRAIGHT": "스트레이트", "J_CURL": "J컬", "C_CURL": "C컬", "S_CURL": "S컬"}


def length_label(row: dict) -> str:
    return LENGTH_NAMES.get(row["id"], row["name"])


def curl_label(row: dict) -> str:
    return CURL_NAMES.get(row["id"], row["name"])


def find_tag(cat: Catalog, tag: str, value: str, what: str) -> dict:
    """BE가 보내는 modelTag로 찾는다 (/v1/transform과 같은 규칙: 대소문자·띄어쓰기 무시)"""
    row = cat.find(tag, value)
    if row is None:
        raise HTTPException(status_code=422, detail=f"{what} 목록에 없는 값입니다 (BE가 보내는 modelTag여야 함): {value}")
    return row


@dataclass
class Item:
    """그릴 조합 하나"""

    style: dict
    length: dict
    curl: dict
    color: dict
    caption: str = ""
    key: object = None  # 결과가 같은 조합끼리 같은 값 (같으면 한 번만 그린다)

    @property
    def tags(self) -> dict:  # BE가 보내는 값과 같은 modelTag
        return {"style": self.style["modelTag"], "length": self.length["modelTag"],
                "curl": self.curl["modelTag"], "color": self.color["modelTag"]}

    @property
    def file(self) -> str:
        return "__".join(r["id"] for r in (self.style, self.length, self.curl, self.color)) + ".jpg"

    @property
    def text(self) -> str:
        return f"{self.style['name']} · {length_label(self.length)} · {curl_label(self.curl)} · {self.color['name']}"


@dataclass
class Row:
    """표의 한 줄"""

    label: list[str]
    items: list[Item] = field(default_factory=list)


@dataclass
class Done:
    """한 번 그린 결과"""

    thumb: Image.Image | None = None
    jpeg: bytes | None = None   # ZIP일 때만 (작업 크기 그대로)
    error: str | None = None
    ms: int = 0
    file: str = ""


def _shapes(cat: Catalog, style: dict) -> list[tuple[dict, dict]]:
    """그 스타일의 (기장, 컬). data/prompts.json의 shapes 순서 (기장 → 컬)"""
    out = []
    for s, ln, c in cat.shapes:
        if s == style["modelTag"]:
            length, curl = cat.find("length", ln), cat.find("curl", c)
            if length and curl:
                out.append((length, curl))
    return out


def plan_styles(cat: Catalog, color: dict) -> list[Row]:
    """줄 = 스타일, 칸 = 그 스타일의 기장·컬 (컬러는 하나)"""
    rows = []
    for st in cat.styles:
        shapes = _shapes(cat, st)
        if shapes:
            rows.append(Row([st["name"], st["modelTag"], f"기장·컬 {len(shapes)}개"],
                            [Item(st, ln, cu, color, caption=f"{length_label(ln)} · {curl_label(cu)}") for ln, cu in shapes]))
    return rows


def default_curl(curls: list[dict]) -> dict:
    ids = {c["id"]: c for c in curls}
    return next((ids[i] for i in DEFAULT_CURLS if i in ids), curls[0])


def plan_colors(cat: Catalog, styles: list[dict], colors: list[dict]) -> list[Row]:
    """줄 = 스타일 · 기장 (컬은 기본 컬 하나), 칸 = 컬러"""
    rows = []
    for st in styles:
        by_length: dict[str, tuple[dict, list]] = {}
        for ln, cu in _shapes(cat, st):
            by_length.setdefault(ln["id"], (ln, []))[1].append(cu)
        for ln, curls in by_length.values():
            cu = default_curl(curls)
            label = [f"{st['name']} · {length_label(ln)}", f"{st['modelTag']} · {ln['modelTag']}",
                     f"컬: {curl_label(cu)}" + ("" if len(curls) == 1 else f" (가능: {', '.join(curl_label(c) for c in curls)})")]
            rows.append(Row(label, [Item(st, ln, cu, col) for col in colors]))
    return rows


def _zip(rows: list[Row], done: dict, extra: dict[str, bytes]) -> bytes:
    """한 장·보낸 사진·경계 + 결과 원본(같은 결과는 한 장) + manifest.csv(조합마다 어느 파일인지)"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # JPEG는 이미 압축돼 있다
        for name, data in extra.items():
            z.writestr(name, data)
        table = io.StringIO()
        w = csv.writer(table)
        w.writerow(["style", "style_name", "length", "length_name", "curl", "curl_name", "color", "color_name",
                    "hexCode", "file", "ms", "error"])
        written = set()
        for row in rows:
            for it in row.items:
                d = done.get(it.key)
                if d is None:
                    continue
                if d.jpeg is not None and d.file not in written:
                    z.writestr(f"results/{d.file}", d.jpeg)
                    written.add(d.file)
                w.writerow([it.style["modelTag"], it.style["name"], it.length["modelTag"], length_label(it.length),
                            it.curl["modelTag"], curl_label(it.curl), it.color["modelTag"], it.color["name"],
                            it.color.get("hexCode", ""), f"results/{d.file}" if d.jpeg else "", d.ms, d.error or ""])
        z.writestr("manifest.csv", "\ufeff" + table.getvalue())  # 엑셀이 한글을 읽게 BOM
    return buf.getvalue()


def _jpeg(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


async def run_rows(request: Request, engine, img: Image.Image, rows: list[Row], *, test: str, title: str,
                   filters: str, columns: list, kind: str) -> Response:
    """조합을 차례로 그리고 한 장(또는 ZIP)으로 돌려준다. 같은 key는 한 번만 그린다"""
    for row in rows:
        for it in row.items:
            it.key = (engine.shape_key(it.style, it.length, it.curl), it.color["id"])
    todo, seen = [], set()
    for row in rows:
        for it in row.items:
            if it.key not in seen:
                seen.add(it.key)
                todo.append(it)
    combos = sum(len(r.items) for r in rows)
    tile = tile_size(len(rows))
    engine.batch = {"test": test, "done": 0, "total": len(todo), "combos": combos,
                    "started": datetime.now().isoformat(timespec="seconds"), "now": ""}
    log.info("[%s] 시작: 조합 %d개, 그리는 횟수 %d번", test, combos, len(todo))

    done: dict = {}
    first = None  # 처음 성공한 결과 (보낸 사진·경계 그림에 쓴다)
    started = time.perf_counter()
    for n, it in enumerate(todo, 1):
        if await request.is_disconnected():
            log.warning("[%s] 요청이 끊겨 멈춤 (%d/%d)", test, n - 1, len(todo))
            return Response(status_code=204)
        engine.batch["now"] = it.text
        t0 = time.perf_counter()
        try:
            st = await run_in_threadpool(engine.transform_stages, img, it.tags)
        except (NotReady, NoFace) as e:
            if first is None:  # 사진이나 서버 문제라 나머지도 같다
                raise HTTPException(status_code=503 if isinstance(e, NotReady) else 422, detail=str(e)) from e
            done[it.key] = Done(error=str(e))
        except Exception as e:  # 한 조합이 실패해도 나머지는 계속 (참고 사진 없음, VRAM 부족 등)
            log.warning("[%s] %s 실패: %s", test, it.text, e)
            done[it.key] = Done(error=f"{type(e).__name__}: {e}")
        else:
            first = first or st
            thumb = st.final.convert("RGB").copy()
            thumb.thumbnail((tile, tile), Image.LANCZOS)
            done[it.key] = Done(thumb=thumb, jpeg=_jpeg(st.final) if kind == "zip" else None,
                                ms=round((time.perf_counter() - t0) * 1000), file=it.file)
        engine.batch["done"] = n
        log.info("[%s] %d/%d %s %dms", test, n, len(todo), it.text, round((time.perf_counter() - t0) * 1000))
    elapsed = time.perf_counter() - started

    from .hairfast import PASTES

    paste = getattr(engine.painter, "paste", "")
    failed = sum(1 for d in done.values() if d.error)
    head = [f"{title}: 조합 {combos}개 (그린 것 {len(todo)}번)",
            f"{filters}   ·   {engine.models_header()}" + (f"   ·   합성 {PASTES.get(paste, paste)}" if paste else ""),
            f"걸린 시간 {elapsed:.0f}초 (한 번 평균 {elapsed / max(1, len(todo)):.1f}초)   ·   "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M')}"]
    notes = []
    if len(todo) < combos:
        notes.append("HairFastGAN은 기장·컬별 참고 사진이 없으면 스타일 카드 하나로 그려서, 같은 스타일은 기장·컬이 달라도 "
                     "같은 그림입니다 (한 번만 그림)")
    if failed:
        notes.append(f"실패 {failed}번 (빨간 칸에 이유)")
    top = [("① 보낸 사진", first.work if first else img),
           *([("② 경계 추출 (머리 빨강·얼굴 파랑)", overlay(first.work, first.masks.hair, first.masks.face))] if first else [])]
    def cell(it: Item):
        d = done.get(it.key)
        return None if d is None else (d.thumb if d.thumb is not None else d.error)

    grid_rows = [(row.label, [(cell(it), it.caption) for it in row.items]) for row in rows]
    sheet = await run_in_threadpool(make_grid, head, notes, top, columns, grid_rows, tile)
    sheet_jpeg = await run_in_threadpool(_jpeg, sheet, 88)
    log.info("[%s] 끝: %d번 %.0f초, 실패 %d", test, len(todo), elapsed, failed)

    headers = {"X-Elapsed-Ms": str(round(elapsed * 1000)), "X-Combos": str(combos), "X-Runs": str(len(todo)),
               "X-Models": engine.models_header()}
    if kind != "zip":
        return Response(sheet_jpeg, media_type="image/jpeg", headers=headers)
    extra = {"sheet.jpg": sheet_jpeg, **{f"{name}.jpg": _jpeg(im) for name, im in
                                        (("input", top[0][1]), *((("boundary", top[1][1]),) if len(top) > 1 else ()))}}
    data = await run_in_threadpool(_zip, rows, done, extra)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    headers["Content-Disposition"] = f'attachment; filename="{test.replace("/", "-")}-{stamp}.zip"'
    return Response(data, media_type="application/zip", headers=headers)


def make_router(engine, catalog: Catalog | None, read_photo) -> APIRouter:
    """main.py의 엔진·카탈로그·사진 읽기(read_photo: FE 모양으로 맞춤)를 받아 두 시험 경로를 만든다"""
    router = APIRouter(tags=["시험"])
    styles = catalog.styles if catalog else []
    colors = catalog.colors if catalog else []
    n_shapes = len(catalog.shapes) if catalog else 0
    n_pairs = len({(s, ln) for s, ln, _ in catalog.shapes}) if catalog else 0
    # 드롭다운 값은 BE가 보내는 modelTag 그대로 (이름은 설명에)
    color_tags = [c["modelTag"] for c in colors]
    style_tags = [s["modelTag"] for s in styles]
    color_names = ", ".join(f"{c['modelTag']}={c['name']}" for c in colors)
    style_names = ", ".join(f"{s['modelTag']}={s['name']}" for s in styles)
    first_color = color_tags[0] if color_tags else ""  # 카탈로그 첫 컬러 (black hair)

    def enum(values: list[str]) -> dict | None:
        return {"enum": values} if values else None

    def start(output: str) -> str:
        if not catalog:
            raise HTTPException(status_code=503, detail="data/prompts.json을 읽지 못해 조합 목록이 없습니다")
        if output not in OUTPUTS:
            raise HTTPException(status_code=422, detail=f"output은 {' | '.join(OUTPUTS)} 중 하나입니다: {output}")
        if engine.state != "ready":
            detail = engine.error if engine.state == "error" else f"모델을 불러오는 중입니다 ({engine.stage})"
            raise HTTPException(status_code=503, detail=detail, headers={"Retry-After": "30"})
        if not engine.batch_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail=f"다른 여러 조합 시험이 돌고 있습니다: {engine.batch}")
        return output

    common = {
        "response_class": Response,
        "responses": {
            200: {"content": {"image/jpeg": {}, "application/zip": {}},
                  "description": "결과 표 한 장(JPEG) 또는 ZIP. 헤더 X-Combos(조합 수)·X-Runs(그린 횟수)·X-Elapsed-Ms"},
            409: {"description": "다른 여러 조합 시험이 돌고 있음 (/health의 batch)"},
            422: {"description": "사진에서 얼굴을 찾지 못함, 목록에 없는 값"},
            503: {"description": "모델을 불러오는 중"},
        },
    }
    tail = ("진행 상황은 /health의 batch와 서버 로그(docker logs -f vi-ml)에 나온다. 브라우저를 닫으면 다음 조합에서 멈춘다. "
            "한 조합씩 GPU를 잡았다 놓아서 그 사이에 BE 요청이 끼어든다. 결과는 저장하지 않는다.")

    @router.post(
        "/v1/test/styles",
        summary=f"시험: 사진 한 장 → 모든 스타일 · 기장 · 컬 ({n_shapes}개, 컬러 하나)",
        description=(
            f"BE DB의 스타일·기장·컬 조합 {n_shapes}개를 고른 컬러 하나로 그려 한 장으로 돌려준다. "
            "표의 한 줄이 스타일, 칸이 그 스타일의 기장·컬이다.\n\n"
            f"HairFastGAN은 기장·컬별 참고 사진이 없으면 스타일 카드 하나로 그려서 스타일마다 한 번({len(styles)}번)만 그린다 "
            f"(CPU 약 {len(styles) * 15 // 60}분, T4는 그보다 훨씬 짧음).\n\n{tail}"
        ),
        **common,
    )
    async def test_styles(
        request: Request,
        image: Annotated[UploadFile, File(description="얼굴 사진. /v1/transform과 같이 FE가 보내는 모양(정사각형 512×512 JPEG)으로 맞춘 뒤 그린다")],
        color: Annotated[str, Form(description=f"컬러 modelTag 하나 (BE가 보내는 값). {color_names}",
                                   json_schema_extra=enum(color_tags))] = first_color,
        output: Annotated[str, Form(description="jpeg = 결과 표 한 장, zip = 한 장 + 결과 원본 + manifest.csv",
                                    json_schema_extra=enum(list(OUTPUTS)))] = OUTPUTS[0],
    ):
        if not catalog:
            raise HTTPException(status_code=503, detail="data/prompts.json을 읽지 못해 조합 목록이 없습니다")
        picked = find_tag(catalog, "color", color, "컬러")
        img, _ = read_photo(image)
        kind = start(output)
        try:
            return await run_rows(request, engine, img, plan_styles(catalog, picked), test="test/styles",
                                  title="모든 스타일 · 기장 · 컬", filters=f"컬러 {picked['name']} ({picked['modelTag']})",
                                  columns=[], kind=kind)
        finally:
            engine.batch = None
            engine.batch_lock.release()

    @router.post(
        "/v1/test/colors",
        summary=f"시험: 사진 한 장 → 모든 스타일 · 기장 × 컬러 ({n_pairs}쌍 × {len(colors)}개, 컬은 기본 컬)",
        description=(
            f"스타일·기장 {n_pairs}쌍 × 컬러 {len(colors)}개 = {n_pairs * len(colors)}개를 그려 한 장으로 돌려준다. "
            "컬은 스타일·기장마다 하나: 스트레이트, 없으면 C컬 → S컬 → J컬 순서. "
            "표의 한 줄이 스타일 · 기장(줄 이름에 고른 컬), 칸이 컬러다.\n\n"
            f"HairFastGAN은 스타일 카드 하나로 그려서 스타일 {len(styles)} × 컬러 {len(colors)} = "
            f"{len(styles) * len(colors)}번 그린다. CPU(한 번 약 15초)는 2시간이 넘으니 style로 하나만 고른다.\n\n{tail}"
        ),
        **common,
    )
    async def test_colors(
        request: Request,
        image: Annotated[UploadFile, File(description="얼굴 사진. /v1/transform과 같이 FE가 보내는 모양(정사각형 512×512 JPEG)으로 맞춘 뒤 그린다")],
        style: Annotated[str, Form(description=f"스타일 modelTag 하나 (BE가 보내는 값). 비우면(--) 모든 스타일. {style_names}",
                                   json_schema_extra=enum(style_tags))] = "",
        output: Annotated[str, Form(description="jpeg = 결과 표 한 장, zip = 한 장 + 결과 원본 + manifest.csv",
                                    json_schema_extra=enum(list(OUTPUTS)))] = OUTPUTS[0],
    ):
        if not catalog:
            raise HTTPException(status_code=503, detail="data/prompts.json을 읽지 못해 조합 목록이 없습니다")
        picked = [find_tag(catalog, "style", style, "스타일")] if style.strip() else list(styles)
        img, _ = read_photo(image)
        kind = start(output)
        try:
            scope = "스타일 전부" if len(picked) > 1 else f"스타일 {picked[0]['name']}"
            return await run_rows(request, engine, img, plan_colors(catalog, picked, colors), test="test/colors",
                                  title="모든 스타일 · 기장 × 컬러",
                                  filters=f"{scope} · 컬은 스트레이트 → C → S → J 순서로 있는 것",
                                  columns=[(c["name"], c.get("hexCode", ""), c.get("hexCode", "")) for c in colors],
                                  kind=kind)
        finally:
            engine.batch = None
            engine.batch_lock.release()

    return router
