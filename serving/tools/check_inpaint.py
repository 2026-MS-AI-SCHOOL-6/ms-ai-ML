"""인페인트 확인 (PAINT_INPAINT=1, A100 인계 v4 HANDOVER_ml_server_inpaint.md 6절). 두 가지 모드가 있다.

기준 그림 모드 (--ref): 기준 그림 8명 × 요청 9개를 서버에 보내
  1. A100 기준 그림(지금 방식 current · 제안 방식 proposed)과 한 장에 나란히 놓는다 (눈으로: 머리 모양 · 색 · 얼굴 톤)
  2. 잠긴 곳(mask_repaint.png 밖, 얼굴 포함)의 색 차 ΔE76 평균이 3 미만인지 본다 (키트 locked_dE와 같은 식.
     A100 제안 방식 0.73~2.16, 지금 방식 2.28~9.94)
  3. 요청당 시간(X-Elapsed-Ms)과 VRAM(X-Memory: 요청 중 최대 할당 gpu_peak_mb, 예약 gpu_reserved_mb)을 모은다.
     A100의 10.75GiB는 예약 기준(peak reserved)이라 gpu_reserved_mb와 견준다

  내 PC (T4는 SSH 터널 localhost:8000):
    .venv\\Scripts\\python tools\\check_inpaint.py --server http://localhost:8000 ^
        --ref D:\\projects\\MS\\VI\\A100\\export_ml_v4\\reference_v1-10k --out D:\\projects\\MS\\VI\\A100\\check_inpaint_t4

  모두 처음 요청(씨앗 0)이다. 사진은 input.png(FE 모양 512)를 보내고 서버가 FE처럼 JPEG로 맞춘다. T4와 A100은 fp16 계산
  순서가 달라 화소까지 같지는 않다. 기준 지시문(requests.json)이 서버 지시문 틀로 만든 글과 다르면 같은 요청이 아니라서
  보내지 않고 멈춘다. 서버가 다시 그린 비율(X-Inpaint)과 A100 마스크 비율도 나란히 적는다 (2%p 넘게 다르면 알림).
  실패(요청 오류, 씨앗이 0이 아님, X-Inpaint가 off, 잠긴 곳 ΔE 3 이상)가 있으면 종료 코드 1.
  인계 6-1(마스크를 전부 켜면 예전 방식과 같은 그림)은 API로 잴 수 없어서 이 도구에 없다 (README 3-7).

예시 사진 모드 (--photos): 기준 그림이 없는 사진에 사진마다 다른 요청을 2~10개씩 보내고 눈으로 판정한다
  - 요청은 카탈로그(data/prompts.json)에서 고른다. 같은 조합은 한 번만 쓰고, 사진마다 개수 · 선택 모드와 염색의 비율 ·
    기장을 다르게 한다. 일부는 재생성(/retry, 씨앗 42 + retry)으로 보낸다. --seed가 같으면 같은 계획이다.
  - 남성 사진(--men, 파일 이름)은 남성 스타일, 나머지는 여성 스타일을 고른다 (리프컷 · 픽시컷은 양쪽).
  - 결과: <out>/results/<번호>.jpg, results.json(요청 · 헤더), review/<사진>.jpg(판정용 큰 그림),
    examples_sheet.jpg(통합 시트: 사진마다 한 줄).
  - 판정: 눈으로 본 뒤 {"번호": {"v": "ok" | "partial" | "bad", "note": "..."}} JSON을 만들어
    --render-only --verdicts <JSON>으로 다시 그리면 통합 시트에 판정(초록 맞음 · 주황 일부 · 빨강 안 맞음)이 붙는다.

    .venv\\Scripts\\python tools\\check_inpaint.py --server http://localhost:8000 ^
        --photos D:\\projects\\MS\\VI\\Learn\\example --men ex2.jpeg,ex3.jpeg,ex5.jpeg,ex8.jpeg ^
        --out D:\\projects\\MS\\VI\\A100\\check_examples_t4
    .venv\\Scripts\\python tools\\check_inpaint.py --photos D:\\projects\\MS\\VI\\Learn\\example ^
        --out D:\\projects\\MS\\VI\\A100\\check_examples_t4 --render-only --verdicts <판정.json>

두 모드 모두 서버가 PAINT_INPAINT=1이어야 한다(/health의 painter.inpaint). numpy · Pillow · OpenCV만 쓴다 (서버 .venv에 있음).
"""

import argparse
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SERVING = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVING))
from app.mock import fe_photo  # noqa: E402  서버가 사진을 맞추는 모양 (FE 흉내 512×512 JPEG)

# 기준 그림을 만든 요청 (A100 reference_v1-10k/requests.json의 지시문과 같은 서버 입력. 모두 서버 카탈로그에 있음)
STYLE = "/v1/transform"
DYE = "/v1/dye"
REQUESTS = {
    "dye_natural_brown": (DYE, {"color": "natural brown hair"}),
    "dye_blonde": (DYE, {"color": "blonde hair"}),
    "dye_ash_beige": (DYE, {"color": "ash beige hair"}),
    "dye_deep_violet": (DYE, {"color": "deep violet hair"}),
    "dye_blue_black": (DYE, {"color": "blue black hair"}),
    "very_short": (STYLE, {"style": "regular cut", "length": "very short hair", "curl": "straight", "color": "black hair"}),
    "bob": (STYLE, {"style": "bob cut", "length": "chin-length hair", "curl": "C-curl", "color": "black hair"}),
    "long": (STYLE, {"style": "one-length cut", "length": "long hair", "curl": "straight", "color": "black hair"}),
    "hippie": (STYLE, {"style": "hippie perm", "length": "long hair", "curl": "S-curl", "color": "olive khaki hair"}),
}
LIMIT = 3.0   # 잠긴 곳 ΔE 상한 (인계 6-3)
RATIO_GAP = 0.02  # 서버가 다시 그린 비율과 A100 마스크 비율의 차가 이보다 크면 알림
TILE = 200
PROMPTS = SERVING / "data" / "prompts.json"

# 예시 사진 모드
MEN_STYLES = {"dandy cut", "regular cut", "shadow perm", "regent cut", "az perm", "pomade hair", "soft two-block dandy cut",
              "see-through dandy cut", "spin swallow perm", "one-block dandy cut", "loop perm", "comma hair", "buzz cut"}
BOTH_STYLES = {"leaf cut", "pixie cut"}
NATURAL_COLORS = {"black hair", "natural brown hair", "reddish brown hair", "golden brown hair", "ash brown hair",
                  "ash beige hair", "blonde hair"}   # 선택 모드는 이 자연 계열을 60%, 나머지 패션 컬러를 40% 고른다
PHOTO_EXT = (".jpg", ".jpeg", ".png")
VERDICTS = {"ok": ("맞음", (40, 150, 60)), "partial": ("일부", (230, 140, 0)), "bad": ("안 맞음", (200, 40, 40))}


def post(server: str, path: str, photo: bytes, fields: dict, filename: str = "input.png",
         ctype: str = "image/png") -> tuple[bytes, dict]:
    """multipart/form-data로 보낸다 → (사진 바이트, 응답 헤더(소문자 이름))"""
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\n'
                 f"Content-Type: {ctype}\r\n\r\n".encode() + photo + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(f"{server.rstrip('/')}{path}", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read(), {k.lower(): v for k, v in r.headers.items()}


def locked_de(orig: np.ndarray, out: np.ndarray, repaint: np.ndarray) -> float:
    """잠긴 곳(repaint 밖) 색 차 ΔE76 평균 (app/service/inpaint_paint.locked_dE와 같은 식)"""
    def lab(a):
        return cv2.cvtColor(np.asarray(a, np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) * [100 / 255, 1, 1]

    d = np.linalg.norm(lab(out) - lab(orig), axis=-1)
    return float(d[~repaint].mean())


def memory_value(header: str, key: str) -> int | None:
    """X-Memory 'gpu_mb=8629; gpu_peak_mb=9399; ...'에서 key 값"""
    for part in header.split(";"):
        k, _, v = part.strip().partition("=")
        if k == key and v.lstrip("-").isdigit():
            return int(v)
    return None


def percent(value: str | None) -> float | None:
    """X-Inpaint '61%' → 0.61 (off·없음은 None)"""
    try:
        return float(value.rstrip("%")) / 100 if value and value.endswith("%") else None
    except ValueError:
        return None


def check_prompts(ref: Path) -> list[str]:
    """requests.json의 지시문이 서버 지시문 틀로 만든 글과 같은지 (다르면 같은 요청이 아니다)"""
    spec = json.loads((ref / "requests.json").read_text(encoding="utf-8"))
    cat = json.loads(PROMPTS.read_text(encoding="utf-8"))
    bad = []
    for name, (path, fields) in REQUESTS.items():
        if path == DYE:
            text = cat["dye_template"].format(c=fields["color"].removesuffix(" hair"))
        else:
            text = cat["template"].format(**fields)
        want = spec.get(name, {}).get("prompt")
        if want != text:
            bad.append(f"{name}: 기준 {want!r} ≠ 서버 {text!r}")
    return bad


def overlay(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """다시 그릴 곳을 노랗게"""
    a = np.asarray(img.convert("RGB"), np.float32)
    a[mask] = a[mask] * 0.5 + np.array([255, 220, 0], np.float32) * 0.5
    return Image.fromarray(a.astype(np.uint8))


def sheet(person: str, cells_top: list, rows: list, font, out: Path) -> None:
    """맨 위: 보낸 사진 · 다시 그릴 곳. 아래: 요청마다 A100 지금 · A100 제안 · 서버"""
    cols = 3
    w = 8 + cols * (TILE + 8) + 150
    h = 8 + (TILE + 30) * (1 + len(rows))
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    for j, (img, cap) in enumerate(cells_top):
        x = 158 + j * (TILE + 8)
        im.paste(img.resize((TILE, TILE), Image.LANCZOS), (x, 8))
        d.text((x, 8 + TILE + 4), cap, fill=(30, 30, 30), font=font)
    d.text((8, 8), person, fill=(0, 0, 0), font=font)
    for i, (name, cells, note) in enumerate(rows):
        y = 8 + (TILE + 30) * (i + 1)
        d.text((8, y), name, fill=(0, 0, 0), font=font)
        d.text((8, y + 24), note, fill=(160, 0, 0) if note.startswith("실패") else (60, 60, 60), font=font)
        for j, (img, cap) in enumerate(cells):
            x = 158 + j * (TILE + 8)
            if img is not None:
                im.paste(img.resize((TILE, TILE), Image.LANCZOS), (x, y))
            d.text((x, y + TILE + 4), cap, fill=(30, 30, 30), font=font)
    im.save(out, quality=90)


def font_of(size: int):
    try:
        return ImageFont.truetype("malgun.ttf", size)
    except OSError:
        return ImageFont.load_default()


def server_health(server: str) -> dict | None:
    """/health를 읽고 인페인트가 켜졌는지 본다 → health (못 쓰면 None)"""
    with urllib.request.urlopen(f"{server.rstrip('/')}/health", timeout=30) as r:
        health = json.loads(r.read())
    painter = health.get("painter") or {}
    print("서버:", health.get("state"), "| 그리기:", painter, "| GPU:", health.get("gpu"))
    if health.get("state") != "ready":
        print("서버가 아직 준비되지 않았습니다 (/health의 state가 ready일 때 다시 실행)")
        return None
    if not painter.get("inpaint"):
        if painter.get("inpaint_error"):
            print("서버가 인페인트를 켜지 못했습니다 (예전 방식으로 그리는 중):", painter["inpaint_error"])
        else:
            print("서버가 PAINT_INPAINT=1이 아닙니다 (/health의 painter.inpaint). Secret ML_ENV를 확인하세요")
        return None
    return health


# ------------------------------------------------------------ 기준 그림 모드 (--ref)

def run_reference(args, health: dict) -> int:
    bad = check_prompts(args.ref)
    for line in bad:
        print("지시문이 다름:", line)
    if bad:
        print("기준 그림과 같은 요청을 만들 수 없어 멈춥니다 (서버 data/prompts.json의 template·dye_template·컬러를 확인)")
        return 1

    people = args.people.split(",") if args.people else sorted(p.name for p in args.ref.iterdir() if (p / "input.png").exists())
    names = args.requests.split(",") if args.requests else list(REQUESTS)
    font = font_of(15)

    results, failed = [], 0
    for person in people:
        folder = args.ref / person
        photo = (folder / "input.png").read_bytes()
        orig = np.asarray(Image.open(BytesIO(photo)).convert("RGB"))
        repaint = np.asarray(Image.open(folder / "mask_repaint.png").convert("L")) > 127
        (args.out / person).mkdir(exist_ok=True)
        rows = []
        for k, name in enumerate(names):
            path, fields = REQUESTS[name]
            t = time.perf_counter()
            row = {"person": person, "request": name, "first_of_photo": k == 0}
            try:
                body, headers = post(args.server, path, photo, fields)
            except urllib.error.HTTPError as e:
                row["error"] = f"HTTP {e.code} {e.read()[:200]!r}"
            except OSError as e:
                row["error"] = f"{type(e).__name__}: {e}"
            if "error" not in row:
                got = Image.open(BytesIO(body)).convert("RGB")
                got.save(args.out / person / f"server__{name}.jpg", quality=95)
                ref_p = folder / f"proposed__{name}.jpg"
                ref_c = folder / f"current__{name}.jpg"
                memory = headers.get("x-memory", "")
                row.update(
                    seed=headers.get("x-seed"), inpaint=headers.get("x-inpaint"),
                    repaint_server=percent(headers.get("x-inpaint")), repaint_a100=round(float(repaint.mean()), 4),
                    server_ms=int(headers.get("x-elapsed-ms", "0") or 0), roundtrip_s=round(time.perf_counter() - t, 1),
                    gpu_peak_mb=memory_value(memory, "gpu_peak_mb"), gpu_reserved_mb=memory_value(memory, "gpu_reserved_mb"),
                    locked_de=round(locked_de(orig, np.asarray(got), repaint), 2),
                    a100_proposed_de=round(locked_de(orig, np.asarray(Image.open(ref_p).convert("RGB")), repaint), 2)
                    if ref_p.exists() else None)
                why = [w for w, bad in (("씨앗이 0이 아님", row["seed"] != "0"), ("X-Inpaint off", row["repaint_server"] is None),
                                        (f"ΔE {LIMIT} 이상", row["locked_de"] >= LIMIT)) if bad]
                ok = not why
                gap = (row["repaint_server"] - row["repaint_a100"]) if row["repaint_server"] is not None else None
                note = (f"ΔE {row['locked_de']:.2f} (A100 {row['a100_proposed_de']}) · {row['server_ms']:,}ms"
                        f" · 다시 그림 {row['inpaint']} (A100 {row['repaint_a100']:.0%})"
                        + (" · 마스크 다름" if gap is not None and abs(gap) > RATIO_GAP else "")
                        + (f" · {', '.join(why)}" if why else ""))
                cells = [(Image.open(ref_c).convert("RGB") if ref_c.exists() else None, "A100 지금"),
                         (Image.open(ref_p).convert("RGB") if ref_p.exists() else None, "A100 제안"),
                         (got, "서버")]
            else:
                ok, note, cells = False, row["error"][:40], [(None, "A100 지금"), (None, "A100 제안"), (None, "서버")]
            row["ok"] = ok
            failed += not ok
            results.append(row)
            rows.append((name, cells, ("" if ok else "실패 ") + note))
            print(f"{person}__{name}: {'통과' if ok else '실패'} {note}"
                  + (f" · VRAM 최대 할당 {row['gpu_peak_mb']:,} · 예약 {row['gpu_reserved_mb']:,}MiB"
                     if row.get("gpu_peak_mb") is not None and row.get("gpu_reserved_mb") is not None else ""), flush=True)
        sheet(person, [(Image.fromarray(orig), "보낸 사진"), (overlay(Image.fromarray(orig), repaint), "다시 그릴 곳 (A100)")],
              rows, font, args.out / f"{person}.jpg")

    done = [r for r in results if "error" not in r]
    summary = {"total": len(results), "failed": failed}
    if done:
        des = [r["locked_de"] for r in done]
        firsts = [r["server_ms"] for r in done if r["first_of_photo"]]
        rest = [r["server_ms"] for r in done if not r["first_of_photo"]]
        peaks = [r["gpu_peak_mb"] for r in done if r.get("gpu_peak_mb") is not None]
        reserved = [r["gpu_reserved_mb"] for r in done if r.get("gpu_reserved_mb") is not None]
        gaps = [abs(r["repaint_server"] - r["repaint_a100"]) for r in done if r.get("repaint_server") is not None]
        summary.update(locked_de_min=min(des), locked_de_median=round(statistics.median(des), 2), locked_de_max=max(des),
                       ms_first_photo_median=round(statistics.median(firsts)) if firsts else None,
                       ms_median=round(statistics.median(rest)) if rest else None,
                       gpu_peak_mb_max=max(peaks) if peaks else None, gpu_reserved_mb_max=max(reserved) if reserved else None,
                       repaint_gap_max=round(max(gaps), 4) if gaps else None)
    (args.out / "report.json").write_text(json.dumps({"summary": summary, "health": health, "results": results},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n요약:", json.dumps(summary, ensure_ascii=False))
    print("사람마다 한 장:", args.out, "| 기록:", args.out / "report.json")
    return 1 if failed else 0


# ------------------------------------------------------------ 예시 사진 모드 (--photos)

def plan_examples(photos: list[Path], men: set[str], seed: int, lo: int, hi: int, retry_share: float = 0.15) -> list[dict]:
    """사진마다 다른 요청 lo~hi개 (같은 조합은 한 번만). 사진마다 개수 · 염색 비율이 다르고, 사진 안에서는 스타일 · 기장을
    되도록 겹치지 않게 고른다. 컬러는 섞은 주머니에서 하나씩 꺼내 고루 나온다"""
    cat = json.loads(PROMPTS.read_text(encoding="utf-8"))
    names = {t: {x["modelTag"]: x["name"] for x in cat[k]}
             for t, k in (("style", "styles"), ("length", "lengths"), ("curl", "curls"), ("color", "colors"))}
    colors = [c["modelTag"] for c in cat["colors"]]
    shapes = [tuple(s) for s in cat["shapes"]]
    rng = random.Random(seed)
    sizes = list(range(lo, hi + 1))             # 2~10이 모두 한 번씩 나오게 섞고, 사진이 더 많으면 무작위로 채운다
    rng.shuffle(sizes)
    sizes += [rng.randint(lo, hi) for _ in range(max(0, len(photos) - len(sizes)))]
    pools = {"natural": [c for c in colors if c in NATURAL_COLORS], "vivid": [c for c in colors if c not in NATURAL_COLORS],
             "dye": colors}
    bags: dict[str, list] = {k: [] for k in pools}

    def next_color(kind: str, avoid: set) -> str:
        """컬러를 섞은 주머니에서 하나씩 (다 쓰면 다시 섞음) → 컬러가 고루 나온다"""
        bag, pool = bags[kind], pools[kind]
        for _ in range(2 * len(pool)):
            if not bag:
                bag.extend(rng.sample(pool, len(pool)))
            c = bag.pop()
            if c not in avoid:
                return c
        return rng.choice([c for c in pool if c not in avoid] or pool)

    used, plan = set(), []
    for i, (photo, n) in enumerate(zip(photos, sizes)):
        man = photo.name in men or photo.stem in men
        pool = [s for s in shapes if (s[0] in MEN_STYLES or s[0] in BOTH_STYLES)] if man else \
            [s for s in shapes if s[0] not in MEN_STYLES]
        styles = sorted({s[0] for s in pool})
        n_dye = min(n - 1, max(1, round(n * rng.uniform(0.25, 0.5))))
        kinds = ["dye"] * n_dye + ["style"] * (n - n_dye)
        rng.shuffle(kinds)
        lengths, picked, dyed, items = set(), set(), set(), []
        for kind in kinds:
            if kind == "style":   # 스타일을 먼저 고르고(사진 안에서 겹치지 않게) 그 스타일의 기장 · 컬 중 안 쓴 기장 쪽으로
                for _ in range(50):
                    st = rng.choice([s for s in styles if s not in picked] or styles)
                    opts = [s for s in pool if s[0] == st]
                    _, ln, cu = rng.choice([s for s in opts if s[1] not in lengths] or opts)
                    co = next_color("natural" if rng.random() < 0.6 else "vivid", set())
                    if ("style", st, ln, cu, co) not in used:
                        break
                used.add(("style", st, ln, cu, co))
                picked.add(st)
                lengths.add(ln)
                fields = {"style": st, "length": ln, "curl": cu, "color": co}
                label = f"{names['style'][st]} · {names['length'][ln]} · {names['curl'][cu]} · {names['color'][co]}"
                path = STYLE
            else:
                co = next_color("dye", dyed)
                dyed.add(co)
                fields, label, path = {"color": co}, f"염색 · {names['color'][co]}", DYE
            retry = rng.randint(1, 3) if rng.random() < retry_share else None
            if retry is not None:
                fields = {**fields, "retry": retry}
                label += f" (재생성 {retry})"
                path += "/retry"
            items.append({"id": f"{i + 1:02d}-{len(items) + 1:02d}", "photo": photo.name, "kind": kind,
                          "path": path, "fields": fields, "retry": retry, "label": label})
        plan += items
    return plan


def wrap(text: str, font, width: int, lines: int) -> list[str]:
    """글자 폭에 맞춰 줄을 나눈다 (넘치면 마지막 줄 끝을 …로)"""
    out, cur = [], ""
    for ch in text:
        if font.getlength(cur + ch) > width:
            out.append(cur)
            cur = ch.lstrip()
        else:
            cur += ch
    if cur:
        out.append(cur)
    if len(out) > lines:
        out = out[:lines]
        out[-1] = out[-1][:-1] + "…"
    return out


def tile_with(img: Image.Image | None, size: int, border: tuple | None) -> Image.Image:
    t = Image.new("RGB", (size, size), (235, 235, 235))
    if img is not None:
        t.paste(img.convert("RGB").resize((size, size), Image.LANCZOS))
    if border is not None:
        ImageDraw.Draw(t).rectangle([0, 0, size - 1, size - 1], outline=border, width=6)
    return t


def caption_of(r: dict) -> str:
    if r.get("error"):
        return f"{r['id']} {r['label']} · 오류 {r['error'][:40]}"
    return f"{r['id']} {r['label']} · 다시 그림 {r.get('inpaint')} · {r.get('server_ms', 0) / 1000:.1f}초"


def review_sheets(data: dict, photos_dir: Path, out: Path) -> None:
    """판정용: 사진마다 한 장 (서버 입력 + 결과를 큰 칸으로)"""
    T, cols, font = 320, 4, font_of(15)
    (out / "review").mkdir(exist_ok=True)
    by_photo: dict[str, list] = {}
    for r in data["results"]:
        by_photo.setdefault(r["photo"], []).append(r)
    for name, rs in by_photo.items():
        cells = [(fe_photo(Image.open(photos_dir / name).convert("RGB")), f"{name} (서버 입력 512)")]
        cells += [(Image.open(out / r["file"]) if r.get("file") else None, caption_of(r)) for r in rs]
        rows = (len(cells) + cols - 1) // cols
        im = Image.new("RGB", (8 + cols * (T + 8), 8 + rows * (T + 52)), "white")
        d = ImageDraw.Draw(im)
        for k, (img, cap) in enumerate(cells):
            x, y = 8 + (k % cols) * (T + 8), 8 + (k // cols) * (T + 52)
            im.paste(tile_with(img, T, None), (x, y))
            for j, line in enumerate(wrap(cap, font, T, 2)):
                d.text((x, y + T + 3 + j * 20), line, fill=(20, 20, 20), font=font)
        im.save(out / "review" / f"{name}.jpg", quality=90)


def integrated_sheet(data: dict, photos_dir: Path, verdicts: dict, out_path: Path) -> dict:
    """통합 시트: 사진마다 한 줄 (서버 입력 + 결과). 판정이 있으면 칸 테두리 색 + 판정 · 메모 → 판정 개수"""
    T, font, small, big = 176, font_of(13), font_of(12), font_of(22)
    by_photo: dict[str, list] = {}
    for r in data["results"]:
        by_photo.setdefault(r["photo"], []).append(r)
    cols = 1 + max(len(rs) for rs in by_photo.values())
    row_h = T + 4 + 3 * 16 + 3 * 15 + 10
    counts = {k: 0 for k in VERDICTS}
    for r in data["results"]:
        v = (verdicts.get(r["id"]) or {}).get("v")
        if v in counts:
            counts[v] += 1
    head = [f"인페인트 확인 · 예시 사진 {len(by_photo)}장 · 요청 {len(data['results'])}개 (사진마다 {min(len(v) for v in by_photo.values())}"
            f"~{max(len(v) for v in by_photo.values())}개, 같은 조합 없음, 일부 재생성)",
            f"서버 {data.get('server')} · {data.get('painter_text', '')} · {data.get('when', '')}"]
    if verdicts:
        head.append("판정 (눈으로): " + " · ".join(f"{VERDICTS[k][0]} {counts[k]}" for k in VERDICTS)
                    + "   테두리: 초록 맞음 · 주황 일부 · 빨강 안 맞음")
    if data.get("note"):
        head.append(data["note"])
    top = 12 + 30 + 22 * (len(head) - 1) + 8
    im = Image.new("RGB", (8 + cols * (T + 8), top + len(by_photo) * row_h), "white")
    d = ImageDraw.Draw(im)
    d.text((8, 8), head[0], fill=(0, 0, 0), font=big)
    for j, line in enumerate(head[1:]):
        d.text((8, 44 + j * 22), line, fill=(60, 60, 60), font=font)
    for i, (name, rs) in enumerate(by_photo.items()):
        y = top + i * row_h
        im.paste(tile_with(fe_photo(Image.open(photos_dir / name).convert("RGB")), T, None), (8, y))
        d.text((8, y + T + 4), name, fill=(0, 0, 0), font=font)
        d.text((8, y + T + 20), f"요청 {len(rs)}개", fill=(90, 90, 90), font=small)
        for k, r in enumerate(rs):
            x = 8 + (k + 1) * (T + 8)
            vd = verdicts.get(r["id"]) or {}
            mark = VERDICTS.get(vd.get("v"))
            img = Image.open(data["out"] / r["file"]) if r.get("file") else None
            im.paste(tile_with(img, T, mark[1] if mark else None), (x, y))
            yy = y + T + 4
            for line in wrap(caption_of(r).replace(f" · {r.get('server_ms', 0) / 1000:.1f}초", ""), font, T, 3):
                d.text((x, yy), line, fill=(20, 20, 20), font=font)
                yy += 16
            if mark:
                for line in wrap(f"{mark[0]}: {vd.get('note', '')}", small, T, 3):
                    d.text((x, yy), line, fill=mark[1], font=small)
                    yy += 15
    im.save(out_path, quality=88)
    return counts


def run_examples(args, health: dict | None) -> int:
    out = args.out
    results_path = out / "results.json"
    if args.render_only:
        data = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        photos = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in PHOTO_EXT)
        men = {m.strip() for m in args.men.split(",") if m.strip()}
        plan = plan_examples(photos, men, args.seed, args.min, args.max)
        print(f"계획: 사진 {len(photos)}장 · 요청 {len(plan)}개 (선택 {sum(r['kind'] == 'style' for r in plan)}, "
              f"염색 {sum(r['kind'] == 'dye' for r in plan)}, 재생성 {sum(r['retry'] is not None for r in plan)})", flush=True)
        (out / "results").mkdir(exist_ok=True)
        for r in plan:
            photo = args.photos / r["photo"]
            ctype = "image/png" if photo.suffix.lower() == ".png" else "image/jpeg"
            t = time.perf_counter()
            try:
                body, headers = post(args.server, r["path"], photo.read_bytes(), r["fields"], photo.name, ctype)
            except urllib.error.HTTPError as e:
                r["error"] = f"HTTP {e.code} {e.read()[:200].decode('utf-8', 'replace')}"
            except OSError as e:
                r["error"] = f"{type(e).__name__}: {e}"
            if "error" not in r:
                (out / "results" / f"{r['id']}.jpg").write_bytes(body)
                memory = headers.get("x-memory", "")
                r.update(file=f"results/{r['id']}.jpg", seed=headers.get("x-seed"), inpaint=headers.get("x-inpaint"),
                         server_ms=int(headers.get("x-elapsed-ms", "0") or 0), roundtrip_s=round(time.perf_counter() - t, 1),
                         gpu_peak_mb=memory_value(memory, "gpu_peak_mb"),
                         gpu_reserved_mb=memory_value(memory, "gpu_reserved_mb"))
            print(f"{r['id']} {r['photo']} {r['path']} {r['label']} → "
                  + (r["error"] if "error" in r else f"씨앗 {r['seed']} · 다시 그림 {r['inpaint']} · {r['server_ms']:,}ms"
                     f" · VRAM 할당 {r['gpu_peak_mb']} · 예약 {r['gpu_reserved_mb']}MiB"), flush=True)
        painter = (health or {}).get("painter") or {}
        data = {"server": args.server, "when": time.strftime("%Y-%m-%d %H:%M"), "seed": args.seed,
                "painter_text": f"{painter.get('model')} + LoRA {painter.get('lora')} · inpaint {painter.get('inpaint')}",
                "health": health, "results": plan}
        results_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    data["out"], data["note"] = out, args.note
    verdicts = json.loads(args.verdicts.read_text(encoding="utf-8")) if args.verdicts else {}
    review_sheets(data, args.photos, out)
    counts = integrated_sheet(data, args.photos, verdicts, out / "examples_sheet.jpg")
    rs = data["results"]
    done = [r for r in rs if "error" not in r]
    ms = [r["server_ms"] for r in done]
    summary = {"requests": len(rs), "errors": len(rs) - len(done),
               "inpaint_off": sum(r.get("inpaint") in (None, "off") for r in done),
               "ms_median": round(statistics.median(ms)) if ms else None, "ms_max": max(ms) if ms else None,
               "gpu_peak_mb_max": max((r["gpu_peak_mb"] for r in done if r.get("gpu_peak_mb") is not None), default=None),
               "gpu_reserved_mb_max": max((r["gpu_reserved_mb"] for r in done if r.get("gpu_reserved_mb") is not None),
                                          default=None),
               "verdicts": counts if verdicts else None}
    print("\n요약:", json.dumps(summary, ensure_ascii=False))
    print("판정용 그림:", out / "review", "| 통합 시트:", out / "examples_sheet.jpg")
    return 1 if summary["errors"] else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--ref", type=Path, help="기준 그림 모드: reference_v1-10k 폴더 (<사람>/input.png · mask_repaint.png ...)")
    ap.add_argument("--photos", type=Path, help="예시 사진 모드: 사진 폴더 (jpg · jpeg · png)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--people", default="", help="기준 그림 모드: 쉼표로 (비우면 --ref 안의 사람 모두)")
    ap.add_argument("--requests", default="", help="기준 그림 모드: 쉼표로 (비우면 9개 모두: " + ",".join(REQUESTS) + ")")
    ap.add_argument("--men", default="", help="예시 사진 모드: 남성 스타일을 고를 사진 파일 이름, 쉼표로")
    ap.add_argument("--seed", type=int, default=0, help="예시 사진 모드: 요청 고르기 씨앗 (같으면 같은 계획)")
    ap.add_argument("--min", type=int, default=2, help="예시 사진 모드: 사진마다 요청 수 최소")
    ap.add_argument("--max", type=int, default=10, help="예시 사진 모드: 사진마다 요청 수 최대")
    ap.add_argument("--verdicts", type=Path, help="예시 사진 모드: 눈으로 본 판정 JSON ({번호: {v, note}})")
    ap.add_argument("--render-only", action="store_true", help="예시 사진 모드: 보내지 않고 results.json으로 그림만 다시")
    ap.add_argument("--note", default="", help="예시 사진 모드: 통합 시트 머리글에 붙일 한 줄 (판정 기준 등)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if (args.ref is None) == (args.photos is None):
        ap.error("--ref(기준 그림 모드)와 --photos(예시 사진 모드) 중 하나만 주세요")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.photos is not None and args.render_only:
        return run_examples(args, None)
    health = server_health(args.server)
    if health is None:
        return 1
    return run_reference(args, health) if args.ref is not None else run_examples(args, health)


if __name__ == "__main__":
    sys.exit(main())
