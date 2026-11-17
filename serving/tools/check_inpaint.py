"""인페인트 확인 (PAINT_INPAINT=1, A100 인계 v4 HANDOVER_ml_server_inpaint.md 6절): 기준 그림 8명 × 요청 9개를 서버에 보내
  1. A100 기준 그림(지금 방식 current · 제안 방식 proposed)과 한 장에 나란히 놓는다 (눈으로: 머리 모양 · 색 · 얼굴 톤)
  2. 잠긴 곳(mask_repaint.png 밖, 얼굴 포함)의 색 차 ΔE76 평균이 3 미만인지 본다 (키트 locked_dE와 같은 식.
     A100 제안 방식 0.73~2.16, 지금 방식 2.28~9.94)
  3. 요청당 시간(X-Elapsed-Ms)과 VRAM(X-Memory: 요청 중 최대 할당 gpu_peak_mb, 예약 gpu_reserved_mb)을 모은다.
     A100의 10.75GiB는 예약 기준(peak reserved)이라 gpu_reserved_mb와 견준다

  내 PC (T4는 SSH 터널 localhost:8000):
    .venv\\Scripts\\python tools\\check_inpaint.py --server http://localhost:8000 ^
        --ref D:\\projects\\MS\\VI\\A100\\export_ml_v4\\reference_v1-10k --out D:\\projects\\MS\\VI\\A100\\check_inpaint_t4

모두 처음 요청(씨앗 0)이다. 사진은 input.png(FE 모양 512)를 보내고 서버가 FE처럼 JPEG로 맞춘다. T4와 A100은 fp16 계산 순서가
달라 화소까지 같지는 않다. 서버가 PAINT_INPAINT=1이어야 한다(/health의 painter.inpaint). 기준 지시문(requests.json)이 서버
지시문 틀로 만든 글과 다르면 같은 요청이 아니라서 보내지 않고 멈춘다. 서버가 다시 그린 비율(X-Inpaint)과 A100 마스크 비율도
나란히 적는다 (2%p 넘게 다르면 알림: 서버 마스크가 다름).
실패(요청 오류, 씨앗이 0이 아님, X-Inpaint가 off, 잠긴 곳 ΔE 3 이상)가 있으면 종료 코드 1. numpy · Pillow · OpenCV만 쓴다
(서버 .venv에 있음). 인계 6-1(마스크를 전부 켜면 예전 방식과 같은 그림)은 API로 잴 수 없어서 이 도구에 없다 (README 3-7).
"""

import argparse
import json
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
PROMPTS = Path(__file__).resolve().parent.parent / "data" / "prompts.json"


def post(server: str, path: str, photo: bytes, fields: dict) -> tuple[bytes, dict]:
    """multipart/form-data로 보낸다 → (사진 바이트, 응답 헤더(소문자 이름))"""
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="input.png"\r\n'
                 f"Content-Type: image/png\r\n\r\n".encode() + photo + b"\r\n")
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--ref", type=Path, required=True, help="기준 그림 폴더 (reference_v1-10k: <사람>/input.png · mask_repaint.png ...)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--people", default="", help="쉼표로 (비우면 --ref 안의 사람 모두)")
    ap.add_argument("--requests", default="", help="쉼표로 (비우면 9개 모두: " + ",".join(REQUESTS) + ")")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(f"{args.server.rstrip('/')}/health", timeout=30) as r:
        health = json.loads(r.read())
    painter = health.get("painter") or {}
    print("서버:", health.get("state"), "| 그리기:", painter, "| GPU:", health.get("gpu"))
    if health.get("state") != "ready":
        print("서버가 아직 준비되지 않았습니다 (/health의 state가 ready일 때 다시 실행)")
        return 1
    if not painter.get("inpaint"):
        if painter.get("inpaint_error"):
            print("서버가 인페인트를 켜지 못했습니다 (예전 방식으로 그리는 중):", painter["inpaint_error"])
        else:
            print("서버가 PAINT_INPAINT=1이 아닙니다 (/health의 painter.inpaint). Secret ML_ENV를 확인하세요")
        return 1
    bad = check_prompts(args.ref)
    for line in bad:
        print("지시문이 다름:", line)
    if bad:
        print("기준 그림과 같은 요청을 만들 수 없어 멈춥니다 (서버 data/prompts.json의 template·dye_template·컬러를 확인)")
        return 1

    people = args.people.split(",") if args.people else sorted(p.name for p in args.ref.iterdir() if (p / "input.png").exists())
    names = args.requests.split(",") if args.requests else list(REQUESTS)
    try:
        font = ImageFont.truetype("malgun.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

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


if __name__ == "__main__":
    sys.exit(main())
