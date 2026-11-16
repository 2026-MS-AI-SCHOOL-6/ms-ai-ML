"""v2 기준 그림 대조: 예시 사진 6장 × 요청 3개를 서버 /v1/transform(처음 요청 = 씨앗 0)에 보내고,
A100 학습 세션이 만든 기준 그림(reference_step-XXXXXX/<사진>__<요청>.jpg)과 한 장에 나란히 놓는다.

  내 PC (T4는 SSH 터널 localhost:8000):
    .venv\\Scripts\\python tools\\check_reference.py --server http://localhost:8000 ^
        --photos D:\\projects\\MS\\VI\\Learn\\example --ref D:\\projects\\MS\\VI\\A100\\export_ml_v2\\reference_step-010000 ^
        --out D:\\projects\\MS\\VI\\A100\\check_t4

판정은 눈으로 한다: 머리 모양 · 기장 · 앞머리 · 배경 톤이 같아야 한다. GPU가 달라 fp16 계산 순서가 달라서 화소까지 같지는
않다(A100 HANDOVER_ml_server_v2plus.md 2-1). 크게 다르면 입력 규칙 → 글자 틀 → LoRA 적용 → 정밀도 · 잡음 순으로 의심한다.
화소 차(0~255 평균)와 장당 시간(X-Elapsed-Ms)은 참고 숫자로 함께 적는다. 표준 라이브러리 + Pillow만 쓴다.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 기준 그림을 만든 요청 (A100 reference_prompts.json과 같음. 셋 다 서버 카탈로그에 있는 조합)
REQUESTS = {
    "very_short": {"style": "regular cut", "length": "very short hair", "curl": "straight", "color": "black hair"},
    "bob": {"style": "bob cut", "length": "chin-length hair", "curl": "C-curl", "color": "black hair"},
    "long": {"style": "one-length cut", "length": "long hair", "curl": "straight", "color": "black hair"},
}
TILE = 256


def post_transform(server: str, photo: bytes, fields: dict) -> tuple[bytes, dict]:
    """multipart/form-data로 /v1/transform에 보낸다 → (사진 바이트, 응답 헤더)"""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="photo.jpg"\r\n'
                 f"Content-Type: image/jpeg\r\n\r\n".encode() + photo + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(f"{server.rstrip('/')}/v1/transform", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read(), {k.lower(): v for k, v in r.headers.items()}  # 서버는 헤더 이름을 소문자로 보낸다


def find_photo(folder: Path, stem: str) -> Path | None:
    return next((p for p in sorted(folder.glob(f"{stem}.*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")), None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--photos", type=Path, required=True, help="ex1~ex6이 있는 폴더 (1024 JPEG)")
    ap.add_argument("--ref", type=Path, required=True, help="기준 그림 폴더 (reference_step-XXXXXX)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--names", default="ex1,ex2,ex3,ex4,ex5,ex6")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(f"{args.server.rstrip('/')}/health", timeout=30) as r:
        health = json.loads(r.read())
    print("서버:", health.get("state"), "| 그리기:", health.get("painter"), "| 염색:", health.get("dye"),
          "| 참고 사진:", health.get("reference"))
    if health.get("state") != "ready":
        print("서버가 아직 준비되지 않았습니다 (/health의 state가 ready일 때 다시 실행)")
        return 1

    rows, summary = [], []
    for stem in args.names.split(","):
        photo_path = find_photo(args.photos, stem)
        if photo_path is None:
            print(f"{stem}: 사진이 없어 건너뜀 ({args.photos})")
            continue
        photo = photo_path.read_bytes()
        cells = [(Image.open(photo_path).convert("RGB"), stem)]
        for name, fields in REQUESTS.items():
            t = time.perf_counter()
            try:
                body, headers = post_transform(args.server, photo, fields)
            except urllib.error.HTTPError as e:
                print(f"{stem}__{name}: HTTP {e.code} {e.read()[:200]!r}")
                continue
            got = Image.open(BytesIO(body)).convert("RGB")
            got.save(args.out / f"{stem}__{name}.jpg", quality=95)
            ref_path = args.ref / f"{stem}__{name}.jpg"
            ref = Image.open(ref_path).convert("RGB") if ref_path.exists() else None
            diff = (np.abs(np.asarray(got, np.int16) - np.asarray(ref.resize(got.size), np.int16)).mean()
                    if ref is not None else float("nan"))
            elapsed = headers.get("x-elapsed-ms", "?")
            summary.append((f"{stem}__{name}", headers.get("x-seed"), elapsed, diff))
            print(f"{stem}__{name}: 씨앗 {headers.get('x-seed')} · 서버 {elapsed}ms · 왕복 {time.perf_counter() - t:.1f}초 · "
                  f"기준 그림과 화소 차 평균 {diff:.1f}")
            cells += [(ref, f"기준 {name}"), (got, f"서버 {name}")]
        rows.append(cells)

    try:
        font = ImageFont.truetype("malgun.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    cols = max(len(r) for r in rows) if rows else 0
    sheet = Image.new("RGB", (8 + cols * (TILE + 8), 8 + len(rows) * (TILE + 30)), "white")
    d = ImageDraw.Draw(sheet)
    for i, cells in enumerate(rows):
        y = 8 + i * (TILE + 30)
        for j, (im, cap) in enumerate(cells):
            x = 8 + j * (TILE + 8)
            if im is not None:
                sheet.paste(im.resize((TILE, TILE), Image.LANCZOS), (x, y))
            d.text((x, y + TILE + 4), cap, fill=(30, 30, 30), font=font)
    sheet.save(args.out / "compare.jpg", quality=92)
    (args.out / "summary.json").write_text(json.dumps(
        [{"name": n, "seed": s, "server_ms": e, "pixel_diff": round(float(df), 2)} for n, s, e, df in summary],
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("한 장으로 본 그림:", args.out / "compare.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
