"""반복 요청에서 GPU·RAM이 제대로 비워지는지 본다 (GPU 자리 app/gpu_slot.py, 응답 헤더 X-Memory).

같은 요청 묶음을 여러 번(--cycles) 보내고, 요청마다 X-Memory(그린 직후 메모리)와 /health(ram_mb, gpu_slot)를 모은다.
  한 묶음: 선택 → 선택 재생성 → 염색 → 참고 사진 → 참고 사진 재생성 → 염색 → 선택
           (v2는 선택·염색 = klein, 참고 사진 = HairFastGAN이라 한 묶음에 두 번 바꿔 올린다)
판정
  1. 응답       모두 200
  2. GPU 자리   요청마다 그 모드의 모델이 GPU에 있고(on_gpu), 모델이 바뀐 요청에서만 옮겼다(swap_ms)
  3. VRAM 비우기 같은 모델이 GPU에 있을 때 gpu_mb가 묶음마다 같다 (둘째 묶음부터 8MiB 안, 첫 묶음과는 64MiB 안)
                 내린 모델의 사본이나 요청 중에 만든 텐서가 GPU에 남으면 묶음마다 늘거나 처음보다 커진다
  4. 남은 양     gpu_left_mb(그리기 전보다 늘어난 양)가 둘째 묶음부터 0
  5. 여유       요청 중 최대(gpu_peak_mb)가 GPU 전체보다 512MiB 넘게 적다
  6. RAM 비우기  같은 모델이 GPU에 있을 때 /health의 ram_mb가 첫 묶음보다 256MiB 넘게 늘지 않는다
  7. 같은 그림   같은 요청은 묶음마다 같은 그림 (RAM 원본에서 다시 올린 가중치가 그대로인지. 픽셀 차 2까지는 경고)
GPU가 없는 서버(CPU)는 3·4·5를 건너뛴다. 다른 사람의 요청이 사이에 끼면(바꿔 올린 횟수로 알아챔) 그 요청은 2에서 뺀다.

  내 PC → T4 (SSH 터널 localhost:8000):
    .venv\\Scripts\\python tools\\check_memory.py --server http://localhost:8000 ^
        --photo D:\\projects\\MS\\VI\\Learn\\example\\ex1.jpeg --reference D:\\projects\\MS\\VI\\Learn\\example\\ex2.jpeg

표준 라이브러리 + Pillow·NumPy만 쓴다 (check_reference.py와 같음).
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
from PIL import Image

TAGS = {"style": "bob cut", "length": "chin-length hair", "curl": "C-curl", "color": "black hair"}  # 카탈로그에 있는 조합
DYE = {"color": "ash brown hair"}
REF = {"color": "straight"}  # 참고 사진 색 그대로
# (이름, 경로, 칸, 참고 사진을 보내는지)
CYCLE = [
    ("선택", "/v1/transform", TAGS, False),
    ("선택 재생성", "/v1/transform/retry", {**TAGS, "retry": "1"}, False),
    ("염색", "/v1/dye", DYE, False),
    ("참고 사진", "/v1/reference", REF, True),
    ("참고 사진 재생성", "/v1/reference/retry", {**REF, "retry": "1"}, True),
    ("염색", "/v1/dye", DYE, False),
    ("선택", "/v1/transform", TAGS, False),
]
MODE = {"/v1/transform": "transform", "/v1/dye": "dye", "/v1/reference": "reference"}
GPU_SPREAD_LATER, GPU_SPREAD_FIRST, PEAK_MARGIN, RAM_GROWTH = 8, 64, 512, 256  # MiB


def post(server: str, path: str, fields: dict, files: dict) -> tuple[int, bytes, dict]:
    """multipart/form-data → (상태, 본문, 소문자 헤더)"""
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    for name, data in files.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{name}.jpg"\r\n'
                     f"Content-Type: image/jpeg\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(f"{server}{path}", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.status, r.read(), {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        return e.code, e.read(), {k.lower(): v for k, v in e.headers.items()}


def health(server: str) -> dict:
    with urllib.request.urlopen(f"{server}/health", timeout=30) as r:
        return json.loads(r.read())


def parse_memory(value: str) -> dict:
    """'gpu_mb=7812; ...; on_gpu=flux2-klein; swap_ms=0' → dict (숫자는 int)"""
    out = {}
    for part in filter(None, (p.strip() for p in (value or "").split(";"))):
        key, _, val = part.partition("=")
        out[key] = int(val) if val.lstrip("-").isdigit() else val
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--photo", type=Path, required=True, help="손님 얼굴 사진 (선택·염색·참고 사진 모드의 image)")
    ap.add_argument("--reference", type=Path, required=True, help="참고 사진 (머리를 가져올 사람)")
    ap.add_argument("--cycles", type=int, default=3, help="묶음을 몇 번 보낼지 (기본 3)")
    ap.add_argument("--out", type=Path, help="받은 그림과 report.json을 둘 폴더 (선택)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    server = args.server.rstrip("/")
    photo, ref_photo = args.photo.read_bytes(), args.reference.read_bytes()

    h0 = health(server)
    if h0.get("state") != "ready":
        print(f"서버가 아직 준비되지 않았습니다 (state={h0.get('state')}, stage={h0.get('stage')})")
        return 1
    slot0 = h0.get("gpu_slot") or {}
    total = (h0.get("gpu") or {}).get("total_mb")
    expect = {"transform": h0["painter"].get("model"), "dye": h0.get("dye"), "reference": h0.get("reference")}
    print(f"서버: 그리기 {expect['transform']} · 염색 {expect['dye']} · 참고 사진 {expect['reference']} · "
          f"GPU {total or '없음'}MiB · GPU 자리 {slot0 or '없음'} · RAM {h0.get('ram_mb')}MiB")
    if "error" in slot0:
        print(f"GPU 자리를 나누지 못한 서버입니다: {slot0['error']}")

    rows, images = [], {}
    prev_on, prev_swaps = slot0.get("on_gpu"), slot0.get("swaps")
    print(f"{'#':>3} {'묶음':>2} {'요청':<10} {'상태':>4} {'GPU 모델':<12} {'옮김ms':>6} {'gpu':>6} {'남음':>4} {'최대':>6} "
          f"{'예약':>6} {'RAM':>6} {'시간ms':>7}")
    for cycle in range(1, args.cycles + 1):
        for name, path, fields, with_ref in CYCLE:
            files = {"image": photo, **({"reference": ref_photo} if with_ref else {})}
            t = time.perf_counter()
            status, body, headers = post(server, path, fields, files)
            mem = parse_memory(headers.get("x-memory", ""))
            h = health(server)
            slot = h.get("gpu_slot") or {}
            swaps = slot.get("swaps")
            mode = MODE[path.removesuffix("/retry")]
            row = {"n": len(rows) + 1, "cycle": cycle, "name": name, "path": path, "mode": mode, "status": status,
                   "mem": mem, "ram_mb": h.get("ram_mb"), "elapsed_ms": int(headers.get("x-elapsed-ms", 0) or 0),
                   "roundtrip_s": round(time.perf_counter() - t, 1), "seed": headers.get("x-seed"),
                   "prev_on": prev_on, "swaps": swaps,
                   # 이 요청 말고도 바꿔 올렸으면 다른 사람의 요청이 끼어든 것
                   "intruded": (swaps is not None and prev_swaps is not None
                                and swaps - prev_swaps != (1 if mem.get("swap_ms", 0) > 0 else 0))}
            rows.append(row)
            if status == 200:
                images.setdefault((path, json.dumps(fields, sort_keys=True)), []).append((row["n"], body))
                if args.out:
                    args.out.mkdir(parents=True, exist_ok=True)
                    (args.out / f"{row['n']:02d}_{mode}.jpg").write_bytes(body)
            else:
                print(f"    {path} → {status}: {body[:200].decode('utf-8', 'replace')}")
            # 다음 요청과 비교할 'GPU에 있는 모델'은 /health 값 (실패한 요청도 옮긴 뒤에 실패할 수 있다)
            prev_on, prev_swaps = slot.get("on_gpu", mem.get("on_gpu", prev_on)), swaps
            g = lambda k: mem.get(k, "-")  # noqa: E731
            print(f"{row['n']:>3} {cycle:>4} {name:<10} {status:>4} {str(g('on_gpu')):<12} {g('swap_ms'):>6} "
                  f"{g('gpu_mb'):>6} {g('gpu_left_mb'):>4} {g('gpu_peak_mb'):>6} {g('gpu_reserved_mb'):>6} "
                  f"{row['ram_mb'] or '-':>6} {row['elapsed_ms']:>7}" + ("  (다른 요청이 끼어듦)" if row["intruded"] else ""))

    results = judge(rows, images, expect, total, args.cycles)
    print()
    for verdict, what, detail in results:
        print(f"[{verdict}] {what}: {detail}")
    counts = {v: sum(r[0] == v for r in results) for v in ("통과", "경고", "실패", "건너뜀")}
    print("\n" + " · ".join(f"{k} {v}" for k, v in counts.items()))
    if args.out:
        (args.out / "report.json").write_text(json.dumps(
            {"health_before": h0, "rows": rows, "results": [{"verdict": v, "check": w, "detail": d} for v, w, d in results]},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print("기록:", args.out / "report.json")
    return 1 if counts["실패"] else 0


def judge(rows: list, images: dict, expect: dict, total: int | None, cycles: int) -> list:
    out = []
    ok = [r for r in rows if r["status"] == 200]
    bad = [f"#{r['n']} {r['path']} {r['status']}" for r in rows if r["status"] != 200]
    out.append(("실패" if bad else "통과", "1. 응답", ", ".join(bad) if bad else f"{len(rows)}건 모두 200"))

    slot = any("on_gpu" in r["mem"] for r in ok)
    if not slot:
        out.append(("건너뜀", "2. GPU 자리", "X-Memory에 on_gpu가 없음 (GPU 자리가 없는 서버: v1·스텁·GPU 없음·klein만)"))
    else:
        wrong = []
        for r in ok:
            if r["intruded"]:
                continue
            on, swap = r["mem"].get("on_gpu"), r["mem"].get("swap_ms", 0)
            if on != expect[r["mode"]]:
                wrong.append(f"#{r['n']} {r['name']}: GPU에 {on} (기대 {expect[r['mode']]})")
            elif (swap > 0) != (r["prev_on"] != on):
                wrong.append(f"#{r['n']} {r['name']}: 앞 요청 {r['prev_on']} → {on}인데 옮김 {swap}ms")
        swaps = [r for r in ok if r["mem"].get("swap_ms", 0) > 0]
        times = {}
        for r in swaps:
            times.setdefault(r["mem"]["on_gpu"], []).append(r["mem"]["swap_ms"])
        detail = ", ".join(f"{m} 올리기 {min(v)}~{max(v)}ms ({len(v)}번)" for m, v in times.items())
        out.append(("실패" if wrong else "통과", "2. GPU 자리", "; ".join(wrong) if wrong else detail or "옮긴 적 없음"))

    by_state: dict[str, list] = {}
    for r in ok:
        by_state.setdefault(str(r["mem"].get("on_gpu", "고정")), []).append(r)
    gpu = any("gpu_mb" in r["mem"] for r in ok)
    if not gpu:
        for what in ("3. VRAM 비우기", "4. 남은 양", "5. 여유"):
            out.append(("건너뜀", what, "X-Memory에 GPU 값이 없음 (CUDA 없는 서버)"))
    else:
        verdict, lines = "통과", []
        for state, rs in by_state.items():
            vals = [r["mem"]["gpu_mb"] for r in rs]
            later = [r["mem"]["gpu_mb"] for r in rs if r["cycle"] >= 2]
            spread_all = max(vals) - min(vals)
            spread_later = max(later) - min(later) if later else 0
            if spread_later > GPU_SPREAD_LATER or spread_all > GPU_SPREAD_FIRST:
                verdict = "실패"
            lines.append(f"{state} {min(vals):,}~{max(vals):,}MiB ({len(vals)}번, 둘째 묶음부터 차이 {spread_later}MiB)")
        out.append((verdict, "3. VRAM 비우기", "; ".join(lines)))
        left = [(r["n"], r["mem"].get("gpu_left_mb", 0)) for r in ok if r["cycle"] >= 2]
        stuck = [f"#{n} {v}MiB" for n, v in left if abs(v) > 1]
        first = [f"#{r['n']} {r['mem'].get('gpu_left_mb')}MiB" for r in ok
                 if r["cycle"] == 1 and abs(r["mem"].get("gpu_left_mb", 0)) > 1]
        detail = ("둘째 묶음부터 남음: " + ", ".join(stuck)) if stuck else ("둘째 묶음부터 0" if left else "묶음이 하나뿐")
        out.append(("실패" if stuck else "통과", "4. 남은 양", detail + (f" (첫 묶음: {', '.join(first)})" if first else "")))
        peak = max(r["mem"].get("gpu_peak_mb", 0) for r in ok)
        peaks = {s: max(r["mem"].get("gpu_peak_mb", 0) for r in rs) for s, rs in by_state.items()}
        room = (total - peak) if total else None
        out.append(("통과" if room is not None and room > PEAK_MARGIN else "실패" if room is not None else "경고", "5. 여유",
                    f"요청 중 최대 {peak:,}MiB / 전체 {total or '?'}MiB (여유 {room if room is not None else '?'}MiB) · "
                    + ", ".join(f"{s} {p:,}" for s, p in peaks.items())))

    ram_rows = [r for r in ok if r["ram_mb"]]
    if not ram_rows or cycles < 2:
        out.append(("건너뜀", "6. RAM 비우기", "ram_mb가 없거나 묶음이 하나뿐"))
    else:
        verdict, lines = "통과", []
        for state, rs in by_state.items():
            first = [r["ram_mb"] for r in rs if r["cycle"] == 1 and r["ram_mb"]]
            last = [r["ram_mb"] for r in rs if r["cycle"] == cycles and r["ram_mb"]]
            if not first or not last:
                continue
            growth = max(last) - max(first)
            if growth > RAM_GROWTH:
                verdict = "실패"
            lines.append(f"{state} 첫 묶음 최대 {max(first):,} → 마지막 {max(last):,}MiB ({growth:+}MiB)")
        out.append((verdict, "6. RAM 비우기", "; ".join(lines)))

    verdict, lines = "통과", []
    for (path, _), shots in images.items():
        if len(shots) < 2:
            continue
        base = np.asarray(Image.open(BytesIO(shots[0][1])).convert("RGB"), np.int16)
        diffs = [int(np.abs(np.asarray(Image.open(BytesIO(b)).convert("RGB"), np.int16) - base).max()) for _, b in shots[1:]]
        worst = max(diffs)
        if worst > 2:
            verdict = "실패"
        elif worst > 0 and verdict == "통과":
            verdict = "경고"
        lines.append(f"{path} {len(shots)}장 최대 차 {worst}")
    out.append((verdict if lines else "건너뜀", "7. 같은 그림", "; ".join(lines) or "같은 요청이 두 번 이상 없음"))
    return out


if __name__ == "__main__":
    sys.exit(main())
