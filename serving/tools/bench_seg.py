#!/usr/bin/env python
"""경계 모델(SegFormer-B5) GPU 상주 vs CPU 상주 비교. 서버와 같은 코드(app/segmenter.py)로 잰다.

  python tools/bench_seg.py --ckpt /models/hairseg/segformer-b5_hairseg_ep15_best.pt --image 사진.jpg
  python tools/bench_seg.py --ckpt ... --devices cpu --threads 4      # VM vCPU 수에 맞춰 CPU만
  서버 컨테이너 안에서: docker exec -it vi-ml python tools/bench_seg.py --ckpt /models/hairseg/<파일>.pt

장치마다 적재 시간, 사진 1장 시간(TTA 포함, 평균·p50·p95), 늘어난 RAM, 최대 VRAM을 표로 보여 준다.
"""

import argparse
import gc
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # serving/ (app 패키지)

from PIL import Image  # noqa: E402


def rss_mb() -> float:
    """이 프로세스가 쓰는 RAM(MB)"""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float("nan")


def bench(device: str, args, image: Image.Image) -> dict:
    import torch

    from app.segmenter import HairSegmenter

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        vram0 = torch.cuda.memory_allocated()
    ram0 = rss_mb()
    t0 = time.perf_counter()
    seg = HairSegmenter(Path(args.ckpt), device, args.size, not args.no_tta)
    load_s = time.perf_counter() - t0
    for _ in range(args.warmup):
        seg.predict(image)
    times = []
    for _ in range(args.runs):
        t = time.perf_counter()
        masks = seg.predict(image)  # 결과를 CPU로 가져오므로 GPU 동기화가 포함된다
        times.append((time.perf_counter() - t) * 1000)
    row = {
        "device": device if device == "cuda" else f"cpu ({torch.get_num_threads()}스레드)",
        "load_s": load_s,
        "mean_ms": statistics.mean(times),
        "p50_ms": statistics.median(times),
        "p95_ms": sorted(times)[max(0, round(len(times) * 0.95) - 1)],
        "ram_mb": rss_mb() - ram0,
        "vram_mb": (torch.cuda.max_memory_allocated() - vram0) / 2**20 if device == "cuda" else 0.0,
        "hair": masks.hair.mean() * 100,
    }
    del seg
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="SegFormer-B5 state_dict (.pt)")
    ap.add_argument("--image", help="시험 사진 (없으면 회색 512×512, 시간만 잰다)")
    ap.add_argument("--devices", default="cuda,cpu")
    ap.add_argument("--threads", type=int, help="CPU 스레드 수 (기본: PyTorch 기본값 = 코어 수)")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    image = Image.open(args.image).convert("RGB") if args.image else Image.new("RGB", (512, 512), (128, 128, 128))
    print(f"PyTorch {torch.__version__} · CPU 코어 {os.cpu_count()} · 사진 {image.size} · TTA {not args.no_tta}")
    rows = []
    for device in args.devices.split(","):
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA를 쓸 수 없어 cuda는 건너뜁니다")
            continue
        rows.append(bench(device, args, image))

    print("\n| 장치 | 적재 | 1장 평균 | p50 | p95 | 늘어난 RAM | 최대 VRAM | 머리 비율 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['device']} | {r['load_s']:.1f}초 | {r['mean_ms']:.0f}ms | {r['p50_ms']:.0f}ms | {r['p95_ms']:.0f}ms "
              f"| {r['ram_mb']:.0f}MB | {r['vram_mb']:.0f}MB | {r['hair']:.1f}% |")


if __name__ == "__main__":
    main()
