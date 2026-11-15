#!/usr/bin/env python
"""그리기 transformer를 fp8로 저장한다 (한 번만 하면 된다). 저장한 폴더를 PAINT_TRANSFORMER로 쓴다.

  python tools/save_fp8.py --model /models/FLUX.2-klein-9B --out /models/klein-9b-fp8
  python tools/save_fp8.py --model /models/FLUX.2-klein-9B --lora /models/hair-lora.safetensors --out /models/hair-klein-fp8
  python tools/save_fp8.py --model /models/FLUX.2-klein-9B --transformer /models/hair-klein-ft --out /models/hair-klein-fp8

- 디스크와 서버 적재 RAM이 절반이 된다 (klein 9B: 약 18GB → 9GB). 서버 시작도 그만큼 빨라진다.
- 서버가 시작할 때 하는 변환(fp16으로 올린 뒤 fp8로 바꾸기)을 미리 해 두는 것이라 결과 그림은 같다.
- LoRA는 fp16에서 합친 뒤 fp8로 바꾼다 (서버의 PAINT_LORA와 같은 순서).
- 필요한 것: RAM = transformer fp16 크기 + 여유 (9B면 약 22GB). GPU는 필요 없다.
- 서버 컨테이너 안에서: docker exec -it vi-ml python tools/save_fp8.py --model /models/FLUX.2-klein-9B --out /models/<이름>
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # serving/ (app 패키지)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="diffusers 형식 FLUX.2 klein 폴더")
    ap.add_argument("--transformer", type=Path, help="따로 학습한 transformer 폴더·파일 (없으면 --model/transformer)")
    ap.add_argument("--lora", type=Path, help="합칠 LoRA 파일")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--out", required=True, type=Path, help="저장할 폴더 (PAINT_TRANSFORMER로 쓴다)")
    ap.add_argument("--dtype", default="float16", help="LoRA를 합칠 때의 dtype. 서버의 PAINT_COMPUTE_DTYPE와 같게")
    args = ap.parse_args()

    import torch
    from diffusers import Flux2KleinPipeline

    from app.painter import FP8_MARKER, load_transformer

    dtype = getattr(torch, args.dtype)
    transformer, is_fp8 = load_transformer(args.model, args.transformer, dtype)
    if is_fp8:
        sys.exit(f"이미 fp8로 저장된 폴더입니다: {args.transformer}")
    if args.lora:
        # LoRA 형식 변환은 파이프라인의 load_lora_weights가 해 준다 (VAE·Qwen은 필요 없어서 올리지 않음)
        pipe = Flux2KleinPipeline.from_pretrained(
            str(args.model), transformer=transformer, vae=None, text_encoder=None, tokenizer=None)
        pipe.load_lora_weights(str(args.lora), adapter_name="hair")
        pipe.fuse_lora(lora_scale=args.lora_scale)
        pipe.unload_lora_weights()
        transformer = pipe.transformer

    # 서버와 같은 규칙으로 fp8로 바꾼다 (Linear 가중치만 fp8, norm 등 diffusers가 건너뛰는 층은 fp16 그대로)
    transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=dtype)
    args.out.mkdir(parents=True, exist_ok=True)
    transformer.save_pretrained(str(args.out), safe_serialization=True, max_shard_size="5GB")
    counts = {}
    for p in transformer.parameters():
        counts[str(p.dtype)] = counts.get(str(p.dtype), 0) + p.numel()
    (args.out / FP8_MARKER).write_text(json.dumps({
        "storage": "float8_e4m3fn", "compute": args.dtype,
        "source": str(args.transformer or args.model / "transformer"),
        "lora": str(args.lora) if args.lora else None, "lora_scale": args.lora_scale if args.lora else None,
        "params": counts,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in args.out.glob("*.safetensors")) / 2**30
    print(f"저장 완료: {args.out} ({size:.1f}GB) · dtype별 파라미터 수 {counts}")
    print(f"서버 설정: PAINT_TRANSFORMER={args.out}" + ("  (LoRA는 합쳤으니 PAINT_LORA는 비운다)" if args.lora else ""))


if __name__ == "__main__":
    main()
