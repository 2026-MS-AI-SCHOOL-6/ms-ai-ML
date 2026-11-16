"""그리기 모델: FLUX.2 klein 4B 증류판 + 팀 LoRA (diffusers Flux2KleinPipeline, PAINT_MODEL 폴더대로).

- transformer: PAINT_STORAGE_DTYPE(기본 fp16)로 저장하고 PAINT_COMPUTE_DTYPE(기본 fp16)로 계산한다. 4B는 fp16으로 T4에 들어간다
  (A100에서 T4 조건 흉내: 상주 7.85GiB, 요청 중 최대 10.03GiB, inf/NaN 0/306장. HANDOVER_ml_server_v2plus.md 2절).
  둘이 다르면(fp8 저장 등) 층마다 계산 dtype으로 올려 계산한다 (diffusers layerwise casting). T4는 bf16이 없어 계산은 fp16.
- LoRA는 CPU에서 fp16 가중치에 합친(fuse) 뒤 내리고(unload) GPU로 옮긴다. 세기 1.0 (파일 metadata r 128 · alpha 64 → 0.5배).
- 글자 임베딩은 prompts.py가 미리 만들어 RAM에 얼려 둔 것을 받는다. 그래서 파이프라인에 Qwen(text_encoder)을 붙이지 않는다.
- VAE는 fp32로 둔다 (168MB라 작고, fp16 VAE는 숫자가 넘칠 수 있다).
- 선택 모드: 학습과 같은 규칙으로 지운 사진(회색 128, app/service)을 참고 사진(image=)으로 넣고 같은 크기로 새로 그린다.
  염색 모드: 원본 사진을 그대로 넣고 염색 문장으로 그린다. 두 모드 모두 그린 그림을 그대로 돌려준다 (PASTE_BACK=0).
- 잡음은 CPU 난수(torch.Generator("cpu")): 학습 키트 평가와 같아서 기기가 달라도 같은 씨앗이면 같은 잡음이다.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import Settings
from .hair_ops import caption

log = logging.getLogger("ml")

FP8_MARKER = "vi_fp8.json"  # tools/save_fp8.py 가 fp8로 저장한 폴더에 남기는 표시
GiB = 1024**3


class PaintError(RuntimeError):
    pass


@dataclass
class PaintJob:
    """그리기 모델에 넘기는 것 (작업 크기 기준). 모델마다 필요한 것만 쓴다"""

    work: Image.Image             # 사진 (klein: 염색 모드 입력, HairFastGAN: 이 사진의 얼굴을 맞춰 넣음)
    hairless: Image.Image         # 머리카락을 지운 사진 (klein 선택 모드 입력: 학습과 같은 규칙, 회색 128)
    hair: np.ndarray              # SegFormer가 찾은 머리카락 (bool)
    face: np.ndarray              # SegFormer가 찾은 얼굴 (bool)
    tags: dict                    # style·length·curl·color modelTag
    prompt: str
    embeds: Any = None            # klein: RAM에 얼려 둔 글자 임베딩
    negative: Any = None
    work_key: bytes | None = None          # 사진 픽셀의 해시. 같은 사진이면 얼굴 맞추기 결과를 다시 쓴다 (HairFastGAN)
    seed: int = 0                          # 씨앗 (엔진이 정함: 처음 요청은 모델의 기본 씨앗, 재생성은 42 + 재시도 횟수)
                                           # klein: 그리기 잡음, HairFastGAN: StyleGAN 잡음
    # 참고 사진 모드 (/v1/reference, HairFastGAN): 태그 대신 올린 참고 사진의 머리 모양·색을 옮긴다. tags의 color가 있으면 그 색으로
    reference: Image.Image | None = None      # 올린 참고 사진 (작업 크기). 얼굴 점은 이 사진에서 찾는다
    reference_cut: Image.Image | None = None  # 참고 사진에서 SegFormer로 머리·얼굴만 남긴 것. 없으면 참고 사진 그대로 쓴다
    reference_key: bytes | None = None        # 참고 사진 픽셀의 해시. 같은 참고 사진이면 맞추기 결과를 다시 쓴다
    reference_hair: np.ndarray | None = None  # 참고 사진의 머리카락 (작업 크기, bool). 컬러를 고르면 여기를 칠한다


@dataclass
class PaintOutput:
    image: Image.Image                     # 작업 크기 결과
    model_input: Image.Image | None = None  # 모델에 넣은 것 (확인용)
    raw: Image.Image | None = None          # 모델이 바로 낸 것
    notes: list[str] = field(default_factory=list)
    pasted: bool = False                   # 이미 바뀐 곳만 원본에 붙였는지 (HairFastGAN은 스스로 붙인다)
    variants: dict[str, Image.Image] = field(default_factory=dict)  # 합성 방식별 결과 (HairFastGAN)
    paste: str = ""                        # image가 어느 합성 방식인지
    inputs: dict[str, Image.Image] = field(default_factory=dict)  # 모델에 넣은 그림 하나하나 (HairFastGAN: face·shape)


def transformer_source(model_dir: Path, transformer: Path | None) -> Path:
    return transformer or model_dir / "transformer"


def load_ram_bytes(s: Settings) -> int:
    """그리기 모델을 올리는 동안 잠깐 필요한 RAM 어림 (transformer 파일 크기 + VAE fp32 + 여유 2GB)"""
    src = transformer_source(s.paint_model, s.paint_transformer)
    files = [src] if src.is_file() else list(src.glob("*.safetensors"))
    vae = sum(f.stat().st_size for f in (s.paint_model / "vae").glob("*.safetensors"))
    return sum(f.stat().st_size for f in files) + vae * 2 + 2 * GiB


def _load_fp8_folder(folder: Path, compute_dtype):
    """fp8로 저장한 폴더를 올린다. fp8 가중치는 그대로 두고, 나머지(norm 등)만 계산 dtype으로 맞춘다.

    diffusers from_pretrained는 fp8 텐서를 dtype 인자(없으면 fp32)로 올려 버려서 직접 읽는다.
    """
    import torch
    from accelerate import init_empty_weights
    from diffusers import Flux2Transformer2DModel
    from safetensors.torch import load_file

    with init_empty_weights():
        model = Flux2Transformer2DModel.from_config(Flux2Transformer2DModel.load_config(folder))
    state = {}
    for f in sorted(folder.glob("*.safetensors")):
        state.update(load_file(f))
    for name, tensor in state.items():
        if tensor.is_floating_point() and tensor.dtype != torch.float8_e4m3fn:
            state[name] = tensor.to(compute_dtype)
    model.load_state_dict(state, strict=True, assign=True)  # assign: 파일의 텐서를 dtype 그대로 쓴다
    return model


def load_transformer(model_dir: Path, transformer: Path | None, compute_dtype):
    """그리기 transformer를 CPU에 올린다 → (모델, fp8로 저장된 폴더였는지)"""
    from diffusers import Flux2Transformer2DModel

    src = transformer_source(model_dir, transformer)
    if src.is_file():  # 한 파일짜리 체크포인트 (BFL·ComfyUI 형식)
        model = Flux2Transformer2DModel.from_single_file(
            str(src), config=str(model_dir), subfolder="transformer", dtype=compute_dtype)
        return model, False
    if (src / FP8_MARKER).exists():
        return _load_fp8_folder(src, compute_dtype), True
    return Flux2Transformer2DModel.from_pretrained(str(src), dtype=compute_dtype), False


class KleinPainter:
    name = "flux2-klein"

    def __init__(self, s: Settings):
        import torch
        from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            log.warning("CUDA를 쓸 수 없어 그리기 모델을 CPU에서 돌립니다 (시험용으로만)")
        self.compute_dtype = getattr(torch, s.paint_compute_dtype)
        fp8 = torch.float8_e4m3fn
        storage = getattr(torch, s.paint_storage_dtype, None)
        if storage not in (torch.float16, torch.bfloat16, torch.float32, fp8):
            raise PaintError(f"PAINT_STORAGE_DTYPE은 float16 | bfloat16 | float32 | float8_e4m3fn 중 하나여야 합니다 "
                             f"(지금 값: {s.paint_storage_dtype})")

        # 늘 계산 dtype으로 올리고(LoRA도 거기에 합침), 저장 dtype이 다르면 아래에서 layerwise casting으로 내린다.
        # diffusers는 norm·임베딩 같은 층을 내리지 않고 그대로 두므로, 그 층은 계산 dtype이어야 한다
        # (저장 dtype으로 올리면 그 층과 입력의 dtype이 달라 "expected m1 and m2 to have the same dtype"으로 멈춤).
        # T4(fp16 저장 · fp16 계산)는 fp16으로 올려 fp16에 합치고 내리지 않는다
        transformer, is_fp8 = load_transformer(s.paint_model, s.paint_transformer, self.compute_dtype)
        self.storage_dtype = fp8 if is_fp8 else storage  # tools/save_fp8.py로 저장한 폴더는 설정과 상관없이 fp8
        vae = AutoencoderKLFlux2.from_pretrained(str(s.paint_model / "vae"), dtype=torch.float32)
        # text_encoder·tokenizer는 올리지 않는다 (임베딩은 이미 RAM에 있다)
        pipe = Flux2KleinPipeline.from_pretrained(
            str(s.paint_model), transformer=transformer, vae=vae, text_encoder=None, tokenizer=None)
        if s.paint_lora:
            if is_fp8:
                raise PaintError("fp8로 저장한 transformer에는 LoRA를 붙일 수 없습니다. "
                                 "tools/save_fp8.py --lora 로 합쳐서 다시 저장하세요")
            # CPU에서 fp16 가중치에 합친 다음 내린다 (학습 쪽 검증과 같은 순서). 세기는 1.0: 파일 metadata의 r·alpha로
            # diffusers가 alpha/r배로 붙인다 (팀 LoRA r 128 · alpha 64 → 0.5배, 학습과 같음)
            pipe.load_lora_weights(str(s.paint_lora), adapter_name="hair")
            cfg = getattr(pipe.transformer, "peft_config", {}).get("hair")
            if cfg is not None:
                log.info("LoRA %s: r %s · alpha %s · 세기 %s", s.paint_lora.name, cfg.r, cfg.lora_alpha, s.paint_lora_scale)
            pipe.fuse_lora(lora_scale=s.paint_lora_scale)
            pipe.unload_lora_weights()
        if self.storage_dtype != self.compute_dtype:  # 층마다 계산할 때만 계산 dtype으로 올린다
            pipe.transformer.enable_layerwise_casting(storage_dtype=self.storage_dtype, compute_dtype=self.compute_dtype)
        pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)

        self.pipe = pipe
        self.steps, self.guidance = s.paint_steps, s.paint_guidance
        self.default_seed = s.paint_seed  # 처음 요청의 씨앗 (PAINT_SEED, 기본 0. -1이면 엔진이 매번 무작위로 뽑음)
        # 증류판(klein 4B)은 CFG를 쓰지 않는다. base판에서 guidance > 1이면 빈 글자 임베딩을 같이 넣는다
        self.use_cfg = s.paint_guidance > 1 and not pipe.config.is_distilled
        self.lora = s.paint_lora.name if s.paint_lora else None

    def describe(self) -> dict:
        return {"model": self.name, "storage": str(self.storage_dtype).removeprefix("torch."),
                "compute": str(self.compute_dtype).removeprefix("torch."), "device": self.device,
                "steps": self.steps, "guidance": self.guidance, "cfg": self.use_cfg, "lora": self.lora}

    def run(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """선택 모드: 학습 규칙으로 지운 사진(job.hairless) + 조합 글자"""
        out = self.paint(job.hairless, job.prompt, job.embeds, job.negative, job.seed)
        return PaintOutput(out, model_input=job.hairless, raw=out)

    def run_dye(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """염색 모드: 원본 사진 그대로 + 염색 문장 (팀 LoRA가 학습의 12%인 염색 쌍으로 배운 방식)"""
        out = self.paint(job.work, job.prompt, job.embeds, job.negative, job.seed)
        return PaintOutput(out, model_input=job.work, raw=out)

    def paint(self, image: Image.Image, prompt: str, embeds, negative, seed: int) -> Image.Image:
        torch = self.torch
        with torch.inference_mode():
            # CPU 난수: 학습 키트 평가와 같아서 T4·A100·CPU 어디서든 같은 씨앗이면 같은 잡음 (diffusers가 GPU로 옮김)
            generator = torch.Generator("cpu").manual_seed(seed)
            latents = self.pipe(
                image=[image],
                prompt_embeds=embeds.to(self.device, self.compute_dtype),
                negative_prompt_embeds=negative.to(self.device, self.compute_dtype) if self.use_cfg else None,
                height=image.height,
                width=image.width,
                num_inference_steps=self.steps,
                guidance_scale=self.guidance,
                generator=generator,
                output_type="latent",  # VAE 디코딩은 아래에서 fp32로 한다
            ).images
            if not torch.isfinite(latents).all():
                raise PaintError(f"그리기 모델 {self.compute_dtype} 계산에서 숫자가 넘쳤습니다 (inf/NaN). "
                                 "PAINT_COMPUTE_DTYPE=float32 로 바꿔 보세요 (느려짐)")
            decoded = self.pipe.vae.decode(latents.to(torch.float32), return_dict=False)[0]
            return self.pipe.image_processor.postprocess(decoded, output_type="pil")[0]


class StubPainter:
    """그리기 모델이 없을 때: 머리를 지운 사진 아래에 넣으려던 글자를 써서 돌려준다 (연동 확인용)"""

    name = "stub"
    default_seed = 0  # 스텁은 씨앗을 쓰지 않는다 (처음 요청의 X-Seed에 보일 값)

    def describe(self) -> dict:
        return {"model": self.name}

    def paint(self, image: Image.Image, prompt: str, embeds=None, negative=None, seed=None) -> Image.Image:
        return caption(image, f"STUB: {prompt}")

    def run(self, job: PaintJob, segmenter=None) -> PaintOutput:
        out = self.paint(job.hairless, job.prompt)
        return PaintOutput(out, model_input=job.hairless, raw=out, notes=["그리기 모델 없음 (스텁)"])

    def run_dye(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """염색 모드 스텁: 사진에 고른 컬러만 써서 돌려준다 (CI·모델 없는 PC에서 경로 확인용)"""
        out = caption(job.work, f"STUB: dye {job.tags.get('color', '')}")
        return PaintOutput(out, model_input=job.work, raw=out, notes=["그리기 모델 없음 (스텁)"])

    def run_reference(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """참고 사진 모드 스텁: 얼굴 사진에 글자만 써서 돌려준다 (CI·모델 없는 PC에서 경로 확인용)"""
        out = caption(job.work, f"STUB: reference ({job.tags.get('color') or 'reference color'})")
        ref = job.reference_cut if job.reference_cut is not None else job.reference
        return PaintOutput(out, model_input=ref, raw=out, notes=["그리기 모델 없음 (스텁)"])
