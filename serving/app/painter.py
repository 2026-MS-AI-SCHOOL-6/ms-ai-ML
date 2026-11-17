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
- PAINT_INPAINT=1 (A100 인계 v4): 회색 자리(선택 모드에서 지우는 곳)를 8px 넓힌 곳만 다시 그리고 나머지는 원본 사진대로 둔다.
  인페인트(4단계마다 그 밖을 원본 잠재값으로 덮어씀) + 머리만 통계 디코딩(새 머리 자리만 그림 자신의 GroupNorm 통계,
  나머지는 원본 사진의 통계). 모델이 보는 입력·지시문·LoRA·씨앗은 그대로다 (KleinPainter._inpaint, app/service/inpaint_paint.py).
  0이면 위의 예전 길(사진 전체를 다시 그림)만 쓴다.
"""

import logging
import time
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
    # klein 인페인트 (PAINT_INPAINT=1): 회색 자리 = 선택 모드에서 지우는 곳 (app/service transform_input의 hole, bool).
    # 선택·염색 모두 이것을 8px 넓힌 곳만 다시 그린다. None이면 사진 전체를 다시 그린다 (염색에서 얼굴을 못 찾았을 때 등)
    hole: np.ndarray | None = None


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
    repaint: float | None = None           # klein 인페인트로 그렸으면 다시 그린 곳이 사진에서 차지한 비율 (0~1, 응답 헤더 X-Inpaint).
                                           # 사진 전체를 다시 그렸으면 None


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

        # 회색 자리만 다시 그리기 (PAINT_INPAINT=1, A100 인계 v4 HANDOVER_ml_server_inpaint.md). 위 파이프라인과 transformer·VAE를
        # 나눠 쓰는 인페인트 파이프라인이라 VRAM이 더 들지 않는다 (키트 inpaint_paint.build 그대로. diffusers의 from_pipe는
        # transformer까지 fp32로 바꿔서 쓰지 않는다). 0이면 만들지 않고 예전 길(사진 전체를 다시 그림)만 쓴다
        self.inpaint = s.paint_inpaint
        self.inpaint_error: str | None = None  # 인페인트를 켜려다 실패한 이유 (/health의 painter.inpaint_error)
        self.ip = self.inp = None
        self._photo: dict | None = None  # 마지막 사진의 원본 잠재값 · GroupNorm 통계 · 회색 입력 잠재값 (CPU RAM, _photo_latents)
        if self.inpaint:
            try:
                from .service import inpaint_paint

                self.ip, self.inp = inpaint_paint, inpaint_paint.build(pipe)
                log.info("PAINT_INPAINT=1: klein이 회색 자리(8px 넓힘)만 다시 그리고 나머지는 원본 사진대로 둡니다 "
                         "(인페인트 + 머리만 통계 디코딩). 사진 전체를 다시 그리려면 PAINT_INPAINT=0")
            except Exception as e:  # 인페인트만 못 켜도 서버는 예전 방식(사진 전체를 다시 그림)으로 계속 쓴다
                log.exception("PAINT_INPAINT=1인데 인페인트를 켜지 못했습니다. 사진 전체를 다시 그리는 예전 방식으로 씁니다")
                self.inpaint, self.inpaint_error, self.ip, self.inp = False, f"{type(e).__name__}: {e}", None, None

    def describe(self) -> dict:
        info = {"model": self.name, "storage": str(self.storage_dtype).removeprefix("torch."),
                "compute": str(self.compute_dtype).removeprefix("torch."), "device": self.device,
                "steps": self.steps, "guidance": self.guidance, "cfg": self.use_cfg, "lora": self.lora,
                "inpaint": self.inpaint}
        if self.inpaint_error:
            info["inpaint_error"] = self.inpaint_error
        return info

    def run(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """선택 모드: 학습 규칙으로 지운 사진(job.hairless) + 조합 글자.
        PAINT_INPAINT=1이면 회색 자리만 다시 그리고 나머지는 원본 사진대로 둔다 (_inpaint)"""
        if self._use_inpaint(job, segmenter):
            return self._inpaint(job, job.hairless, segmenter)
        out = self.paint(job.hairless, job.prompt, job.embeds, job.negative, job.seed)
        return PaintOutput(out, model_input=job.hairless, raw=out)

    def run_dye(self, job: PaintJob, segmenter=None) -> PaintOutput:
        """염색 모드: 원본 사진 그대로 + 염색 문장 (팀 LoRA가 학습의 12%인 염색 쌍으로 배운 방식).
        PAINT_INPAINT=1이면 선택 모드와 같은 회색 자리만 다시 그린다 (얼굴을 못 찾아 job.hole이 없으면 사진 전체)"""
        if self._use_inpaint(job, segmenter):
            return self._inpaint(job, None, segmenter)
        out = self.paint(job.work, job.prompt, job.embeds, job.negative, job.seed)
        return PaintOutput(out, model_input=job.work, raw=out)

    def _use_inpaint(self, job: PaintJob, segmenter) -> bool:
        """인페인트로 그릴지: PAINT_INPAINT=1이고 회색 자리와 경계 모델(새 머리 찾기)이 있을 때.
        키트의 디코딩(_decoder의 attention 층)이 정사각형 그림을 전제해서 정사각형이 아니면 사진 전체를 다시 그린다
        (API 경로는 사진을 512×512로 맞춰서 오지 않는다)"""
        if self.inp is None or job.hole is None or segmenter is None:
            return False
        if job.work.width != job.work.height:
            log.warning("인페인트는 정사각형 사진만 그립니다 (%dx%d) → 사진 전체를 다시 그립니다", *job.work.size)
            return False
        return True

    def _inpaint(self, job: PaintJob, cond: Image.Image | None, segmenter) -> PaintOutput:
        """회색 자리만 다시 그리기 (A100 인계 v4, 키트 inpaint_paint.py의 흐름 그대로). 엔진 lock 안에서 부른다
        (디코더 GroupNorm을 이 호출 동안만 바꿔 끼운다).
          1. 원본 사진의 잠재값과, 그것을 디코딩할 때의 GroupNorm 평균·분산 30쌍 (사진마다 한 번, _photo_latents)
          2. 그리기: 모델이 보는 입력은 예전과 같다 (선택 = 회색 입력 cond, 염색 = 원본). 4단계마다 회색 자리를 8px 넓힌 곳
             밖을 원본 사진의 잠재값으로 덮어써서 모델은 그 안만 바꾼다. 덮어쓸 원본은 선택 모드도 원본 사진이다
          3. 디코딩 두 번: 예전 방식(plain)으로 디코딩한 그림에서 SegFormer로 새 머리를 찾고, 새 머리 자리만 그 그림 자신의
             통계 · 나머지는 원본 사진의 통계로 다시 디코딩해 돌려준다 (그림 전체 통계를 쓰면 금발 머리가 잠근 얼굴까지 밝힌다)"""
        ip, pipe = self.ip, self.pipe
        t0 = time.perf_counter()
        lat_o, stats, cond_lat, made = self._photo_latents(job, cond)
        t1 = time.perf_counter()
        mask = ip.repaint_mask(job.hole)
        lat = ip.paint(self.inp, cond_lat, lat_o, mask, job.embeds.to(self.device, self.compute_dtype), job.seed,
                       steps=self.steps, guidance=self.guidance,
                       negative_prompt_embeds=job.negative.to(self.device, self.compute_dtype) if self.use_cfg else None)
        self._check_finite(lat)
        t2 = time.perf_counter()
        plain = ip.decode_plain(pipe, lat)
        new_hair = segmenter.predict(Image.fromarray(plain)).hair
        t3 = time.perf_counter()
        dev = pipe.vae.device
        out = ip.decode_hairstat(pipe, lat, [(m.to(dev), v.to(dev)) for m, v in stats], ip.hair_weight(new_hair))
        t4 = time.perf_counter()
        repaint = float(mask.mean())
        log.info("klein 인페인트: 다시 그린 곳 %.0f%% · 사진 준비 %s · 그리기 %.0fms · 디코딩 + 새 머리 찾기 %.0fms · "
                 "머리만 통계 디코딩 %.0fms", repaint * 100,
                 f"{(t1 - t0) * 1000:.0f}ms (새로 만듦: {', '.join(made)})" if made else "다시 씀",
                 (t2 - t1) * 1000, (t3 - t2) * 1000, (t4 - t3) * 1000)
        return PaintOutput(Image.fromarray(out), model_input=job.work if cond is None else cond,
                           raw=Image.fromarray(plain), repaint=repaint)

    def _photo_latents(self, job: PaintJob, cond: Image.Image | None) -> tuple:
        """사진마다 한 번만 만드는 것 → (원본 잠재값, GroupNorm 통계, 모델이 볼 입력의 잠재값, 새로 만든 것 이름들).
          원본 잠재값(fp32)과 그것을 디코딩할 때의 GroupNorm 통계 30쌍, 선택 모드의 회색 입력 잠재값 (염색은 원본 그대로).
        모두 CPU RAM에 둔다 (512×512면 약 1MB): GPU에 두면 사진마다 VRAM이 남고, GPU 자리가 klein을 내려도 남는다.
        같은 사진이면(엔진의 경계 결과와 같은 열쇠 work_key) 다시 쓴다. 회색 입력도 같은 사진이면 같은 그림이다
        (엔진이 같은 열쇠로 기억한 것). 마지막 사진 하나만 기억한다"""
        key, ip = job.work_key, self.ip
        photo, made = self._photo, []
        if photo is None or key is None or photo["key"] != key:
            lat = ip.encode(self.pipe, np.asarray(job.work.convert("RGB")))
            stats = ip.record_stats(self.pipe, lat)
            photo = {"key": key, "lat": lat.cpu(), "stats": [(m.cpu(), v.cpu()) for m, v in stats], "gray": None}
            made.append("원본 잠재값·통계")
        if cond is not None and photo["gray"] is None:
            photo["gray"] = ip.encode(self.pipe, np.asarray(cond.convert("RGB"))).cpu()
            made.append("회색 입력 잠재값")
        self._photo = None if key is None else photo
        return photo["lat"], photo["stats"], photo["lat"] if cond is None else photo["gray"], made

    def _check_finite(self, latents) -> None:
        if not self.torch.isfinite(latents).all():
            raise PaintError(f"그리기 모델 {self.compute_dtype} 계산에서 숫자가 넘쳤습니다 (inf/NaN). "
                             "PAINT_COMPUTE_DTYPE=float32 로 바꿔 보세요 (느려짐)")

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
            self._check_finite(latents)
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
