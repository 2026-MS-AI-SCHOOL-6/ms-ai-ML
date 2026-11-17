"""klein 인페인트 그리기 + '머리만 통계' 디코딩 — ML 서버 painter에 붙일 참고 구현 (A100 학습 세션, 2026-11-18)

무엇을 하나
  1. 인페인트 (diffusers Flux2KleinInpaintPipeline, strength 1.0)
     - 4단계마다 마스크 밖 잠재값을 원본 사진의 잠재값으로 덮어쓴다(같은 노이즈로 그 단계만큼 섞은 값).
     - 그래서 모델은 마스크 안만 바꿀 수 있다.
     - 마스크 = 서비스 회색 자리(service_input.transform_input의 hole)를 사각 8px 넓힌 것. 선택 · 염색이 같다.
  2. '머리만 통계' 디코딩
     - VAE 디코더의 GroupNorm 30층은 그림 전체의 평균 · 분산으로 값을 맞춘다.
       그래서 머리가 밝아지면 잠긴 얼굴 · 배경까지 밝아진다(ΔE 5~8).
     - 새 머리 자리만 지금 그림의 평균 · 분산을 쓰고, 나머지는 원본 사진을 디코딩할 때의 평균 · 분산을 쓴다.
     - 그림을 합성하는 것이 아니라 디코더 안의 정규화 값만 고른다.

서버에서 바꾸는 곳: KleinPainter의 klein 호출과 VAE 디코딩 두 곳
  - 그대로 둠: 입력 규칙 · 지시문 · LoRA · fp16 · 씨앗
  - 흐름 (512 사진 하나):
      hair, face = SegFormer(work)                                   # 지금과 같음
      gray, hole = service_input.transform_input(work, hair, face)   # 지금과 같음 (NoFace면 지금처럼)
      lat_o = encode(pipe, work)                     # 사진마다 1번 (같은 사진이면 다시 씀)
      stats = record_stats(pipe, lat_o)              # 사진마다 1번 (같은 사진이면 다시 씀)
      cond  = encode(pipe, gray) if 선택 else lat_o  # 모델이 보는 입력은 지금과 같다
      lat = paint(inp, cond, lat_o, repaint_mask(hole), prompt_embeds, seed)
      plain = decode_plain(pipe, lat)                # 새 머리 찾기용
      new_hair = SegFormer(plain).hair
      out = decode_hairstat(pipe, lat, stats, hair_weight(new_hair))   # 손님에게 돌려줄 그림
diffusers 0.42.1 (서버 requirements와 같음). 함정 두 가지는 아래 build · encode 설명에 있다.
"""
import types

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinInpaintPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein_inpaint import retrieve_latents
from PIL import Image

TOK_PAD = 8        # 마스크를 사각으로 넓히는 폭 (px, 512 기준). 모델 칸은 16px이라, 다시 그릴 곳이 한 화소라도 든 칸은 모두 풀린다
HAIR_PAD = 4       # 새 머리를 넓히는 폭 (px, 원형)
HAIR_BLUR = 4.0    # 새 머리 경계를 흐리는 가우스 σ (px)


def build(pipe):
    """서버가 올린 Flux2KleinPipeline(fp16 transformer · fp32 VAE)과 가중치를 나눠 쓰는 인페인트 파이프라인 (VRAM 추가 없음).
    함정 1: Flux2KleinInpaintPipeline.from_pipe(pipe)를 쓰지 않는다. dtype을 안 주면 fp32로 바꾸는데,
            같이 쓰는 transformer까지 fp32가 되어 원래 파이프라인도 망가진다 → 부품을 넘겨 직접 만든다"""
    inp = Flux2KleinInpaintPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config), vae=pipe.vae,
                                    text_encoder=None, tokenizer=None, transformer=pipe.transformer,
                                    is_distilled=pipe.config.is_distilled)
    inp.set_progress_bar_config(disable=True)
    base = type(inp).prepare_latents

    def prep(self, image, timestep, bs, ch, h, w, dtype, device, generator=None, latents=None):
        out = list(base(self, image, timestep, bs, ch, h, w, dtype, device, generator, latents))
        lk = getattr(self, "_lock", None)
        if lk is not None:   # 덮어쓸 원본만 바꾼다 (모델이 보는 입력 · 노이즈는 그대로)
            x = lk.to(device, dtype)
            mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(x.device, x.dtype)
            std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(x.device, x.dtype)
            out[2] = self._pack_latents((x - mean) / std)
        return tuple(out)

    inp.prepare_latents = types.MethodType(prep, inp)
    return inp


def repaint_mask(hole):
    """다시 그릴 곳 (bool). hole = transform_input이 돌려준 회색 자리"""
    k = 2 * TOK_PAD + 1
    return cv2.dilate(np.asarray(hole, np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def encode(pipe, img):
    """(H, W, 3) uint8 RGB → VAE 잠재값을 2×2로 묶은 것 (1, 128, H/16, W/16), fp32, bn 정규화 전.
    함정 2: 파이프라인에 PIL을 그대로 주면 fp16으로 바꾼 뒤 VAE에 넣어 fp32 VAE에서 멈춘다 → fp32로 미리 인코딩해 넘긴다"""
    img = np.asarray(img, np.uint8)
    with torch.inference_mode():
        x = pipe.image_processor.preprocess(Image.fromarray(img), height=img.shape[0], width=img.shape[1]).to(pipe.vae.device, pipe.vae.dtype)
        return pipe._patchify_latents(retrieve_latents(pipe.vae.encode(x), sample_mode="argmax"))


def paint(inp, cond_lat, lock_lat, mask, prompt_embeds, seed, steps=4, guidance=1.0, negative_prompt_embeds=None):
    """→ 잠재값 (pipe.vae.decode에 바로 넣는 모양).
    cond_lat: 모델이 보는 입력 (선택 = 회색 입력, 염색 = 원본) · lock_lat: 마스크 밖을 덮어쓸 원본 사진 (늘 원본) · mask: repaint_mask
    노이즈는 CPU 난수 (A100 기준 그림과 같은 노이즈)"""
    inp._lock = lock_lat
    try:
        with torch.inference_mode():
            g = torch.Generator("cpu").manual_seed(seed)
            return inp(image=cond_lat, mask_image=Image.fromarray(np.asarray(mask, np.uint8) * 255), strength=1.0,
                       prompt_embeds=prompt_embeds, negative_prompt_embeds=negative_prompt_embeds, num_inference_steps=steps,
                       guidance_scale=guidance, generator=g, output_type="latent").images
    finally:
        inp._lock = None


# ------------------------------------------------------------ 디코딩
def _decoder(pipe, lat, mode, stats=None, weight=None):
    """mode: record (GroupNorm 평균 · 분산을 기록) | region (weight 1 = 자기 통계, 0 = stats 통계)"""
    mods = [m for m in pipe.vae.decoder.modules() if isinstance(m, torch.nn.GroupNorm)]
    rec, i = [], [0]
    w = None if weight is None else torch.from_numpy(np.asarray(weight, np.float32))[None, None].to(pipe.vae.device)

    def fwd(self, x):
        xg = x.float().reshape(x.shape[0], self.num_groups, -1)
        if mode == "record":
            rec.append((xg.mean(-1), xg.var(-1, unbiased=False)))
            return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        mu, var = stats[i[0]]
        i[0] += 1
        sh = x.shape
        y = ((xg - mu[..., None]) / torch.sqrt(var[..., None] + self.eps)).reshape(sh)
        yn = ((xg - xg.mean(-1, keepdim=True)) / torch.sqrt(xg.var(-1, unbiased=False, keepdim=True) + self.eps)).reshape(sh)
        if len(sh) == 4:
            m = F.interpolate(w, size=sh[-2:], mode="area")
        else:                       # VAE attention 층: (B, C, H×W). 정사각형 그림이 아니면 H · W를 따로 넘겨야 한다
            side = int(round(sh[-1] ** 0.5))
            assert side * side == sh[-1], f"정사각형이 아닌 attention 입력 {sh}"
            m = F.interpolate(w, size=(side, side), mode="area").reshape(1, 1, -1)
        y = m * yn + (1 - m) * y
        ex = [1] * (len(sh) - 2)
        return (y * self.weight.view(1, -1, *ex) + self.bias.view(1, -1, *ex)).to(x.dtype)

    try:
        for m in mods:
            m.forward = types.MethodType(fwd, m)      # 이 호출 동안만 (서버는 GPU lock 안에서 한 번에 하나)
        with torch.inference_mode():
            d = pipe.vae.decode(lat.to(pipe.vae.dtype), return_dict=False)[0]
        if mode == "region":
            assert i[0] == len(stats), (i[0], len(stats))
        return d, rec
    finally:
        for m in mods:
            del m.forward


def _to_uint8(pipe, decoded):
    return np.asarray(pipe.image_processor.postprocess(decoded, output_type="pil")[0].convert("RGB"))


def record_stats(pipe, lat_orig):
    """원본 사진 잠재값(encode 결과)을 디코딩하며 GroupNorm 평균 · 분산 30쌍을 기록 (사진마다 1번, 다시 쓸 수 있음)"""
    return _decoder(pipe, pipe._unpatchify_latents(lat_orig), "record")[1]


def decode_plain(pipe, lat):
    """지금 서버와 같은 디코딩 (새 머리를 찾는 데만 쓴다)"""
    with torch.inference_mode():
        return _to_uint8(pipe, pipe.vae.decode(lat.to(pipe.vae.dtype), return_dict=False)[0])


def hair_weight(new_hair):
    """SegFormer가 decode_plain 그림에서 찾은 새 머리 (bool) → 0~1 가중치 (4px 넓힘, σ4 흐림)"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * HAIR_PAD + 1, 2 * HAIR_PAD + 1))
    m = cv2.dilate(np.asarray(new_hair, np.uint8), k).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), HAIR_BLUR)


def decode_hairstat(pipe, lat, stats, weight):
    """손님에게 돌려줄 그림: 새 머리는 자기 통계, 나머지는 원본 사진 통계로 디코딩 → (H, W, 3) uint8"""
    return _to_uint8(pipe, _decoder(pipe, lat, "region", stats, weight)[0])


# ------------------------------------------------------------ 확인용 (서빙에는 쓰지 않음)
def locked_dE(orig, out, mask):
    """잠긴 곳(mask 밖, 얼굴 포함) 색 차 ΔE76 평균. A100 기준(서비스본 V1 10k, 예시 8장 × 요청 9개 = 72장):
    제안 방식 0.73~2.16 (중앙 1.6). 3을 넘으면 잠금 · 디코딩이 제대로 붙지 않은 것이다.
    지금 방식(전체를 다시 그림)은 2.28~9.94 (중앙 5.0)였다"""
    lab = lambda a: cv2.cvtColor(np.asarray(a, np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) * [100 / 255, 1, 1]  # noqa: E731
    d = np.linalg.norm(lab(out) - lab(orig), axis=-1)
    return float(d[~np.asarray(mask, bool)].mean())
