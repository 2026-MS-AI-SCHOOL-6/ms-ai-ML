"""모델 불러오기 · LoRA · 사진 압축(VAE) · 미리 계산한 지시문 값 (1차 키트 p/a100_lora_kit/hairlora/model.py에서 가져옴)

학습 계산은 diffusers 공식 예제 train_dreambooth_lora_flux2_klein_img2img.py(0.42.1)와 같다:
  사진 → VAE(mode) → patchify → VAE 배치 정규화 값으로 정규화 → 조각으로 펴기(pack)
  참고 사진(입력 사진)도 같은 방법으로 펴서 그릴 조각 뒤에 붙이고, 위치 번호는 _prepare_image_ids로 따로 준다
  잡음 비율 σ: 고르게 뽑음(weighting "none"), x_t = (1-σ)·x0 + σ·잡음, 정답 = 잡음 - x0
  손실 = 칸마다 가중치를 곱한 제곱 오차 (이 키트에서 바꾼 것. hairlora/train.py)
"""
import json
from pathlib import Path

import torch

# LoRA를 붙일 층 (정규식 전체 일치). all_block_linears: 블록 안의 선형층 전부 (1차와 같은 구성, 4B에서 값 1.9억 개 · 385MB)
LORA_TARGETS = {
    "all_block_linears": (r"(transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
                          r"|ff\.(linear_in|linear_out)|ff_context\.(linear_in|linear_out))"
                          r"|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out))"),
    "attn": r"(transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0)|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out))",
}


def load_transformer(path, dtype):
    from diffusers import Flux2Transformer2DModel

    return Flux2Transformer2DModel.from_pretrained(path, subfolder="transformer", dtype=dtype)


def load_vae(path, dtype):
    from diffusers import AutoencoderKLFlux2

    vae = AutoencoderKLFlux2.from_pretrained(path, subfolder="vae", dtype=dtype)
    vae.requires_grad_(False)
    return vae.eval()


class LatentCodec:
    """사진 (B, 3, H, W) uint8 → 학습에 쓰는 값 (B, 128, H/16, W/16). 칸 (i, j) = 사진의 [16i:16i+16, 16j:16j+16]"""

    def __init__(self, vae, device, dtype):
        self.vae, self.device, self.dtype = vae, device, dtype
        self.mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, torch.float32)
        self.std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1).float() + vae.config.batch_norm_eps).to(device)

    @torch.no_grad()
    def encode(self, pix_u8):
        from diffusers import Flux2KleinPipeline

        x = pix_u8.to(self.device, non_blocking=True).to(self.vae.dtype) / 127.5 - 1.0
        z = self.vae.encode(x).latent_dist.mode()
        z = Flux2KleinPipeline._patchify_latents(z)
        return ((z.float() - self.mean) / self.std).to(self.dtype)


def add_lora(transformer, rank, alpha, dropout=0.0, targets="all_block_linears"):
    from diffusers.training_utils import cast_training_params
    from peft import LoraConfig

    pattern = LORA_TARGETS.get(targets, targets)
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, init_lora_weights="gaussian", target_modules=pattern))
    cast_training_params(transformer, dtype=torch.float32)        # 배우는 값(LoRA)만 fp32
    params = [p for p in transformer.parameters() if p.requires_grad]
    n_layers = sum(1 for _, m in transformer.named_modules() if isinstance(getattr(m, "lora_A", None), torch.nn.ModuleDict))
    n = sum(p.numel() for p in params)
    return params, {"rank": rank, "alpha": alpha, "targets": targets, "layers": n_layers, "params_M": round(n / 1e6, 1), "MB_fp16": round(n * 2 / 1e6)}


def save_lora(transformer, out_dir, dtype=torch.float16):
    """diffusers 형식 (pytorch_lora_weights.safetensors). 서비스: pipe.load_lora_weights(out_dir)
    LoRA 설정(rank · alpha · 층)을 파일 안에 함께 적는다. 적지 않으면 불러올 때 alpha를 rank로 보아 2배 세기로 붙는다"""
    from diffusers import Flux2KleinPipeline
    from peft.utils import get_peft_model_state_dict

    sd = {k: v.detach().to("cpu", dtype).contiguous() for k, v in get_peft_model_state_dict(transformer).items()}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Flux2KleinPipeline.save_lora_weights(str(out_dir), transformer_lora_layers=sd,
                                         transformer_lora_adapter_metadata=transformer.peft_config["default"].to_dict())


def check_lora_scale(pipe, adapter, rank, alpha):
    """불러온 LoRA의 세기(alpha/rank)가 학습 때와 같은지. 설정을 안 적은 옛 파일이면 세기를 맞춰 준다 → (r, alpha, 보정 배율)"""
    pc = pipe.transformer.peft_config[adapter]
    r, a = int(pc.r), float(pc.lora_alpha)
    fix = (alpha / rank) / (a / r)
    if abs(fix - 1.0) > 1e-6:
        pipe.set_adapters([adapter], adapter_weights=[fix])
    return r, a, round(fix, 4)


class EmbedStore:
    """지시문 키 → 글 인코더(Qwen3-4B) 출력 (512, 7680). safetensors 조각 파일 여러 개 + index.json (키 → 파일 · 지시문)"""

    def __init__(self, folder, shard_size=128):
        self.dir = Path(folder)
        self.shard_size = shard_size
        f = self.dir / "index.json"
        self.index = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"entries": {}}
        self._open = {}

    def __contains__(self, key):
        return key in self.index["entries"]

    def keys(self):
        return set(self.index["entries"])

    def get(self, key):
        from safetensors import safe_open

        e = self.index["entries"][key]
        if e["file"] not in self._open:
            self._open[e["file"]] = safe_open(str(self.dir / e["file"]), framework="pt", device="cpu")
        return self._open[e["file"]].get_tensor(key)

    def add(self, items, meta=None):
        """items: [(키, 지시문, 텐서(512, D))]. 새 조각 파일로 쓴다"""
        from safetensors.torch import save_file

        self.dir.mkdir(parents=True, exist_ok=True)
        n0 = len({e["file"] for e in self.index["entries"].values()})
        for s in range(0, len(items), self.shard_size):
            chunk = items[s:s + self.shard_size]
            name = f"embeds-{n0 + s // self.shard_size:05d}.safetensors"
            save_file({k: t.contiguous() for k, _, t in chunk}, str(self.dir / name))
            for k, p, t in chunk:
                self.index["entries"][k] = {"file": name, "prompt": p, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}
        if meta:
            self.index.setdefault("meta", {}).update(meta)
        tmp = self.dir / "index.json.tmp"
        tmp.write_text(json.dumps(self.index, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.dir / "index.json")

    def bytes(self):
        return sum((self.dir / f).stat().st_size for f in {e["file"] for e in self.index["entries"].values()})


@torch.no_grad()
def encode_prompts(model_path, prompts, dtype, max_len=512, batch=16, device="cuda"):
    """지시문 목록 → 글 인코더 출력 (B, 512, D)을 batch개씩 내준다"""
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(model_path, transformer=None, vae=None, dtype=dtype)
    pipe.text_encoder.to(device)
    for s in range(0, len(prompts), batch):
        chunk = prompts[s:s + batch]
        pe, _ = pipe.encode_prompt(prompt=chunk, device=device, max_sequence_length=max_len)
        yield chunk, pe.to("cpu")
    del pipe
    torch.cuda.empty_cache()


def load_render_pipe(model_path, dtype, lora_dir=None, rank=None, alpha=None):
    """증류판(4단계) 그리기 파이프라인. 글 인코더는 올리지 않는다(지시문 값은 미리 계산). lora_dir가 있으면 LoRA를 붙인다"""
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(model_path, text_encoder=None, tokenizer=None, dtype=dtype)
    info = None
    if lora_dir:
        pipe.load_lora_weights(str(lora_dir), adapter_name="hair")
        r, a, fix = check_lora_scale(pipe, "hair", rank, alpha)
        info = {"rank": r, "alpha": a, "scale_fix": fix}
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe, info
