"""태그(style·length·curl·color) → 글자(프롬프트) → Qwen 임베딩.

서버 안 JSON(PROMPTS_FILE)에 가능한 조합을 모두 적어 두면, 시작할 때 아래 순서로 준비한다.
  1) JSON을 읽어 조합마다 글자를 만든다 (선택 모드: template, 염색 모드: 컬러마다 dye_template)
     두 틀은 팀 LoRA를 학습한 글자와 한 글자도 다르면 안 된다 (A100 키트 vocab, HANDOVER_ml_server_v2plus.md 1-2·1-5)
  2) Qwen(텍스트 인코더)만 먼저 올려 모든 글자를 한 번에 인코딩한다
  3) 결과를 CPU RAM에 얼려 두고(fp16), Qwen은 내려서 VRAM·RAM을 돌려준다
  4) 그다음 그리기 모델을 올린다 (engine.py)
요청이 오면 조합으로 임베딩을 찾아 그리기 모델에 바로 넣으므로, 요청마다 Qwen을 돌리지 않는다.
"""

import gc
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("ml")

TAGS = ("style", "length", "curl", "color")
KINDS = {"style": "styles", "length": "lengths", "curl": "curls", "color": "colors"}  # 태그 → JSON의 카탈로그 목록
# 팀 LoRA를 학습한 틀 (JSON의 template이 없을 때). DB modelTag가 이미 'long hair', 'ash brown hair'처럼 hair까지 붙어 있어 그대로 넣는다
DEFAULT_TEMPLATE = ("Give this person this hairstyle: {style}, {length}, {curl}, {color}. "
                    "Keep the face, clothes and background unchanged.")
# 염색 모드 글자 (JSON의 dye_template이 없을 때). {c} = 컬러 modelTag에서 끝의 " hair"를 뗀 것 (예: ash beige)
DEFAULT_DYE_TEMPLATE = "Change this person's hair color to {c}. Keep the hairstyle, face, clothes and background unchanged."
DYE = "dye"  # 염색 글자의 찾기 열쇠 맨 앞 (조합 열쇠와 겹치지 않게)
# diffusers Flux2KleinPipeline의 text_encoder_out_layers 기본값. 이 층들의 출력을 이어 붙여 임베딩을 만든다
TEXT_LAYERS = (9, 18, 27)
GiB = 1024**3


class PromptError(ValueError):
    """JSON 형식이 틀렸을 때"""


@dataclass(frozen=True)
class Prompt:
    key: tuple[str, ...]  # 찾기용 (앞뒤 공백 제거·연속 공백 하나로·대소문자 무시). 조합은 태그 4개, 염색은 ("dye", 컬러)
    tags: dict[str, str]  # JSON에 적힌 그대로
    text: str             # Qwen에 넣을 글자


def _norm(value) -> str:
    return " ".join(str(value).split()).casefold()


def make_key(tags: dict) -> tuple[str, str, str, str]:
    return tuple(_norm(tags[t]) for t in TAGS)


def dye_key(color: str) -> tuple[str, str]:
    return DYE, _norm(color)


def dye_name(model_tag: str) -> str:
    """염색 글자의 {c}: 컬러 modelTag에서 끝의 " hair"를 뗀 것 (black hair → black). 학습 키트와 같은 규칙"""
    return str(model_tag).strip().removesuffix(" hair")


def render(tags: dict, template: str = DEFAULT_TEMPLATE) -> str:
    return template.format(**{t: str(tags[t]).strip() for t in TAGS})


@dataclass
class Catalog:
    """BE DB 카탈로그 (id·이름·modelTag·hexCode). Swagger 목록, 오류 안내, HairFastGAN 참고 사진 찾기에 쓴다"""

    styles: list[dict]
    lengths: list[dict]
    curls: list[dict]
    colors: list[dict]
    shapes: list[tuple[str, str, str]]  # 고를 수 있는 (스타일, 기장, 컬) modelTag

    def find(self, tag: str, value: str) -> dict | None:
        key = " ".join(str(value).split()).casefold()
        return next((r for r in getattr(self, KINDS[tag]) if " ".join(r["modelTag"].split()).casefold() == key), None)

    def values(self, tag: str) -> list[str]:
        return [r["modelTag"] for r in getattr(self, KINDS[tag])]

    def label(self, tag: str, value: str) -> str:
        row = self.find(tag, value)
        return f"{value} ({row['name']})" if row and row.get("name") else value


def load_catalog(path: Path) -> Catalog:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Catalog(*(data.get(KINDS[t], []) for t in TAGS), [tuple(s) for s in data.get("shapes", [])])


def load_prompts(path: Path) -> list[Prompt]:
    """조합 JSON을 읽는다. 형식은 data/prompts.json 과 README 4장 참고.

    조합은 combos(조합을 하나씩 적은 목록) 또는 shapes × colors(DB 카탈로그 형식)로 적는다.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise PromptError(f"{path}: JSON 형식 오류 ({e})") from e
    template = data.get("template", DEFAULT_TEMPLATE)
    combos = data.get("combos")
    if combos is None and data.get("shapes") and data.get("colors"):
        combos = [{"style": s, "length": ln, "curl": c, "color": col["modelTag"]}
                  for s, ln, c in data["shapes"] for col in data["colors"]]
    if not isinstance(combos, list) or not combos:
        raise PromptError(f"{path}: 'combos' 또는 'shapes'·'colors' 목록이 비어 있습니다")

    prompts, seen = [], {}
    for n, combo in enumerate(combos, 1):
        if not isinstance(combo, dict):
            raise PromptError(f"{path}: combos {n}번째가 객체가 아닙니다")
        missing = [t for t in TAGS if not str(combo.get(t) or "").strip()]
        if missing:
            raise PromptError(f"{path}: combos {n}번째에 {', '.join(missing)} 값이 없습니다")
        tags = {t: str(combo[t]).strip() for t in TAGS}
        key = make_key(tags)
        if key in seen:
            log.warning("조합이 두 번 있어서 %d번째는 건너뜀: %s (처음은 %d번째)", n, tags, seen[key])
            continue
        seen[key] = n
        text = str(combo.get("prompt") or "").strip() or render(tags, template)
        prompts.append(Prompt(key, tags, text))
    return prompts


def load_dye_prompts(path: Path) -> list[Prompt]:
    """염색 모드 글자: 카탈로그 컬러마다 dye_template (JSON에 없으면 DEFAULT_DYE_TEMPLATE). 컬러 목록이 없으면 빈 목록"""
    data = json.loads(path.read_text(encoding="utf-8"))
    template = data.get("dye_template", DEFAULT_DYE_TEMPLATE)
    prompts, seen = [], set()
    for col in data.get("colors", []):
        tag = str(col.get("modelTag") or "").strip()
        if not tag or dye_key(tag) in seen:
            continue
        seen.add(dye_key(tag))
        prompts.append(Prompt(dye_key(tag), {"color": tag}, template.format(c=dye_name(tag))))
    return prompts


class PromptBank:
    """조합·염색 컬러 → 글자와 미리 인코딩한 임베딩.

    embeds: (글자 수 + 1, 토큰 수, 차원) fp16 CPU 텐서. 0번은 빈 글자(CFG의 negative), i번 글자는 i + 1번.
    글자는 선택 모드 조합(find)과 염색 모드 컬러(find_dye)를 한 목록에 둔다.
    """

    def __init__(self, prompts: list[Prompt], embeds=None, source: str = "none"):
        self.prompts = prompts
        self.embeds = embeds
        self.source = source  # none | encoded | cache
        self._index = {p.key: i for i, p in enumerate(prompts)}

    def __len__(self) -> int:
        return len(self.prompts)

    def find(self, tags: dict) -> int | None:
        return self._index.get(make_key(tags))

    def find_dye(self, color: str) -> int | None:
        return self._index.get(dye_key(color))

    def prompt_embeds(self, i: int):
        return self.embeds[i + 1 : i + 2]

    def negative_embeds(self):
        return self.embeds[0:1]

    @property
    def nbytes(self) -> int:
        return 0 if self.embeds is None else self.embeds.numel() * self.embeds.element_size()


# ---------------------------------------------------------------- Qwen 인코딩

def _mem_available() -> int | None:
    """리눅스의 사용 가능 RAM(바이트). 다른 OS면 None"""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def embed_dim(model_dir: Path) -> int:
    config = json.loads((model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
    return config["hidden_size"] * len(TEXT_LAYERS)


def _tokenize(tokenizer, texts: list[str], max_tokens: int):
    """diffusers Flux2KleinPipeline._get_qwen3_prompt_embeds 와 같은 방식 (채팅 형식 + 최대 길이까지 채움)"""
    import torch

    ids, masks = [], []
    for text in texts:
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if len(tokenizer(chat)["input_ids"]) > max_tokens:
            log.warning("글자가 %d 토큰을 넘어 잘립니다: %s", max_tokens, text[:80])
        enc = tokenizer(chat, return_tensors="pt", padding="max_length", truncation=True, max_length=max_tokens)
        ids.append(enc["input_ids"])
        masks.append(enc["attention_mask"])
    return torch.cat(ids), torch.cat(masks)


def encode_texts(model_dir: Path, texts: list[str], max_tokens: int, compute_dtype: str, batch: int):
    """Qwen3를 올려 texts를 인코딩하고, 결과를 CPU RAM(fp16)에 둔 뒤 Qwen을 내린다.

    Qwen3-8B fp16(16.4GB)은 T4(16GB)에 다 들어가지 않는다. 들어가는 층까지만 GPU에 두고 나머지는 CPU RAM에 둔 채
    배치마다 GPU로 옮겨 계산한다 (accelerate device_map). 가중치를 줄이지 않아 정확하고, 시작할 때 한 번만 하므로 느려도 된다.
    """
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    dtype = getattr(torch, compute_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    kwargs = {"dtype": dtype}
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        ram = _mem_available() or 64 * GiB
        # 활성값과 hidden_states용으로 VRAM 2.5GB를 남기고, 나머지 층은 CPU RAM에 둔다
        kwargs.update(device_map="auto", max_memory={0: max(free - int(2.5 * GiB), 0), "cpu": int(ram * 0.8)})
        device = "cuda:0"
    else:
        device = "cpu"
    model = Qwen3ForCausalLM.from_pretrained(model_dir / "text_encoder", **kwargs).eval()
    try:
        out = None
        every = max(1, -(-len(texts) // batch) // 10)  # 진행 상황은 10번쯤만 남긴다
        for start in range(0, len(texts), batch):
            chunk = texts[start : start + batch]
            ids, mask = _tokenize(tokenizer, chunk, max_tokens)
            with torch.inference_mode():
                # lm_head(어휘 15만 개)는 필요 없어서 본체만 부른다. hidden_states는 CausalLM과 같다
                hidden = model.model(
                    input_ids=ids.to(device), attention_mask=mask.to(device), output_hidden_states=True, use_cache=False
                ).hidden_states
                x = torch.stack([hidden[k] for k in TEXT_LAYERS], dim=1)  # (B, 층 3, 토큰, H)
                x = x.permute(0, 2, 1, 3).reshape(len(chunk), max_tokens, -1)
                if not torch.isfinite(x).all():
                    raise FloatingPointError(
                        f"Qwen {compute_dtype} 계산에서 숫자가 넘쳤습니다 (inf/NaN). "
                        "TEXT_COMPUTE_DTYPE=float32 로 바꿔 보세요 (RAM이 2배 필요)"
                    )
                if out is None:
                    out = torch.empty((len(texts), max_tokens, x.shape[-1]), dtype=torch.float16)
                out[start : start + len(chunk)] = x.to("cpu", torch.float16)
            if (start // batch) % every == 0 or start + batch >= len(texts):
                log.info("Qwen 인코딩 %d/%d", min(start + batch, len(texts)), len(texts))
        return out
    finally:
        # Qwen을 내려 VRAM과 RAM을 그리기 모델에 돌려준다
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- 디스크 캐시 (선택)

def _cache_file(cache_dir: Path, model_dir: Path, texts: list[str], max_tokens: int, compute_dtype: str) -> Path:
    """글자·설정·인코더가 같으면 같은 이름. 하나라도 바뀌면 새로 인코딩한다"""
    te_dir = model_dir / "text_encoder"
    finger = {
        "texts": texts,
        "max_tokens": max_tokens,
        "layers": TEXT_LAYERS,
        "dtype": compute_dtype,
        "encoder": (te_dir / "config.json").read_text(encoding="utf-8"),
        "weights": [(p.name, p.stat().st_size) for p in sorted(te_dir.glob("*.safetensors"))],
    }
    digest = hashlib.sha256(json.dumps(finger, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    return cache_dir / f"prompt-embeds-{digest}.safetensors"


def _load_cache(path: Path, count: int, max_tokens: int, dim: int):
    import torch
    from safetensors import safe_open

    out = torch.empty((count, max_tokens, dim), dtype=torch.float16)
    with safe_open(str(path), framework="pt") as f:
        if len(f.keys()) != count:
            return None
        for i in range(count):  # 한 줄씩 읽어 RAM을 두 배로 쓰지 않는다
            out[i] = f.get_tensor(str(i))
    return out


def _save_cache(path: Path, embeds) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({str(i): embeds[i] for i in range(embeds.shape[0])}, str(tmp))
    os.replace(tmp, path)
    for old in path.parent.glob("prompt-embeds-*.safetensors"):  # 예전 조합의 캐시는 지운다
        if old != path:
            old.unlink(missing_ok=True)


def build_bank(prompts: list[Prompt], model_dir: Path, max_tokens: int, compute_dtype: str, batch: int,
               cache_dir: Path | None, ram_reserve: int) -> PromptBank:
    """조합 전체의 임베딩을 RAM에 준비한다. ram_reserve: 이후 그리기 모델을 올릴 때 필요한 RAM(바이트)"""
    texts = [""] + [p.text for p in prompts]  # 0번 = 빈 글자 (CFG를 쓰는 base 모델용)
    dim = embed_dim(model_dir)
    need = len(texts) * max_tokens * dim * 2
    avail = _mem_available()
    log.info("글자 %d개(조합·염색) × %d토큰 × %d차원 fp16 = RAM %.1fGB", len(prompts), max_tokens, dim, need / GiB)
    if avail is not None and need + ram_reserve > avail:
        raise MemoryError(
            f"임베딩 {need / GiB:.1f}GB + 그리기 모델 적재 {ram_reserve / GiB:.1f}GB가 사용 가능 RAM "
            f"{avail / GiB:.1f}GB보다 큽니다. 더 큰 VM을 쓰거나 조합 수·PROMPT_MAX_TOKENS를 줄이세요"
        )

    cache = _cache_file(cache_dir, model_dir, texts, max_tokens, compute_dtype) if cache_dir else None
    if cache and cache.exists():
        embeds = _load_cache(cache, len(texts), max_tokens, dim)
        if embeds is not None:
            log.info("임베딩 캐시를 읽었습니다 (Qwen 건너뜀): %s", cache)
            return PromptBank(prompts, embeds, "cache")

    embeds = encode_texts(model_dir, texts, max_tokens, compute_dtype, batch)
    if cache:
        try:
            _save_cache(cache, embeds)
            log.info("임베딩 캐시를 저장했습니다: %s", cache)
        except OSError as e:  # 캐시는 선택 사항이라 실패해도 계속한다
            log.warning("임베딩 캐시 저장 실패: %s", e)
    return PromptBank(prompts, embeds, "encoded")
