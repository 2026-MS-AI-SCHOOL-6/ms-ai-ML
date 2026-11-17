"""추론 서버 설정. 모든 값은 환경 변수에서 읽는다.

  내 PC: serving/local.env (깃에 안 올라감, PORT=8001)
  서버:  serving/server_v1.env(HairFastGAN) 또는 server_v2.env(klein) 내용을 레포 Secret ML_ENV에 넣으면
         배포가 docker --env-file로 넣는다 (PORT=8000). 두 파일은 PAINT_ENGINE으로 갈린다.
         Secret에 넣은 값의 기록으로 내 PC에만 둔다 (서버 앱은 이 파일들을 읽지 않음)

모델 경로를 비워 두면 그 단계는 스텁으로 동작한다. 그래서 가중치가 없는 CI나 GPU가 없는 PC에서도 서버가 뜬다.
키 이름과 설명은 .env.sample 에 같은 순서로 정리해 두었다.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# serving/ 폴더. local.env와 상대 경로는 여기를 기준으로 푼다 (어느 폴더에서 실행해도 같다)
SERVING_DIR = Path(__file__).resolve().parent.parent

# 내 PC에서는 serving/local.env 를 읽는다. 이미 있는 환경 변수(서버의 docker --env-file)가 우선이다
_LOCAL_ENV = SERVING_DIR / "local.env"
load_dotenv(_LOCAL_ENV if _LOCAL_ENV.exists() else SERVING_DIR / ".env")


def _text(name: str, default: str = "") -> str:
    """비어 있으면(예: env 파일의 'PAINT_ENGINE=') 기본값"""
    return os.environ.get(name, "").strip() or default


def _int(name: str, default: int) -> int:
    value = _text(name)
    return int(value) if value else default


def _float(name: str, default: float) -> float:
    value = _text(name)
    return float(value) if value else default


def _flag(name: str, default: bool) -> bool:
    value = _text(name).lower()
    return default if not value else value in ("1", "true", "yes", "on")


def _path(name: str, default: str = "") -> Path | None:
    value = _text(name, default)
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (SERVING_DIR / path).resolve()


def _color(name: str, default: str) -> tuple[int, int, int]:
    parts = [int(p) for p in _text(name, default).split(",")]
    if len(parts) != 3 or not all(0 <= p <= 255 for p in parts):
        raise ValueError(f"{name}는 'R,G,B' 형식이어야 합니다 (예: 127,127,127)")
    return parts[0], parts[1], parts[2]


@dataclass(frozen=True)
class Settings:
    # 0. 주소 (python -m app 이 쓴다. BE의 PORT와 같은 방식)
    host: str                     # 기본 127.0.0.1 (내 PC만). Docker 이미지는 0.0.0.0
    port: int                     # 기본 8000 (서버). 내 PC는 local.env의 8001 (8000은 SSH 터널이 씀)

    # 1. 경계 모델 (머리카락 오려내기)
    seg_checkpoint: Path | None   # SegFormer-B5 가중치(.pt). 없으면 오려내기를 건너뛴다
    seg_device: str               # auto(CUDA가 있으면 GPU 상주, 없으면 CPU 상주) | cuda | cpu
    seg_size: int                 # 모델 입력 크기 (학습과 같은 512)
    seg_tta: bool                 # 좌우 뒤집기 TTA (README의 최종 설정)
    hair_dilate_px: int           # 지울 머리 영역을 넓히는 픽셀 (512 기준). klein 선택 모드는 쓰지 않음 (학습 규칙 app/service)
    hair_fill: tuple[int, int, int]  # 지운 자리를 채울 색. klein 선택 모드는 쓰지 않음 (학습 규칙의 회색 128)

    # 2. 그리기 모델: auto면 PAINT_MODEL이 있을 때 klein, HAIRFAST_DIR가 있을 때 hairfast, 둘 다 없으면 stub
    paint_engine: str             # auto | stub | klein | hairfast
    hairfast_dir: Path | None     # HairFastGAN 폴더 (tools/setup_hairfast.py가 만든 곳). hairfast면 그리기 모델,
                                  # klein이면 참고 사진 모드(/v1/reference)용으로만 함께 올린다
    hairfast_paste: str           # face(생성본 + 원본 얼굴) | hair(머리만 붙이기) | full(생성본 그대로). app/hairfast.py 맨 위

    # 2-1. FLUX.2 klein (v2는 4B 증류판. 임베딩 크기는 PAINT_MODEL 폴더의 text_encoder에서 읽는다)
    paint_model: Path | None      # diffusers 형식 폴더. 없으면 그리기를 스텁으로 한다
    paint_transformer: Path | None  # (선택) 따로 학습한 transformer 폴더·파일, fp8로 저장한 폴더
    paint_lora: Path | None       # (선택) LoRA 파일. 시작할 때 CPU에서 fp16 가중치에 합친다
    paint_lora_scale: float       # 1.0 (팀 LoRA는 파일 metadata의 r·alpha로 diffusers가 배율을 맞춘다)
    paint_storage_dtype: str      # transformer 저장 dtype: float16(기본, 4B) | float8_e4m3fn(9B 때 쓰던 fp8) | bfloat16 | float32
    paint_compute_dtype: str      # 계산 dtype (T4는 bf16이 없어서 float16). 저장과 다르면 층마다 올려 계산
    paint_steps: int
    paint_guidance: float
    paint_size: int               # 작업 해상도의 긴 변 상한 (16의 배수로 맞춘다)
    paint_seed: int               # klein 처음 요청의 씨앗. 같은 사진·조합이면 같은 결과. -1이면 매번 무작위 (재생성은 42 + retry)
    paste_back: bool              # 바뀐 곳만 원본에 붙이기 (Ref/inference.md 4장). v2는 0: klein이 그린 그림 그대로
    paint_inpaint: bool           # klein이 회색 자리(선택 모드에서 지우는 곳)를 8px 넓힌 곳만 다시 그리고 나머지는 원본대로 둔다
                                  # (인페인트 + 머리만 통계 디코딩, A100 인계 v4). 0이면 사진 전체를 다시 그린다 (v2 처음 방식)

    # 3. 태그 → 글자 → Qwen 임베딩
    prompts_file: Path | None     # 가능한 조합을 모두 적은 서버 안 JSON
    prompt_max_tokens: int        # 학습 때와 같아야 한다 (diffusers 기본 512)
    text_compute_dtype: str       # Qwen 계산 dtype
    text_batch: int               # Qwen 한 번에 인코딩할 글자 수
    embed_cache_dir: Path | None  # (선택) 인코딩 결과 파일 위치. 있으면 다음 시작 때 Qwen을 건너뛴다


def load_settings() -> Settings:
    return Settings(
        host=_text("HOST", "127.0.0.1"),
        port=_int("PORT", 8000),
        seg_checkpoint=_path("SEG_CHECKPOINT"),
        seg_device=_text("SEG_DEVICE", "auto").lower(),
        seg_size=_int("SEG_SIZE", 512),
        seg_tta=_flag("SEG_TTA", True),
        hair_dilate_px=_int("HAIR_DILATE_PX", 8),
        hair_fill=_color("HAIR_FILL", "127,127,127"),
        paint_engine=_text("PAINT_ENGINE", "auto").lower(),
        hairfast_dir=_path("HAIRFAST_DIR"),
        hairfast_paste=_text("HAIRFAST_PASTE", "face").lower(),
        paint_model=_path("PAINT_MODEL"),
        paint_transformer=_path("PAINT_TRANSFORMER"),
        paint_lora=_path("PAINT_LORA"),
        paint_lora_scale=_float("PAINT_LORA_SCALE", 1.0),
        paint_storage_dtype=_text("PAINT_STORAGE_DTYPE", "float16"),
        paint_compute_dtype=_text("PAINT_COMPUTE_DTYPE", "float16"),
        paint_steps=_int("PAINT_STEPS", 4),
        paint_guidance=_float("PAINT_GUIDANCE", 1.0),
        paint_size=_int("PAINT_SIZE", 512),
        paint_seed=_int("PAINT_SEED", 0),
        paste_back=_flag("PASTE_BACK", False),
        paint_inpaint=_flag("PAINT_INPAINT", False),
        prompts_file=_path("PROMPTS_FILE", "data/prompts.json"),
        prompt_max_tokens=_int("PROMPT_MAX_TOKENS", 512),
        text_compute_dtype=_text("TEXT_COMPUTE_DTYPE", "float16"),
        text_batch=_int("TEXT_BATCH", 4),
        embed_cache_dir=_path("EMBED_CACHE_DIR"),
    )
