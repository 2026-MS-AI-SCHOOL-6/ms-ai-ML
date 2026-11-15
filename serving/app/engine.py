"""모델 적재 순서와 요청 처리.

적재 (서버가 뜬 뒤 백그라운드 스레드에서. 그동안 /health 와 /v1/infer 는 바로 응답한다)
  1) 조합 JSON 읽기 (data/prompts.json: BE DB 카탈로그)
  2) 그리기 모델 (PAINT_ENGINE)
     klein:    Qwen으로 모든 조합의 글자를 인코딩 → RAM에 얼려 두고 Qwen 내리기 → klein 올리기 (fp8 저장 + fp16 계산)
     hairfast: HairFastGAN 올리기 (LoRA가 나오기 전까지 임시. 참고 사진 기반)
     stub:     모델 없음
  3) 경계 모델 올리기 (SEG_DEVICE: auto면 GPU가 있을 때 GPU, 없으면 CPU)

요청 (/v1/transform, 시험 묶음 /v1/test/styles·colors). 사진은 main.py가 FE 모양(512×512 JPEG)으로 맞춰서 넘긴다
  사진 → 작업 크기로 → 머리카락 찾기(SegFormer) → 넓혀서 지우기 → 그리기 → 원본과 섞기 → 원래 크기로
  섞기: klein은 PASTE_BACK=1일 때 바뀐 곳만 원본에 붙인다. HairFastGAN은 스스로 섞는다 (HAIRFAST_PASTE, app/hairfast.py)
  GPU는 한 번에 한 요청만 쓴다 (lock). BE 워커도 기본 1건씩 보낸다.
  같은 사진이 다시 오면(반복 시험, 전체 조합) 머리카락 찾기 결과를 다시 쓴다 (마지막 사진 하나만 기억).
"""

import hashlib
import importlib
import logging
import threading
import time
from dataclasses import dataclass

from PIL import Image

from .config import Settings
from .hair_ops import dilate, paste_back, remove_hair, scaled_px, work_size
from .painter import KleinPainter, PaintError, PaintJob, PaintOutput, StubPainter, load_ram_bytes
from .prompts import Catalog, PromptBank, build_bank, load_catalog, load_prompts, render
from .segmenter import HairSegmenter, Masks, NoSegmenter

log = logging.getLogger("ml")

__all__ = ["Engine", "NotReady", "UnknownCombo", "PaintError", "Stages"]
ENGINES = ("stub", "klein", "hairfast")


class NotReady(RuntimeError):
    pass


class UnknownCombo(LookupError):
    pass


@dataclass
class Stages:
    """요청 하나의 단계별 결과 (시험 경로가 한 장으로 그린다)"""

    work: Image.Image      # 작업 크기 사진
    masks: Masks           # 경계 모델 결과
    hairless: Image.Image  # 머리를 지운 사진
    out: PaintOutput       # 그리기 모델 결과
    final: Image.Image     # 바뀐 곳만 붙인 최종 결과 (작업 크기)
    prompt: str
    seg_ms: int
    paint_ms: int


def pick_engine(s: Settings) -> str:
    """PAINT_ENGINE → 쓸 그리기 모델. 서버 설정 두 벌이 이 값으로 갈린다 (server_v1.env: hairfast, server_v2.env: klein).
    고른 모델에 필요한 경로가 비었거나 없으면 바로 알린다 (적재 실패 이유가 /health의 error에 나온다)"""
    engine = s.paint_engine
    if engine == "auto":
        engine = "klein" if s.paint_model else "hairfast" if s.hairfast_dir else "stub"
    if engine not in ENGINES:
        raise ValueError(f"PAINT_ENGINE은 auto | {' | '.join(ENGINES)} 중 하나여야 합니다 (지금 값: {engine})")
    paths = {  # (키, 값, 꼭 있어야 하는지)
        "klein": [("PAINT_MODEL", s.paint_model, True), ("PAINT_TRANSFORMER", s.paint_transformer, False),
                  ("PAINT_LORA", s.paint_lora, False)],
        "hairfast": [("HAIRFAST_DIR", s.hairfast_dir, True)],
    }.get(engine, [])
    for key, path, required in paths:
        if path is None and required:
            raise ValueError(f"PAINT_ENGINE={engine}인데 {key} 값이 비어 있습니다")
        if path is not None and not path.exists():
            raise FileNotFoundError(f"{key} 경로가 없습니다: {path}")
    return engine


class Engine:
    def __init__(self, settings: Settings):
        self.s = settings
        self.state = "loading"  # loading → ready | error
        self.stage = "시작 전"
        self.error: str | None = None
        self.seconds: dict[str, float] = {}
        self.bank = PromptBank([])
        self.catalog = Catalog([], [], [], [], [])
        self.painter = StubPainter()
        self.segmenter = NoSegmenter()
        self.lock = threading.Lock()
        self.torch = None  # 적재 스레드가 다 불러온 뒤에만 넣는다 (불러오는 중인 모듈을 다른 스레드가 쓰면 오류)
        self.work_max = settings.paint_size
        self._prep: tuple | None = None  # (사진 키, 경계 결과, 머리 지운 사진, 지운 곳): 같은 사진이 다시 오면 다시 쓴다
        self.batch: dict | None = None    # 전체 조합 시험 진행 상황 (/health에 보임)
        self.batch_lock = threading.Lock()  # 전체 조합 시험은 한 번에 하나만

    # ------------------------------------------------------------ 적재

    def start(self) -> None:
        threading.Thread(target=self._load, name="model-loader", daemon=True).start()

    def _step(self, stage: str, fn):
        self.stage = stage
        log.info("[적재] %s", stage)
        t0 = time.perf_counter()
        result = fn()
        self.seconds[stage] = round(time.perf_counter() - t0, 1)
        log.info("[적재] %s 끝 (%.1f초)", stage, self.seconds[stage])
        return result

    def _load(self) -> None:
        s = self.s
        try:
            engine = pick_engine(s)
            prompts = []
            if s.prompts_file and s.prompts_file.exists():
                prompts = self._step("조합 JSON 읽기", lambda: load_prompts(s.prompts_file))
                self.catalog = load_catalog(s.prompts_file)
            elif engine != "stub":
                raise FileNotFoundError(f"PROMPTS_FILE이 없습니다: {s.prompts_file}")

            if engine != "stub" or s.seg_checkpoint:
                self.torch = self._step("PyTorch 불러오기", lambda: importlib.import_module("torch"))

            if engine == "klein":
                if not s.paste_back:
                    log.warning("PASTE_BACK=0: klein이 다시 그린 사진 전체(얼굴·배경 포함)를 돌려줍니다. "
                                "바뀐 곳(지운 머리 ∪ 새 머리)만 원본에 붙이려면 PASTE_BACK=1")
                reserve = load_ram_bytes(s)
                self.bank = self._step("글자 인코딩 (Qwen → RAM, 끝나면 Qwen 내림)", lambda: build_bank(
                    prompts, s.paint_model, s.prompt_max_tokens, s.text_compute_dtype, s.text_batch,
                    s.embed_cache_dir, reserve))
                self.painter = self._step(f"그리기 모델 적재 (fp8 저장 + {s.paint_compute_dtype} 계산)",
                                          lambda: KleinPainter(s))
            else:
                self.bank = PromptBank(prompts)
                if engine == "hairfast":
                    from .hairfast import HairFastPainter

                    self.painter = self._step("그리기 모델 적재 (HairFastGAN, 임시)",
                                              lambda: HairFastPainter(s.hairfast_dir, self.catalog, s.hairfast_paste))
                    self.work_max = 1024  # 얼굴을 1024로 맞춰 그리므로 원본을 1024까지 살린다

            if s.seg_checkpoint:
                self.segmenter = self._step(f"경계 모델 적재 ({s.seg_device})", lambda: HairSegmenter(
                    s.seg_checkpoint, s.seg_device, s.seg_size, s.seg_tta))

            self.stage = "준비 완료"
            self.state = "ready"
            log.info("[적재] 준비 완료: 경계=%s, 그리기=%s, 조합 %d개",
                     self.segmenter.describe(), self.painter.describe(), len(self.bank))
        except Exception as e:
            log.exception("모델 적재 실패 (%s)", self.stage)
            self.error = f"{type(e).__name__}: {e}"
            self.state = "error"

    # ------------------------------------------------------------ 상태

    def health(self) -> dict:
        info = {
            "status": "ok",  # 서버는 떠 있음 (BE·FE·CI가 보는 값이라 바꾸지 않는다)
            "ready": self.state == "ready",
            "state": self.state,
            "stage": self.stage,
            "error": self.error,
            "segmenter": self.segmenter.describe(),
            "painter": self.painter.describe(),
            "prompts": {"count": len(self.bank), "source": self.bank.source, "ram_mb": self.bank.nbytes // 2**20},
            "load_seconds": self.seconds,
        }
        if self.batch is not None:  # 시험 묶음이 도는 중 (/v1/test/styles·colors)
            info["batch"] = dict(self.batch)
        torch = self.torch  # 스텁 모드에서는 torch를 불러오지 않는다
        try:
            if torch is not None and torch.cuda.is_available():
                info["gpu"] = {
                    "name": torch.cuda.get_device_name(0),
                    "allocated_mb": torch.cuda.memory_allocated() // 2**20,
                    "reserved_mb": torch.cuda.memory_reserved() // 2**20,
                    "total_mb": torch.cuda.get_device_properties(0).total_memory // 2**20,
                }
        except Exception as e:  # 헬스체크는 GPU 조회 때문에 실패하지 않게 한다
            info["gpu"] = {"error": f"{type(e).__name__}: {e}"}
        return info

    def models_header(self) -> str:
        return f"seg={self.segmenter.name}@{self.segmenter.device}; paint={self.painter.name}"

    def shape_key(self, style: dict, length: dict, curl: dict):
        """결과가 같은 스타일·기장·컬을 묶는 열쇠. HairFastGAN은 쓰는 모양 참고 사진 파일 (기장·컬별 사진이 없으면
        스타일 카드 하나라 기장·컬이 달라도 결과가 같다). klein·스텁은 조합마다 다르다"""
        fn = getattr(self.painter, "shape_key", None)
        key = fn(style["id"], length["id"], curl["id"]) if fn else None
        return key or (style["id"], length["id"], curl["id"])

    # ------------------------------------------------------------ 요청

    def _check(self, tags: dict) -> int | None:
        if self.state == "error":
            raise NotReady(f"모델을 불러오지 못했습니다: {self.error}")
        if self.state != "ready":
            raise NotReady(f"모델을 불러오는 중입니다 ({self.stage}). 잠시 후 다시 시도해 주세요")
        i = self.bank.find(tags)
        needs_list = not isinstance(self.painter, StubPainter)
        if i is None and (needs_list or len(self.bank)):  # 조합 목록이 있으면 목록에 있는 것만 받는다
            raise UnknownCombo(self._unknown_message(tags))
        return i

    def _unknown_message(self, tags: dict) -> str:
        text = "등록되지 않은 조합입니다 (PROMPTS_FILE에 없음): " + ", ".join(f"{k}={v}" for k, v in tags.items())
        cat = self.catalog
        bad = [t for t in ("style", "length", "curl", "color") if cat.values(t) and cat.find(t, tags[t]) is None]
        if bad:
            return text + f". 목록에 없는 값: {', '.join(bad)}"
        style = cat.find("style", tags["style"])
        if style:  # 스타일은 맞는데 기장·컬 조합이 없을 때: 고를 수 있는 것을 알려 준다
            options = [f"{ln} + {c}" for s_, ln, c in cat.shapes if s_ == style["modelTag"]]
            if options:
                text += f". {style['modelTag']}에서 고를 수 있는 기장 + 컬: {' / '.join(options)}"
        return text

    def _run(self, image: Image.Image, tags: dict) -> Stages:
        s = self.s
        i = self._check(tags)
        prompt = self.bank.prompts[i].text if i is not None else render(tags)
        real_klein = isinstance(self.painter, KleinPainter)

        src = image.convert("RGB")
        size = work_size(*src.size, self.work_max)
        work = src if size == src.size else src.resize(size, Image.LANCZOS)

        # 같은 사진인지: 작업 크기 픽셀의 해시 (512×512면 1ms 안팎)
        key = hashlib.blake2b(work.tobytes(), digest_size=16, person=str(work.size).encode()[:16]).digest()

        with self.lock:
            try:
                t0 = time.perf_counter()
                if self._prep is not None and self._prep[0] == key:
                    _, masks, hairless, removed = self._prep
                else:
                    masks = self.segmenter.predict(work)
                    hairless, removed = remove_hair(work, masks.hair, s.hair_dilate_px, s.hair_fill)
                    self._prep = (key, masks, hairless, removed)
                t1 = time.perf_counter()
                job = PaintJob(work=work, hairless=hairless, hair=masks.hair, face=masks.face, tags=tags, prompt=prompt,
                               embeds=self.bank.prompt_embeds(i) if real_klein else None,
                               negative=self.bank.negative_embeds() if real_klein else None,
                               work_key=key)
                out = self.painter.run(job, self.segmenter)
                final = out.image
                if not out.pasted and s.paste_back and isinstance(self.segmenter, HairSegmenter):
                    # 바뀐 곳 = 지운 머리 ∪ 새로 그린 머리. 그 밖(얼굴·배경)은 원본 픽셀을 쓴다
                    changed = dilate(removed | self.segmenter.predict(final).hair, scaled_px(4, work))
                    final = paste_back(work, final, changed, feather_px=scaled_px(3, work))
                t2 = time.perf_counter()
            except Exception as e:
                torch = self.torch
                if torch is not None and isinstance(e, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                    raise PaintError("VRAM이 부족합니다. PAINT_SIZE를 줄이거나 SEG_DEVICE=cpu로 바꿔 보세요") from e
                raise
        return Stages(work, masks, hairless, out, final, prompt,
                      seg_ms=round((t1 - t0) * 1000), paint_ms=round((t2 - t1) * 1000))

    def transform(self, image: Image.Image, tags: dict) -> tuple[Image.Image, dict]:
        """BE가 부르는 경로: 받은 사진과 같은 크기의 결과"""
        st = self._run(image, tags)
        out = st.final if st.final.size == image.size else st.final.resize(image.size, Image.LANCZOS)
        return out, {"seg_ms": st.seg_ms, "paint_ms": st.paint_ms, "prompt": st.prompt}

    def transform_stages(self, image: Image.Image, tags: dict) -> Stages:
        """시험 묶음: 단계별 결과를 모두 돌려준다 (표 맨 위의 보낸 사진·경계 추출)"""
        return self._run(image, tags)
