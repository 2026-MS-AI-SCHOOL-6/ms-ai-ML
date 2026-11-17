"""모델 적재 순서와 요청 처리.

적재 (서버가 뜬 뒤 백그라운드 스레드에서. 그동안 /health 와 /v1/infer 는 바로 응답한다)
  1) 조합 JSON 읽기 (data/prompts.json: BE DB 카탈로그)
  2) 그리기 모델 (PAINT_ENGINE)
     klein:    Qwen으로 모든 조합·염색 글자를 인코딩 → RAM에 얼려 두고 Qwen 내리기 → klein 4B + 팀 LoRA 올리기
               (CPU에서 fp16에 LoRA를 합친 뒤 GPU로. PAINT_STORAGE_DTYPE 기본 fp16 저장 + fp16 계산)
               HAIRFAST_DIR가 있으면 참고 사진 모드용 HairFastGAN도 올린다 (server_v2.env)
               → GPU가 있으면 두 그리기 모델의 원본을 RAM에 두고 GPU에는 klein만 남긴다 (GPU 자리, app/gpu_slot.py)
     hairfast: HairFastGAN 올리기 (v1: 세 모드를 이것 하나로, server_v1.env)
     stub:     모델 없음 (세 모드 모두 스텁)
  3) 경계 모델 올리기 (SEG_DEVICE: auto면 GPU가 있을 때 GPU, 없으면 CPU)

요청. 사진은 main.py가 FE 모양(512×512 JPEG)으로 맞춰서 넘긴다
  선택(태그) 모드 (/v1/transform, /v1/transform/retry, 시험 묶음 /v1/test/styles·colors)
    사진 → 작업 크기로 → 머리카락·얼굴 찾기(SegFormer) → 지우기 → 그리기 → (섞기) → 원래 크기로
    지우기: klein은 학습과 같은 규칙 (app/service: (최장 길이 틀 ∪ 머리 15px) − 눈썹~턱 얼굴 → 회색 128, 얼굴을 못 찾으면 422).
            스텁은 머리를 HAIR_DILATE_PX 넓혀 HAIR_FILL로 칠한다 (HairFastGAN은 지운 사진을 쓰지 않는다)
    섞기: klein은 PASTE_BACK=1일 때만 바뀐 곳을 원본에 붙인다 (v2는 0: 그린 그림 그대로). HairFastGAN은 스스로 섞는다
  염색 모드 (/v1/dye, /v1/dye/retry): 사진 + 컬러 → 머리 모양은 그대로 두고 색만 바꾼다
    v1 HairFastGAN (손님 사진을 모양 참고, 칠한 손님 사진을 색 참고). v2 klein (원본 사진 그대로 + 염색 문장, 그린 그림 그대로)
  klein 인페인트 (PAINT_INPAINT=1): 선택·염색 모두 회색 자리(선택 모드에서 지우는 곳)를 8px 넓힌 곳만 다시 그리고 나머지는
    원본 사진대로 둔다 (KleinPainter._inpaint). 염색은 회색 자리를 만들려고 얼굴 경계도 쓰고, 얼굴을 못 찾으면 거절하지 않고
    사진 전체를 다시 그린다 (예전 방식). 응답 헤더 X-Inpaint에 다시 그린 곳의 비율 (사진 전체면 off)
  참고 사진 모드 (/v1/reference, /v1/reference/retry): 얼굴 사진 + 참고 헤어스타일 사진 + 컬러 (API의 straight면 참고 사진 색)
    참고 사진 → SegFormer로 머리·얼굴·턱 아래만 남기기(머리 위·옆 배경은 흰색) → HairFastGAN이 그 머리를 얼굴 사진에 옮김 → 원본과 섞기
  씨앗: 처음 요청(/v1/{연산})은 그리는 모델의 기본 씨앗 그대로 (HairFastGAN 3407, klein PAINT_SEED 기본 0, 스텁 0).
    재생성(/v1/{연산}/retry)은 42 + 재시도 횟수(retry, 없으면 0)라서 처음 요청과 그림이 다르다. 쓴 씨앗은 응답 헤더 X-Seed.
    klein은 씨앗마다 다른 그림, HairFastGAN은 머리결 정도만 다르다
  GPU는 한 번에 한 요청만 쓴다 (lock, 모든 모드가 같이 씀). BE 워커도 기본 1건씩 보낸다.
  GPU 자리 (v2): 그리기 직전에 그 모드의 모델이 GPU에 없으면 바꿔 올린다 (선택·염색 = klein, 참고 사진 = HairFastGAN).
    같은 모드가 이어지면 옮기지 않는다. 요청마다 GPU·RAM 사용량을 응답 헤더 X-Memory로 돌려준다 (tools/check_memory.py)
  같은 사진이 다시 오면(재생성, 반복 시험, 전체 조합) 머리카락 찾기 결과를 다시 쓴다 (사진·참고 사진 각각 마지막 하나만 기억).
"""

import hashlib
import importlib
import logging
import random
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .config import Settings
from .gpu_slot import GpuSlot, MiB, Parked, capture, rss_bytes
from .hair_ops import convex_fill, cutout, dilate, paste_back, remove_hair, scaled_px, work_size
from .painter import KleinPainter, PaintError, PaintJob, PaintOutput, StubPainter, load_ram_bytes
from .prompts import Catalog, PromptBank, build_bank, load_catalog, load_dye_prompts, load_prompts, render
from .segmenter import HairSegmenter, Masks, NoSegmenter

log = logging.getLogger("ml")

__all__ = ["Engine", "NotReady", "UnknownCombo", "PaintError", "Stages", "RefStages", "ModeOff", "BadPhoto"]
ENGINES = ("stub", "klein", "hairfast")
MODES = {"transform": "선택 모드", "dye": "염색 모드", "reference": "참고 사진 모드"}
RETRY_SEED = 42      # 재생성(/v1/{연산}/retry)의 씨앗 = 42 + 재시도 횟수. 처음 요청은 모델의 기본 씨앗 (Engine._seed)

MIN_HAIR = 0.01       # 머리카락이 사진의 1%보다 적으면 옮기거나 칠할 머리가 없다고 본다 (참고 사진, 염색 모드의 사진)
# 참고 사진 오려내기 (512 기준 px, 사진 크기에 맞춰 늘린다)
REF_MIN_FACE = 0.005  # 얼굴 경계가 이보다 적으면 오려내지 않는다 (얼굴까지 지우면 HairFastGAN이 머리 모양을 못 읽음)
REF_KEEP_PX = 10      # 머리를 이만큼 넓혀 남긴다 (경계 모델이 놓치는 머리 끝 가는 띠까지). 턱 아래도 이만큼 위부터 남긴다
REF_FEATHER_PX = 3    # 남긴 곳과 흰 바탕 사이를 이만큼 흐리게


class NotReady(RuntimeError):
    pass


class UnknownCombo(LookupError):
    pass


class ModeOff(RuntimeError):
    """이 서버 설정에서 쓸 수 없는 모드 (참고 사진·염색 모드인데 HairFastGAN이 없음 등) → 503"""


class BadPhoto(ValueError):
    """사진·참고 사진에서 머리카락을 찾지 못함 → 422"""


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
    seed: int = 0          # 쓴 씨앗 (처음 요청: 모델의 기본 씨앗, 재생성: 42 + 재시도 횟수)
    swap_ms: int = 0       # GPU 자리: 그리기 모델을 바꿔 올리는 데 쓴 시간 (안 옮겼으면 0)
    memory: dict = field(default_factory=dict)  # 그린 직후 메모리 (응답 헤더 X-Memory)


@dataclass
class RefStages:
    """참고 사진 요청 하나의 단계별 결과 (/v1/reference output=sheet가 한 장으로 그린다)"""

    work: Image.Image           # 얼굴 사진 (작업 크기)
    masks: Masks                # 얼굴 사진의 경계
    reference: Image.Image      # 참고 사진 (작업 크기)
    ref_masks: Masks            # 참고 사진의 경계
    reference_cut: Image.Image  # 모델에 넘긴 참고 사진 (머리·얼굴만 남긴 것, 오려내지 않았으면 참고 사진 그대로)
    out: PaintOutput            # 그리기 모델 결과
    final: Image.Image          # 최종 결과 (작업 크기)
    notes: list[str]            # 엔진이 남기는 알림 (오려내지 않은 이유 등)
    seg_ms: int
    paint_ms: int
    cut_applied: bool = False   # 참고 사진을 실제로 오려냈는지 (응답 헤더 X-Cutout)
    color: str = ""             # 고른 컬러 modelTag (비었으면 참고 사진 색 = API의 straight)
    seed: int = 0               # 쓴 씨앗 (처음 요청: 모델의 기본 씨앗, 재생성: 42 + 재시도 횟수)
    swap_ms: int = 0            # GPU 자리: 그리기 모델을 바꿔 올리는 데 쓴 시간 (안 옮겼으면 0)
    memory: dict = field(default_factory=dict)  # 그린 직후 메모리 (응답 헤더 X-Memory)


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


def head_region(hair, face):
    """머리 ∪ 얼굴 중 얼굴과 이어진 덩어리만 (8방향, 2px 틈은 이어진 것으로). 떨어진 잡음·옆 사람 머리를 뺀다.
    참고 사진 오려내기에서만 부른다 (경계 모델이 있는 이미지라 OpenCV가 있다)"""
    import cv2

    union = hair | face
    count, labels = cv2.connectedComponents(dilate(union, 2).astype(np.uint8), connectivity=8)
    if count <= 2:  # 덩어리가 하나뿐 (0은 바탕)
        return union
    overlap = np.bincount(labels[face].ravel(), minlength=count)
    overlap[0] = 0
    return union & (labels == int(overlap.argmax()))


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
        self.ref_painter = None  # 참고 사진 모드 (HairFastGAN). hairfast면 painter와 같은 것, klein이면 따로 올린 것
        self.ref_error: str | None = None  # klein과 함께 올리던 참고 사진 모델이 실패한 이유 (태그 모드는 그대로 동작)
        self.slot: GpuSlot | None = None   # GPU 자리 (v2 + GPU): klein과 HairFastGAN 중 하나만 GPU에
        self.slot_error: str | None = None  # GPU 자리를 나누지 못한 이유 (그때는 둘 다 GPU에 둔 채로 쓴다)
        self.segmenter = NoSegmenter()
        self.lock = threading.Lock()
        self.torch = None  # 적재 스레드가 다 불러온 뒤에만 넣는다 (불러오는 중인 모듈을 다른 스레드가 쓰면 오류)
        self.work_max = settings.paint_size
        self._prep: tuple | None = None  # (사진 키, 경계 결과, 머리 지운 사진, 지운 곳): 같은 사진이 다시 오면 다시 쓴다
        self._ref_prep: tuple | None = None  # (참고 사진 키, 경계 결과, 오려낸 참고 사진, 알림): 같은 참고 사진이면 다시 쓴다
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
                prompts = self._step("조합 JSON 읽기", lambda: load_prompts(s.prompts_file) + load_dye_prompts(s.prompts_file))
                self.catalog = load_catalog(s.prompts_file)
            elif engine != "stub":
                raise FileNotFoundError(f"PROMPTS_FILE이 없습니다: {s.prompts_file}")

            if engine != "stub" or s.seg_checkpoint:
                self.torch = self._step("PyTorch 불러오기", lambda: importlib.import_module("torch"))

            if engine == "klein":
                self._load_klein(s, prompts)
            else:
                self.bank = PromptBank(prompts)
                if engine == "hairfast":
                    from .hairfast import HairFastPainter

                    self.painter = self._step("그리기 모델 적재 (HairFastGAN, 임시)",
                                              lambda: HairFastPainter(s.hairfast_dir, self.catalog, s.hairfast_paste))
                    self.ref_painter = self.painter  # 참고 사진 모드도 같은 모델로
                    self.work_max = 1024  # 얼굴을 1024로 맞춰 그리므로 원본을 1024까지 살린다

            if s.seg_checkpoint:
                self.segmenter = self._step(f"경계 모델 적재 ({s.seg_device})", lambda: HairSegmenter(
                    s.seg_checkpoint, s.seg_device, s.seg_size, s.seg_tta))

            self.stage = "준비 완료"
            self.state = "ready"
            log.info("[적재] 준비 완료: 경계=%s, 그리기=%s, 참고 사진 모드=%s, 염색 모드=%s, 조합 %d개, 씨앗 %s",
                     self.segmenter.describe(), self.painter.describe(), self.mode_status("reference"),
                     self.mode_status("dye"), len(self.bank), self.seed_info())
        except Exception as e:
            log.exception("모델 적재 실패 (%s)", self.stage)
            self.error = f"{type(e).__name__}: {e}"
            self.state = "error"

    def _load_klein(self, s: Settings, prompts: list) -> None:
        """v2: 글자 인코딩 → klein → (HAIRFAST_DIR가 있으면) HairFastGAN → (GPU가 있으면) GPU 자리 나누기.
        GPU 자리를 나눌 때는 두 모델을 불러오는 동안 새로 생긴 GPU 텐서를 모델별로 잡아 둔다 (gpu_slot.capture)"""
        if not s.paste_back:
            log.info("PASTE_BACK=0: klein이 그린 그림을 그대로 돌려줍니다 (v2 결정. PAINT_INPAINT=0이면 얼굴·옷·배경도 klein이 "
                     "다시 그림). 바뀐 곳만 원본에 붙이려면 PASTE_BACK=1")
        reserve = load_ram_bytes(s)
        self.bank = self._step("글자 인코딩 (Qwen → RAM, 끝나면 Qwen 내림)", lambda: build_bank(
            prompts, s.paint_model, s.prompt_max_tokens, s.text_compute_dtype, s.text_batch,
            s.embed_cache_dir, reserve))
        device = self._slot_device()
        with capture(self.torch, device) as klein_tensors:
            self.painter = self._step(f"그리기 모델 적재 ({s.paint_storage_dtype} 저장 + {s.paint_compute_dtype} 계산)",
                                      lambda: KleinPainter(s))
        if not s.hairfast_dir:
            return
        with capture(self.torch, device) as hf_tensors:
            self._load_reference(s)
        if device is not None and self.ref_painter is not None:
            self._make_slot(device, klein_tensors, hf_tensors)

    def _slot_device(self) -> str | None:
        """GPU 자리를 나눌 장치: klein과 HairFastGAN을 함께 쓰고 CUDA가 있을 때만 cuda (아니면 나누지 않음).
        GPU 없는 PC의 시험은 이것을 cpu로 바꿔 끼워 CPU 사본으로 흉내 낸다"""
        torch = self.torch
        return "cuda" if self.s.hairfast_dir and torch is not None and torch.cuda.is_available() else None

    def _make_slot(self, device: str, klein_tensors: list, hf_tensors: list) -> None:
        """두 그리기 모델의 원본을 RAM에 복사하고 GPU에는 klein만 남긴다 (app/gpu_slot.py. klein도 원본에서 다시 올린다).
        실패하면 둘 다 GPU에 둔 채로 계속한다 (선택·염색 모드는 그대로, 참고 사진 요청은 VRAM이 모자랄 수 있음.
        이유는 /health의 gpu_slot.error)"""
        torch = self.torch
        parked: list[Parked] = []

        def build() -> GpuSlot:
            before = self._gpu_mb()
            parked.append(Parked(torch, self.painter.name, klein_tensors, device))
            parked.append(Parked(torch, self.ref_painter.name, hf_tensors, device))
            slot = GpuSlot(torch, parked, keep=self.painter.name)
            after = self._gpu_mb()
            for p in parked:
                storages, tensors = p.counts()
                log.info("GPU 자리: %s 원본 %dMiB를 RAM에 둠 (저장소 %d개, 텐서 %d개)", p.name, p.nbytes // MiB, storages, tensors)
            hf_mb = parked[1].nbytes // MiB
            if before is not None and after is not None:
                log.info("GPU 자리: %s를 GPU에서 내림 (GPU %dMiB → %dMiB)", parked[1].name, before, after)
                if before - after < hf_mb - 64:  # 내린 양이 원본보다 적으면 못 찾은 텐서가 GPU에 남은 것
                    log.warning("GPU 자리: %s %dMiB 중 %dMiB만 GPU에서 내려갔습니다 (못 찾은 텐서가 GPU에 남음)",
                                parked[1].name, hf_mb, before - after)
            return slot

        try:
            self.slot = self._step("GPU 자리 나누기 (그리기 모델 원본을 RAM에 복사, GPU에는 klein만)", build)
        except Exception as e:
            log.exception("GPU 자리를 나누지 못했습니다. klein과 HairFastGAN을 둘 다 GPU에 둔 채로 씁니다")
            self.slot_error = f"{type(e).__name__}: {e}"
            for p in parked:  # 내리다 멈췄으면 다시 올려 예전 상태(둘 다 GPU)로 되돌린다
                if not p.on_device:
                    try:
                        p.acquire()
                    except Exception:
                        log.exception("%s를 GPU에 다시 올리지 못했습니다 (그 모델이 그리는 모드는 실패합니다. 서버를 다시 띄우세요)",
                                      p.name)

    def _load_reference(self, s: Settings) -> None:
        """v2(klein)의 참고 사진 모드용 HairFastGAN (선택·염색 모드는 klein이 그린다).
        실패해도 태그 모드(BE가 부르는 /v1/transform)는 그대로 쓰도록 오류만 남긴다 (/health의 reference=error,
        reference_error). /v1/reference·/v1/dye는 그 이유와 함께 503.
        klein(diffusers·transformers)을 먼저 불러온 뒤에 올린다: HairFastGAN 폴더를 sys.path 맨 앞에 넣는데,
        거기 models·utils·datasets 폴더가 있어 이름이 겹친다"""
        try:
            if not s.hairfast_dir.exists():
                raise FileNotFoundError(f"HAIRFAST_DIR 경로가 없습니다: {s.hairfast_dir}")
            from .hairfast import HairFastPainter

            self.ref_painter = self._step("참고 사진 모델 적재 (HairFastGAN)", lambda: HairFastPainter(
                s.hairfast_dir, self.catalog, s.hairfast_paste))
        except Exception as e:
            log.exception("참고 사진 모델(HairFastGAN)을 불러오지 못했습니다. 태그 모드는 그대로 씁니다")
            self.ref_painter = None
            self.ref_error = f"{type(e).__name__}: {e}"
            torch = self.torch
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()  # 올리다 만 가중치가 차지한 VRAM을 돌려준다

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
            # 참고 사진 모드(/v1/reference)·염색 모드(/v1/dye)를 그리는 모델: hairfast | flux2-klein | stub | off | error
            "reference": self.mode_status("reference"),
            "dye": self.mode_status("dye"),
            "seed": self.seed_info(),  # 처음 요청의 씨앗(모드별)과 재생성 씨앗
            "prompts": {"count": len(self.bank), "source": self.bank.source, "ram_mb": self.bank.nbytes // 2**20},
            "load_seconds": self.seconds,
        }
        if self.ref_error:  # 참고 사진 모델만 못 올림 (태그 모드는 동작)
            info["reference_error"] = self.ref_error
        if self.batch is not None:  # 시험 묶음이 도는 중 (/v1/test/styles·colors)
            info["batch"] = dict(self.batch)
        rss = rss_bytes()
        if rss is not None:
            info["ram_mb"] = rss // MiB  # 프로세스 RAM (RSS)
        if self.slot is not None:  # GPU 자리 (v2): 지금 GPU에 있는 그리기 모델과 바꿔 올린 기록
            info["gpu_slot"] = self.slot.describe()
        elif self.slot_error:
            info["gpu_slot"] = {"error": self.slot_error}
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

    def models_header(self, mode: str = "transform") -> str:
        painter = self._painter_for(mode) or self.painter
        return f"seg={self.segmenter.name}@{self.segmenter.device}; paint={painter.name}"

    def _painter_for(self, mode: str):
        """모드별로 그리는 모델 (없으면 None).
        선택: 그리기 모델. 스텁 서버: 모두 스텁.
        참고 사진: HairFastGAN (v1은 그리기 모델 자체, v2는 klein과 함께 올린 것).
        염색: 그리기 모델에 run_dye가 있으면 그것 (v1 HairFastGAN, v2 klein), 없으면 함께 올린 HairFastGAN"""
        if mode == "transform" or isinstance(self.painter, StubPainter):
            return self.painter
        if mode == "dye" and hasattr(self.painter, "run_dye"):
            return self.painter
        return self.ref_painter

    def _require(self, mode: str):
        """모드를 그릴 모델. 이 서버 설정에 없으면 ModeOff(503)"""
        painter = self._painter_for(mode)
        if painter is not None:
            return painter
        if self.ref_error:
            raise ModeOff(f"{MODES[mode]}에 쓰는 HairFastGAN을 불러오지 못했습니다: {self.ref_error}")
        raise ModeOff(f"{MODES[mode]}는 HairFastGAN이 있어야 켜집니다. 서버 설정에 HAIRFAST_DIR를 넣어 주세요")

    def mode_status(self, mode: str) -> str:
        """모드를 그리는 모델: hairfast | stub(모델 없이 띄운 서버) | off(klein만 있고 HAIRFAST_DIR가 없음).
        적재 중·실패면 loading | error (klein과 함께 올리던 HairFastGAN만 실패해도 error, 이유는 /health의 reference_error)"""
        if self.state != "ready":
            return self.state
        painter = self._painter_for(mode)
        if painter is not None:
            return painter.name
        return "error" if self.ref_error else "off"

    @staticmethod
    def _seed(painter, retry: int | None) -> int:
        """씨앗. 처음 요청(retry=None)은 그리는 모델의 기본 씨앗 그대로: HairFastGAN 3407(원본 기본값), klein PAINT_SEED
        (기본 0, -1이면 매번 무작위), 스텁 0. 재생성(/v1/{연산}/retry)은 42 + 재시도 횟수(안 보내면 0)라서 처음 요청과 그림이
        다르다. 같은 사진·입력·씨앗이면 같은 그림이라, 응답의 X-Seed로 다시 그려 볼 수 있다"""
        if retry is None:
            seed = painter.default_seed
            return random.randrange(2**31) if seed < 0 else seed
        if retry < 0:
            raise ValueError(f"재시도 횟수는 0 이상이어야 합니다 (지금 값: {retry})")
        return RETRY_SEED + retry

    def seed_info(self) -> dict:
        """/health에 보일 씨앗: 모드별 처음 요청의 씨앗(그 모드가 꺼졌으면 None, PAINT_SEED=-1이면 random)과 재생성 씨앗"""
        first = {}
        for mode in MODES:
            painter = self._painter_for(mode) if self.state == "ready" else None
            seed = None if painter is None else painter.default_seed
            first[mode] = "random" if seed is not None and seed < 0 else seed
        return {"first": first, "retry": f"{RETRY_SEED} + retry"}

    def shape_key(self, style: dict, length: dict, curl: dict):
        """결과가 같은 스타일·기장·컬을 묶는 열쇠. HairFastGAN은 쓰는 모양 참고 사진 파일 (기장·컬별 사진이 없으면
        스타일 카드 하나라 기장·컬이 달라도 결과가 같다). klein·스텁은 조합마다 다르다"""
        fn = getattr(self.painter, "shape_key", None)
        key = fn(style["id"], length["id"], curl["id"]) if fn else None
        return key or (style["id"], length["id"], curl["id"])

    # ------------------------------------------------------------ 요청

    def _ready(self) -> None:
        if self.state == "error":
            raise NotReady(f"모델을 불러오지 못했습니다: {self.error}")
        if self.state != "ready":
            raise NotReady(f"모델을 불러오는 중입니다 ({self.stage}). 잠시 후 다시 시도해 주세요")

    def _check(self, tags: dict) -> int | None:
        self._ready()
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

    def _work(self, image: Image.Image) -> tuple[Image.Image, bytes]:
        """작업 크기로 줄인 사진과 그 픽셀의 해시 (같은 사진인지 보는 열쇠. 512×512면 1ms 안팎)"""
        src = image.convert("RGB")
        size = work_size(*src.size, self.work_max)
        work = src if size == src.size else src.resize(size, Image.LANCZOS)
        key = hashlib.blake2b(work.tobytes(), digest_size=16, person=str(work.size).encode()[:16]).digest()
        return work, key

    def _segment(self, work: Image.Image, key: bytes, klein_input: bool = False) -> tuple:
        """얼굴 사진의 경계와 머리를 지운 사진 → (경계, 머리 지운 사진, 지운 곳). 같은 사진이면 다시 쓴다. lock 안에서 부른다.
        klein_input=True (klein 선택 모드): 학습과 같은 규칙으로 지운다 (app/service.transform_input, HANDOVER 1-3).
          (최장 길이 틀 ∪ 머리 15px) − 눈썹~턱으로 맞춘 SegFormer 얼굴 → 회색 128. 얼굴을 못 찾으면(사진의 0.5% 미만) BadPhoto
        아니면: 머리를 HAIR_DILATE_PX 넓혀 HAIR_FILL로 칠한다 (스텁 그림·PASTE_BACK용. HairFastGAN은 지운 사진을 쓰지 않는다)"""
        if self._prep is None or self._prep[0] != key:
            self._prep = (key, self.segmenter.predict(work), {})
        masks, made = self._prep[1], self._prep[2]
        rule = "klein" if klein_input else "fill"
        if rule not in made:
            made[rule] = (self._klein_input(work, masks) if klein_input
                          else remove_hair(work, masks.hair, self.s.hair_dilate_px, self.s.hair_fill))
        return (masks, *made[rule])

    @staticmethod
    def _klein_input(work: Image.Image, masks: Masks) -> tuple[Image.Image, np.ndarray]:
        """klein 선택 모드의 입력 (학습 키트 파일 그대로, 고치지 않음). OpenCV가 있는 이미지에서만 부른다"""
        from .service.service_input import NoFace as KitNoFace
        from .service.service_input import transform_input

        try:
            arr, hole = transform_input(np.asarray(work.convert("RGB")), masks.hair, masks.face)
        except KitNoFace as e:
            raise BadPhoto(f"{e}. 얼굴이 잘 보이는 정면 사진을 올려 주세요.") from e
        return Image.fromarray(arr), hole

    def _cut_reference(self, ref: Image.Image, key: bytes, enabled: bool = True
                       ) -> tuple[Masks, Image.Image | None, list[str]]:
        """참고 사진에서 SegFormer로 머리·얼굴(과 턱 아래)만 남기고, 머리 위·옆의 배경을 흰색으로 칠한다.
        남기는 곳 = (머리 ∪ 얼굴)의 볼록 껍질 ∪ 머리를 넓힌 것 ∪ 턱 아래 전부. 머리·얼굴은 얼굴과 이어진 덩어리만 쓴다
          (떨어진 잡음·옆 사람 머리 몇 픽셀에 껍질이 쐐기처럼 끌려가지 않게).
          볼록 껍질: 귀와, 경계 모델이 놓친 정수리 같은 오목한 곳까지 남긴다
          넓히기는 머리에만: 얼굴·턱 둘레까지 넓히면 남은 배경 띠를 HairFastGAN이 머리로 읽어 턱에 머리 조각을 그린다
          턱 아래(목·어깨·옷): 지우면 턱 옆에 같은 조각이 생긴다 (FFHQ ex2·ex3·ex5로 확인)
        머리카락이 사진의 1% 미만이면 오려내기를 끈 요청도 거절한다 (BadPhoto).
        → (경계, 오려낸 사진 또는 None(오려내지 않음), 알림). 같은 참고 사진이면 다시 쓴다. lock 안에서 부른다"""
        if self._ref_prep is None or self._ref_prep[0] != (key, enabled):
            masks = self.segmenter.predict(ref)
            notes = []
            cut = None
            real = isinstance(self.segmenter, HairSegmenter)
            hair, face = float(masks.hair.mean()), float(masks.face.mean())
            if real and hair < MIN_HAIR:
                raise BadPhoto(f"참고 사진에서 머리카락을 찾지 못했습니다 (사진의 {hair:.1%}). "
                               "머리 모양이 잘 보이는 사진을 올려 주세요.")
            if not enabled:
                notes.append("오려내기 끔 (cutout=false): 참고 사진을 그대로 넘김")
            elif not real:
                notes.append("경계 모델이 없어 참고 사진을 오려내지 않음")
            elif face < REF_MIN_FACE:  # 얼굴까지 지우면 HairFastGAN이 머리 모양을 읽지 못한다
                notes.append(f"참고 사진에서 얼굴 경계를 찾지 못해(사진의 {face:.1%}) 오려내지 않음")
            else:
                margin = scaled_px(REF_KEEP_PX, ref)
                head = head_region(masks.hair, masks.face)
                keep = convex_fill(head) | dilate(masks.hair & head, margin)
                chin = int(np.flatnonzero((masks.face & head).any(1)).max())
                keep[max(chin - margin, 0):, :] = True
                cut = cutout(ref, keep, scaled_px(REF_FEATHER_PX, ref))
            self._ref_prep = ((key, enabled), masks, cut, notes)
        return self._ref_prep[1], self._ref_prep[2], list(self._ref_prep[3])

    def _vram_error(self, e: Exception, mode: str) -> None:
        """VRAM 부족이면 캐시를 비우고 알아보기 쉬운 오류로 바꾼다 (아니면 그대로 둔다)"""
        torch = self.torch
        if torch is not None and isinstance(e, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
            total = torch.cuda.get_device_properties(0).total_memory // MiB
            hint = " PAINT_SIZE를 줄이면 klein이 덜 씁니다." if mode != "reference" else ""
            raise PaintError(f"VRAM이 부족합니다 ({MODES[mode]}, GPU {self._gpu_mb():,}/{total:,}MiB 사용 중). "
                             f"/health의 gpu·gpu_slot을 보세요.{hint}") from e

    def _gpu_mb(self) -> int | None:
        """지금 GPU에 있는 텐서 (MiB, CUDA가 없으면 None)"""
        torch = self.torch
        if torch is None or not torch.cuda.is_available():
            return None
        return torch.cuda.memory_allocated() // MiB

    def _on_gpu(self, painter) -> int:
        """GPU 자리: 그릴 모델이 GPU에 없으면 다른 그리기 모델을 내리고 올린다 → 옮긴 ms (안 옮겼으면 0). lock 안에서 부른다"""
        if self.slot is None or painter.name not in self.slot.models:
            return 0
        return self.slot.use(painter.name)

    def _mem_begin(self) -> None:
        """요청 하나의 GPU 최대치를 새로 잰다. lock 안에서 부른다"""
        torch = self.torch
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _mem_end(self, swap_ms: int, gpu_before: int | None) -> dict:
        """그린 직후의 메모리 (응답 헤더 X-Memory). lock 안에서 부른다. 이 요청의 GPU 텐서는 이미 놓은 뒤라 gpu_mb는
        GPU에 있는 모델만큼이어야 하고, 같은 모델이 GPU에 있을 때마다 같아야 한다 (반복 요청 검사: tools/check_memory.py).
        gpu_left_mb: 그리기 전(모델을 올린 뒤)보다 늘어난 양. 모델이 요청 중에 만든 텐서를 붙잡아 두면 0보다 크다"""
        info = {}
        gpu = self._gpu_mb()
        if gpu is not None:
            torch = self.torch
            info.update(gpu_mb=gpu, gpu_peak_mb=torch.cuda.max_memory_allocated() // MiB,
                        gpu_reserved_mb=torch.cuda.memory_reserved() // MiB, gpu_left_mb=gpu - gpu_before)
        rss = rss_bytes()
        if rss is not None:
            info["ram_mb"] = rss // MiB
        if self.slot is not None:
            info["on_gpu"] = self.slot.active
        info["swap_ms"] = swap_ms
        return info

    def _paste(self, work: Image.Image, out: PaintOutput, removed) -> Image.Image:
        """PASTE_BACK=1이면 바뀐 곳(지운 머리 ∪ 새로 그린 머리)만 원본에 붙인다. 그 밖(얼굴·배경)은 원본 픽셀.
        HairFastGAN처럼 스스로 섞은 결과(pasted)는 그대로. lock 안에서 부른다"""
        if out.pasted or not self.s.paste_back or not isinstance(self.segmenter, HairSegmenter):
            return out.image
        changed = dilate(removed | self.segmenter.predict(out.image).hair, scaled_px(4, work))
        return paste_back(work, out.image, changed, feather_px=scaled_px(3, work))

    @staticmethod
    def _fit(st, image: Image.Image) -> Image.Image:
        """작업 크기 결과 → 받은 사진과 같은 크기"""
        return st.final if st.final.size == image.size else st.final.resize(image.size, Image.LANCZOS)

    def _run(self, image: Image.Image, tags: dict, retry: int | None = None) -> Stages:
        i = self._check(tags)
        prompt = self.bank.prompts[i].text if i is not None else render(tags)
        real_klein = isinstance(self.painter, KleinPainter)
        if real_klein and not isinstance(self.segmenter, HairSegmenter):
            raise ModeOff("klein 선택 모드는 경계 모델(SEG_CHECKPOINT)이 있어야 합니다 (학습과 같은 입력을 만든다)")
        seed = self._seed(self.painter, retry)
        work, key = self._work(image)

        with self.lock:
            try:
                self._mem_begin()
                t0 = time.perf_counter()
                masks, hairless, removed = self._segment(work, key, klein_input=real_klein)
                t1 = time.perf_counter()
                job = PaintJob(work=work, hairless=hairless, hair=masks.hair, face=masks.face, tags=tags, prompt=prompt,
                               embeds=self.bank.prompt_embeds(i) if real_klein else None,
                               negative=self.bank.negative_embeds() if real_klein else None,
                               work_key=key, seed=seed, hole=removed if real_klein else None)
                swap_ms = self._on_gpu(self.painter)
                gpu_before = self._gpu_mb()
                t_paint = time.perf_counter()
                out = self.painter.run(job, self.segmenter)
                final = self._paste(work, out, removed)
                t2 = time.perf_counter()
                memory = self._mem_end(swap_ms, gpu_before)
            except Exception as e:
                self._vram_error(e, "transform")
                raise
        return Stages(work, masks, hairless, out, final, prompt, seg_ms=round((t1 - t0) * 1000),
                      paint_ms=round((t2 - t_paint) * 1000), seed=seed, swap_ms=swap_ms, memory=memory)

    @staticmethod
    def stage_info(st) -> dict:
        """응답 헤더·로그에 쓰는 값 (Stages·RefStages). repaint: klein 인페인트로 다시 그린 곳의 비율 (사진 전체면 None)"""
        return {"seg_ms": st.seg_ms, "swap_ms": st.swap_ms, "paint_ms": st.paint_ms, "seed": st.seed, "memory": st.memory,
                "repaint": st.out.repaint}

    def transform(self, image: Image.Image, tags: dict, retry: int | None = None) -> tuple[Image.Image, dict]:
        """BE가 부르는 경로 (/v1/transform: retry=None, 재생성 /v1/transform/retry: retry=횟수): 받은 사진과 같은 크기의 결과"""
        st = self._run(image, tags, retry)
        return self._fit(st, image), {**self.stage_info(st), "prompt": st.prompt}

    def transform_stages(self, image: Image.Image, tags: dict, retry: int | None = None) -> Stages:
        """시험 묶음: 단계별 결과를 모두 돌려준다 (표 맨 위의 보낸 사진·경계 추출)"""
        return self._run(image, tags, retry)

    def _check_color(self, color: str) -> None:
        """컬러 modelTag가 카탈로그에 있는지 (없으면 UnknownCombo → 422). 카탈로그가 없는 스텁 서버는 검사하지 않는다"""
        names = self.catalog.values("color")
        if names and self.catalog.find("color", color) is None:
            raise UnknownCombo(f"목록에 없는 컬러입니다 (PROMPTS_FILE에 없음): {color}. 고를 수 있는 값: {', '.join(names)}")

    # ------------------------------------------------------------ 염색 모드

    def _run_dye(self, image: Image.Image, color: str, retry: int | None = None) -> Stages:
        self._ready()
        painter = self._require("dye")
        self._check_color(color)
        real = isinstance(self.segmenter, HairSegmenter)
        if not real and not isinstance(painter, StubPainter):
            raise ModeOff("염색 모드는 경계 모델(SEG_CHECKPOINT)이 있어야 합니다 (칠할 머리를 찾는다)")
        # klein: 미리 인코딩한 염색 문장 (Change this person's hair color to {색}...). HairFastGAN·스텁은 글자를 쓰지 않는다
        klein = isinstance(painter, KleinPainter)
        i = self.bank.find_dye(color) if klein else None
        if klein and i is None:
            raise UnknownCombo(f"염색 글자가 없는 컬러입니다 (PROMPTS_FILE의 colors에 없음): {color}")
        prompt = self.bank.prompts[i].text if i is not None else ""
        inpaint = klein and painter.inp is not None  # PAINT_INPAINT=1: 선택 모드와 같은 회색 자리만 다시 그린다
        seed = self._seed(painter, retry)
        work, key = self._work(image)

        with self.lock:
            try:
                self._mem_begin()
                t0 = time.perf_counter()
                masks, hairless, removed = self._segment(work, key)
                hair = float(masks.hair.mean())
                if real and hair < MIN_HAIR:
                    raise BadPhoto(f"사진에서 머리카락을 찾지 못해 염색할 수 없습니다 (사진의 {hair:.1%}).")
                hole = self._dye_hole(work, key) if inpaint else None
                t1 = time.perf_counter()
                job = PaintJob(work=work, hairless=hairless, hair=masks.hair, face=masks.face, tags={"color": color},
                               prompt=prompt, embeds=self.bank.prompt_embeds(i) if klein else None,
                               negative=self.bank.negative_embeds() if klein else None, work_key=key, seed=seed,
                               hole=hole)
                swap_ms = self._on_gpu(painter)
                gpu_before = self._gpu_mb()
                t_paint = time.perf_counter()
                out = painter.run_dye(job, self.segmenter)
                final = self._paste(work, out, removed)
                t2 = time.perf_counter()
                memory = self._mem_end(swap_ms, gpu_before)
            except Exception as e:
                self._vram_error(e, "dye")
                raise
        return Stages(work, masks, hairless, out, final, prompt, seg_ms=round((t1 - t0) * 1000),
                      paint_ms=round((t2 - t_paint) * 1000), seed=seed, swap_ms=swap_ms, memory=memory)

    def _dye_hole(self, work: Image.Image, key: bytes) -> np.ndarray | None:
        """klein 인페인트 염색의 회색 자리: 선택 모드와 같은 규칙의 지우는 곳 (app/service transform_input의 hole, 얼굴 경계를 씀).
        얼굴을 못 찾으면 None → 거절하지 않고 사진 전체를 다시 그린다 (예전 방식, A100 인계 v4 2-2). 다른 이유로 회색 자리를
        만들지 못해도 염색은 예전처럼 되게 사진 전체를 다시 그리고, 이유는 로그에 남긴다. lock 안에서 부른다"""
        try:
            return self._segment(work, key, klein_input=True)[2]
        except BadPhoto as e:
            log.info("염색: %s → 회색 자리 없이 사진 전체를 다시 그립니다 (X-Inpaint: off)", e)
        except Exception:
            log.exception("염색: 회색 자리를 만들지 못해 사진 전체를 다시 그립니다 (X-Inpaint: off)")
        return None

    def dye(self, image: Image.Image, color: str, retry: int | None = None) -> tuple[Image.Image, dict]:
        """염색 모드 (/v1/dye): 머리 모양은 그대로 두고 색만 바꾼 결과 (받은 사진과 같은 크기)"""
        st = self._run_dye(image, color, retry)
        return self._fit(st, image), self.stage_info(st)

    # ------------------------------------------------------------ 참고 사진 모드

    def _run_reference(self, image: Image.Image, reference: Image.Image, color: str = "", cut_out: bool = True,
                       retry: int | None = None) -> RefStages:
        self._ready()
        painter = self._require("reference")
        color = color.strip()
        if color:
            self._check_color(color)
        seed = self._seed(painter, retry)
        work, key = self._work(image)
        ref, ref_key = self._work(reference)

        with self.lock:
            try:
                self._mem_begin()
                t0 = time.perf_counter()
                masks, hairless, _ = self._segment(work, key)
                ref_masks, cut, notes = self._cut_reference(ref, ref_key, cut_out)
                t1 = time.perf_counter()
                # 같은 참고 사진이라도 오려냈는지에 따라 모델에 넘기는 그림이 달라서 열쇠를 나눈다
                job = PaintJob(work=work, hairless=hairless, hair=masks.hair, face=masks.face,
                               tags={"color": color} if color else {}, prompt="", work_key=key, seed=seed,
                               reference=ref, reference_cut=cut, reference_hair=ref_masks.hair,
                               reference_key=ref_key + (b"cut" if cut is not None else b"raw"))
                swap_ms = self._on_gpu(painter)
                gpu_before = self._gpu_mb()
                t_paint = time.perf_counter()
                out = painter.run_reference(job, self.segmenter)
                t2 = time.perf_counter()
                memory = self._mem_end(swap_ms, gpu_before)
            except Exception as e:
                self._vram_error(e, "reference")
                raise
        return RefStages(work, masks, ref, ref_masks, cut if cut is not None else ref, out, out.image, notes,
                         seg_ms=round((t1 - t0) * 1000), paint_ms=round((t2 - t_paint) * 1000),
                         cut_applied=cut is not None, color=color, seed=seed, swap_ms=swap_ms, memory=memory)

    def reference(self, image: Image.Image, reference: Image.Image, color: str = "", cut_out: bool = True,
                  retry: int | None = None) -> tuple[Image.Image, dict]:
        """참고 사진 모드 (/v1/reference): 얼굴 사진에 참고 사진의 머리를 옮긴 결과 (얼굴 사진과 같은 크기).
        color가 비었으면(API의 straight) 참고 사진 색 그대로. cut_out=False면 참고 사진을 오려내지 않고 그대로 넘긴다 (비교 시험용)"""
        st = self._run_reference(image, reference, color, cut_out, retry)
        return self._fit(st, image), {**self.stage_info(st), "cutout": st.cut_applied}

    def reference_stages(self, image: Image.Image, reference: Image.Image, color: str = "", cut_out: bool = True,
                         retry: int | None = None) -> RefStages:
        """참고 사진 모드의 단계별 결과 (/v1/reference output=sheet)"""
        return self._run_reference(image, reference, color, cut_out, retry)
