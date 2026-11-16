"""GPU에 그리기 모델을 하나만 두기 (v2: klein 4B ↔ HairFastGAN)

T4 한 장에 SegFormer 0.32 + klein 7.37 + HairFastGAN 5.13GiB를 늘 같이 두면 참고 사진 요청 중 최대가 15.04GiB라
(VI의 HANDOVER_3model_serving.md 3·4절 실측) ECC가 켜진 T4(약 14.75GiB)에서는 VRAM이 모자란다. 그래서
  - 시작할 때 두 그리기 모델의 GPU 텐서를 CPU RAM에 원본으로 한 번 복사해 둔다 (klein 약 7.4 + HairFastGAN 약 5.1GiB).
    그다음 둘 다 내리고 klein만 원본에서 다시 올린다 (처음 요청도 바꿔 올린 뒤와 같은 사본을 써서 그림이 같게, GpuSlot)
  - 그리기 직전에 그 모드의 모델이 GPU에 없으면 바꿔 올린다 (GpuSlot.use). 같은 모드가 이어지면 옮기지 않는다
      내리기(release): 텐서가 CPU 원본을 가리키게 돌리고 GPU 사본은 버린다 (복사 없음, 약 0초)
      올리기(acquire): CPU 원본을 GPU로 복사한다 (HairFastGAN 0.45초 실측, klein 약 0.65초 추정)
옮길 텐서는 모델을 불러오는 동안 새로 생긴 GPU 텐서를 gc로 모두 찾는다 (capture). HairFastGAN은 BiSeNet을
클래스 속성(FaceParsing.bise_net)에 두는 등 객체 밖에도 GPU 텐서가 있어서, 객체를 따라가며 찾으면 놓친다.
복사는 저장소(storage) 단위라서, 저장소를 나눠 쓰는 텐서(view·묶인 가중치)는 옮긴 뒤에도 나눠 쓴다.
텐서는 약한 참조로만 잡아 둔다: 모델이 버린 텐서를 여기서 붙잡지 않고, 그 원본도 같이 버린다.
"""

import gc
import logging
import os
import time
import weakref
from contextlib import contextmanager

log = logging.getLogger("ml")

MiB = 2**20
GiB = 2**30


def tensors_on(torch, device_type: str) -> list:
    """gc가 아는 텐서 중 device_type(cuda | cpu) 장치에 있는 것"""
    found = []
    for obj in gc.get_objects():
        if not issubclass(type(obj), torch.Tensor):
            continue
        try:
            if obj.device.type == device_type:
                found.append(obj)
        except Exception:  # 장치를 물을 수 없는 특수 텐서는 건너뛴다
            continue
    return found


@contextmanager
def capture(torch, device_type: str | None):
    """with 블록 안에서 새로 생겨 블록이 끝난 뒤에도 남은 device_type 텐서 → 리스트 (블록이 끝나면 채워진다).
    device_type이 None이면 아무것도 하지 않는다 (빈 리스트)"""
    found: list = []
    if device_type is None:
        yield found
        return
    gc.collect()  # 이미 버려졌는데 아직 안 치운 텐서가 '전부터 있던 것'으로 잡히지 않게
    before = tensors_on(torch, device_type)  # 끝날 때까지 붙잡는다: 그사이 사라진 텐서의 id를 새 텐서가 쓰면 놓친다
    seen = {id(t) for t in before}
    yield found
    gc.collect()  # 불러오다 버린 임시 텐서는 빼고 남은 것만
    found.extend(t for t in tensors_on(torch, device_type) if id(t) not in seen)
    del before


def rss_bytes() -> int | None:
    """이 프로세스가 쓰는 RAM (RSS). psutil(GPU 이미지에는 accelerate와 함께 들어 있음)이 없으면 /proc (리눅스)"""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        return psutil.Process().memory_info().rss
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return None


def _alive(refs) -> list:
    return [t for t in (r() for r in refs) if t is not None]


class Parked:
    """그리기 모델 하나의 장치 텐서: 저장소마다 CPU RAM 원본 하나 + 그 저장소를 쓰는 텐서들(약한 참조)"""

    def __init__(self, torch, name: str, tensors: list, device: str):
        self.torch, self.name, self.device = torch, name, device
        by_storage: dict[int, tuple] = {}
        for t in tensors:
            try:
                st = t.untyped_storage()
            except (RuntimeError, NotImplementedError):  # 저장소가 없는 특수 텐서(sparse 등)는 장치에 그대로 둔다
                continue
            if st.nbytes():
                by_storage.setdefault(st.data_ptr(), (st, []))[1].append(t)
        self._groups: list[tuple] = []  # [(CPU 원본 저장소, [텐서의 약한 참조, ...]), ...]
        for st, ts in by_storage.values():
            master = torch.UntypedStorage(st.nbytes())
            master.copy_(st)
            self._groups.append((master, [weakref.ref(t) for t in ts]))
        self.on_device = True  # 불러온 그대로 장치에 있다

    @property
    def nbytes(self) -> int:
        return sum(master.nbytes() for master, _ in self._groups)

    def counts(self) -> tuple[int, int]:
        """(저장소 수, 살아 있는 텐서 수)"""
        return len(self._groups), sum(len(_alive(refs)) for _, refs in self._groups)

    def _prune(self) -> None:
        """모델이 버린 텐서만 쓰던 저장소는 원본도 버린다"""
        self._groups = [g for g in self._groups if any(r() is not None for r in g[1])]

    def release(self) -> None:
        """장치 사본을 버린다: 텐서가 모두 CPU 원본을 가리키게 돌린다 (복사 없음)"""
        empty = self.torch.empty
        self._prune()
        for master, refs in self._groups:
            for t in _alive(refs):
                t.data = empty(0, dtype=t.dtype).set_(master, t.storage_offset(), t.size(), t.stride())
        self.on_device = False

    def acquire(self) -> None:
        """CPU 원본을 장치로 복사한다. 중간에 실패하면(VRAM 부족 등) 모두 원본으로 되돌리고 오류를 다시 낸다"""
        torch, dev = self.torch, self.device
        self._prune()
        try:
            for master, refs in self._groups:
                copy = torch.UntypedStorage(master.nbytes(), device=dev)
                copy.copy_(master)
                for t in _alive(refs):
                    t.data = torch.empty(0, dtype=t.dtype, device=dev).set_(copy, t.storage_offset(), t.size(), t.stride())
        except BaseException:
            self.release()  # 반쯤 올린 것도 원본으로 돌려 장치 사본을 남기지 않는다
            raise
        self.on_device = True


class GpuSlot:
    """그리기 모델 여럿 중 하나만 장치(GPU)에 둔다. 엔진의 lock 안에서만 부른다"""

    def __init__(self, torch, models: list[Parked], keep: str):
        """모두 내린 뒤 keep만 원본에서 다시 올린다. 처음 요청도 바꿔 올린 뒤와 같은 방식으로 잡은 사본을 써야
        메모리 주소 정렬이 같아서, 같은 요청이면 바꿔 올린 적이 있든 없든 그림이 바이트까지 같다
        (CPU 흉내에서 확인: 불러온 그대로의 가중치는 16바이트 정렬, 새 사본은 64바이트 정렬이라 그림이 최대 6 달랐다)"""
        self.torch = torch
        self.models = {m.name: m for m in models}
        self.device = models[0].device
        self.active: str | None = None
        self.swaps = 0                  # 요청 때문에 바꿔 올린 횟수 (시작할 때 올린 것은 세지 않는다)
        self.last: dict | None = None   # 마지막으로 바꿔 올린 기록 (to, release_ms, acquire_ms)
        for m in models:
            if m.on_device:
                m.release()
        self._empty_cache()
        self.use(keep)
        self.swaps, self.last = 0, None

    def _empty_cache(self) -> None:
        """버린 장치 사본을 드라이버에 돌려준다 (memory_reserved가 줄어든다)"""
        if self.device == "cuda":
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()

    def use(self, name: str) -> int:
        """name 모델을 장치에 올린다 (이미 있으면 그대로) → 옮기는 데 쓴 ms (안 옮겼으면 0)"""
        if self.active == name:
            return 0
        t0 = time.perf_counter()
        if self.active is not None:
            self.models[self.active].release()
            self.active = None
            self._empty_cache()
        t1 = time.perf_counter()
        try:
            self.models[name].acquire()
        except BaseException:
            self._empty_cache()
            raise
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        t2 = time.perf_counter()
        self.active = name
        self.swaps += 1
        self.last = {"to": name, "release_ms": round((t1 - t0) * 1000), "acquire_ms": round((t2 - t1) * 1000)}
        log.info("GPU 자리: %s 올림 (%.2fGiB, 내리기 %dms · 올리기 %dms)", name, self.models[name].nbytes / GiB,
                 self.last["release_ms"], self.last["acquire_ms"])
        return round((t2 - t0) * 1000)

    def describe(self) -> dict:
        """/health의 gpu_slot: 지금 GPU에 있는 그리기 모델, 바꿔 올린 횟수·마지막 기록, 모델별 RAM 원본 크기"""
        return {"on_gpu": self.active, "swaps": self.swaps, "last": self.last,
                "ram_copy_mb": {n: m.nbytes // MiB for n, m in self.models.items()}}
