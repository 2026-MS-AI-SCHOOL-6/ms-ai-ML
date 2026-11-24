"""학습 데이터

스타일 쌍: 입력 = 가린 사진(inputs.style_input), 정답 = 원본, 지시문 = 그 사진의 태그 문장 (Parquet의 prompt)
염색 쌍:   입력 = 원본 그대로, 정답 = 기본 4B가 그린 염색 결과에서 머리 자리만 가져온 사진 (prep.py dye), 지시문 = 염색 지시문
입력 사진과 가중치는 학습 중에 만든다 (SegFormer 머리카락은 2_setup.sh가 미리 계산해 둔 것을 읽는다).
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import inputs as I
from .vocab import prompt_key

COLS = ["id", "source", "image", "mask", "style", "length", "curl", "color", "prompt", "in_menu"]


def read_split(root, split, vocab):
    """lora/samples(Parquet) + manifest.csv(라벨 경로 · 각도 · 성별) → 사진마다 한 줄"""
    root = Path(root)
    t = pd.read_parquet(root / "lora" / "samples" / f"split={split}", columns=COLS)
    man = pd.read_csv(root / "manifest.csv", dtype=str, keep_default_na=False, usecols=["id", "label", "horizontal", "vertical", "sex"])
    t = t.merge(man, on="id", how="left", validate="one_to_one")
    if t["label"].isna().any() or (t["label"] == "").any():
        raise SystemExit(f"{split}: manifest.csv에 라벨 경로가 없는 사진이 있습니다 (데이터셋 판 확인)")
    made = [vocab.prompt(*r) for r in t[["style", "length", "curl", "color"]].itertuples(index=False)]
    if (pd.Series(made, index=t.index) != t["prompt"]).any():
        raise SystemExit(f"{split}: Parquet의 지시문이 vocab.json 틀로 만든 것과 다릅니다 (데이터셋 판 확인)")
    t["split"] = split
    t["key"] = t["prompt"].map(prompt_key)
    return t.sort_values("id").reset_index(drop=True)


def _label_ok(path):
    try:
        return I.face_ok(json.loads(Path(path).read_text(encoding="utf-8"))["polygon2"])
    except Exception:  # noqa: BLE001
        return False


def check_labels(t, root, workers=8):
    """얼굴 다각형(polygon2)이 있는 사진만 남긴다 → (표, 뺀 수)"""
    paths = [str(Path(root) / p) for p in t["label"]]
    with Pool(max(1, workers)) as pool:
        ok = np.array(pool.map(_label_ok, paths, chunksize=256))
    return t[ok].reset_index(drop=True), int((~ok).sum())


def evenly(t, n):
    if n is None or n >= len(t):
        return t.reset_index(drop=True)
    return t.iloc[np.linspace(0, len(t) - 1, n).round().astype(int)].reset_index(drop=True)


def load_photo(root, image, mask, label):
    root = Path(root)
    img = np.asarray(Image.open(root / image).convert("RGB"))
    hair = np.asarray(Image.open(root / mask).convert("L")) > 0
    fp = json.loads((root / label).read_text(encoding="utf-8"))["polygon2"]
    return img, hair, fp


def to_chw(img):
    img = np.require(img, dtype=np.uint8, requirements=["C", "W"])
    return torch.from_numpy(img).permute(2, 0, 1)                                 # uint8 (3, H, W). GPU에서 [-1, 1]로 바꾼다


class SegStore:
    """미리 계산한 SegFormer 머리카락 (사진마다 512×512 bool을 비트로 묶어 한 파일에). prep/seg/<split>.npy + <split>_ids.json"""

    def __init__(self, folder, split):
        self.f = Path(folder) / f"{split}.npy"
        self.ids = {k: i for i, k in enumerate(json.loads((Path(folder) / f"{split}_ids.json").read_text()))}
        self.arr = None

    def __contains__(self, sid):
        return sid in self.ids

    def get(self, sid):
        if self.arr is None:                      # 작업 프로세스마다 따로 연다 (spawn)
            self.arr = np.load(self.f, mmap_mode="r")
        return np.unpackbits(self.arr[self.ids[sid]])[: 512 * 512].reshape(512, 512).astype(bool)


def style_example(img, label_hair, fp, seg_hair, zones, distract=None, rng=None):
    """스타일 쌍 하나: (입력 사진, 칸 가중치, 가린 곳, 남길 얼굴)
    distract (학습 때만, distract.Distractor): 가린 곳에 다른 사람 머리 모양을 덧뚫는다 (rng 필요). None이면 원래 그대로 (2026-11-18)"""
    face = I.poly_mask(fp, img.shape)
    box = I.face_box(fp)
    hole = I.style_hole(seg_hair, face, box, zones)
    core = I.core_of(face, seg_hair)
    if distract is not None:
        hole, _ = distract.augment(hole, box, core, rng)
    ctrl = I.style_input(img, hole)
    w = I.style_weights(label_hair, hole, face)
    return ctrl, w, hole, core


class StyleDataset(torch.utils.data.Dataset):
    def __init__(self, index, root, seg_dir, split, distract=None, seed=0):
        """distract: None(원래 그대로) 또는 (모음 파일 경로, Distractor 설정 dict). 학습 분할에만 준다.
        모음은 작업 프로세스마다 처음 쓸 때 연다. 덧뚫기 뽑기는 (seed, 사진 번호)로 정해져서 이어서 학습해도 같다"""
        self.t = index.reset_index(drop=True)
        self.root = Path(root)
        self.seg = SegStore(seg_dir, split)
        miss = [s for s in self.t["id"] if s not in self.seg]
        if miss:
            raise SystemExit(f"{split}: SegFormer 머리카락이 없는 사진 {len(miss)}장 (예: {miss[:2]}). 2_setup.sh의 분할 단계를 다시 실행하세요")
        self.zones = I.Zones()
        self.cols = self.t[["id", "image", "mask", "label", "key"]].to_dict("records")
        self.distract, self.seed, self._dx = distract, int(seed), None

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_dx"] = None                      # 모음 배열은 작업 프로세스에서 다시 연다
        return s

    def distractor(self):
        if self.distract is None:
            return None
        if self._dx is None:
            from .distract import Distractor

            path, kw = self.distract
            self._dx = Distractor(path, self.zones, **kw)
        return self._dx

    def __len__(self):
        return len(self.t)

    def make(self, i):
        r = self.cols[i]
        img, label_hair, fp = load_photo(self.root, r["image"], r["mask"], r["label"])
        if img.shape[:2] != (512, 512):
            raise ValueError(f"사진 크기가 512×512가 아닙니다: {img.shape}")
        dx = self.distractor()
        rng = np.random.default_rng([self.seed, 2026_11_18, int(i)]) if dx is not None else None
        ctrl, w, _, _ = style_example(img, label_hair, fp, self.seg.get(r["id"]), self.zones, dx, rng)
        return img, ctrl, w

    def __getitem__(self, i):
        img, ctrl, w = self.make(i)
        return {"target": to_chw(img), "control": to_chw(ctrl), "weight": torch.from_numpy(w), "key": self.cols[i]["key"], "kind": 0}


class DyeDataset(torch.utils.data.Dataset):
    """prep/dye/<split>/: pairs.parquet (id · image · target · key …) + weights.npy (N, 32, 32)"""

    def __init__(self, folder, root):
        self.dir = Path(folder)
        self.t = pd.read_parquet(self.dir / "pairs.parquet").reset_index(drop=True)
        self.w = np.load(self.dir / "weights.npy")
        if len(self.w) != len(self.t):
            raise SystemExit(f"염색 쌍 표({len(self.t)})와 가중치({len(self.w)}) 수가 다릅니다: {self.dir}")
        self.root = Path(root)
        self.cols = self.t[["image", "target", "key"]].to_dict("records")

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        r = self.cols[i]
        src = np.asarray(Image.open(self.root / r["image"]).convert("RGB"))
        tgt = np.asarray(Image.open(self.dir / r["target"]).convert("RGB"))
        return {"target": to_chw(tgt), "control": to_chw(src), "weight": torch.from_numpy(self.w[i].astype(np.float32)), "key": r["key"], "kind": 1}


class Mixed(torch.utils.data.Dataset):
    """번호 0..n_style-1 = 스타일 쌍, 그 뒤 = 염색 쌍. 읽지 못하는 사진은 같은 종류의 다른 사진으로 바꾼다"""

    def __init__(self, style, dye):
        self.style, self.dye = style, dye
        self.n_style = len(style)

    def __len__(self):
        return self.n_style + (len(self.dye) if self.dye is not None else 0)

    def __getitem__(self, i):
        ds, j, n = (self.style, i, self.n_style) if i < self.n_style else (self.dye, i - self.n_style, len(self.dye))
        for k in range(10):
            jj = j if k == 0 else (j + 7919 * k) % n
            try:
                return ds[jj]
            except Exception as e:  # noqa: BLE001
                print(f"  주의: {'스타일' if ds is self.style else '염색'} 쌍 {jj}을 읽지 못해 다른 쌍으로 바꿉니다 ({type(e).__name__}: {e})", flush=True)
        raise RuntimeError(f"쌍을 10번 연달아 읽지 못했습니다 (처음 번호 {i}). 데이터셋을 확인하세요")


def epoch_order(n_style, n_dye, share, seed, epoch):
    """한 epoch의 순서: 스타일 쌍 전부(섞어서) 사이사이에 염색 쌍을 share 비율로 끼운다 (염색 쌍은 섞은 순서로 돌려 쓴다).
    seed와 epoch만으로 정해져서, 이어서 학습할 때 같은 순서를 다시 만들 수 있다"""
    rng = np.random.default_rng([seed, epoch])
    style = rng.permutation(n_style)
    n_d = int(round(n_style * share / (1 - share))) if n_dye and share > 0 else 0
    kinds = np.zeros(n_style + n_d, np.int8)
    kinds[:n_d] = 1
    rng.shuffle(kinds)
    dye_cycle = np.concatenate([rng.permutation(n_dye) for _ in range(n_d // max(n_dye, 1) + 1)])[:n_d] if n_d else np.zeros(0, int)
    out = np.empty(len(kinds), np.int64)
    out[kinds == 0] = style
    out[kinds == 1] = n_style + dye_cycle
    return out.tolist()


def worker_init(_):
    import signal

    import cv2

    cv2.setNumThreads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl-C는 학습 프로세스 혼자 받아 저장하고 끝낸다
