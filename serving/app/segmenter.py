"""경계 모델: SegFormer-B5로 사진의 머리카락 영역을 찾는다.

Learn-git(ms-ai-Learn)의 hairseg 최종 설정과 같게 계산한다 (README의 test J&F 0.8686).
- 가중치: segformer-b5_hairseg_ep15_best.pt (train_segformer.py가 저장한 state_dict)
- 클래스: 0 배경 · 1 얼굴 · 2 머리카락, 512×512로 학습
- 정규화: ImageNet 평균·표준편차 (train_segformer.py 의 to_tensor)
- 좌우 뒤집기 TTA: 원본과 뒤집은 사진의 확률을 평균 (make_coarse.py 의 segformer_tta)
- GPU: 학습·채점과 같이 fp32 가중치 + fp16 autocast / CPU: fp32

체크포인트는 state_dict(.pt)만 있으면 된다. 구조는 아래 B5 설정으로 만들어서 Hugging Face에서 받을 것이 없다.
정사각형이 아닌 사진은 비율을 지킨 채 줄여 정사각형 가운데에 두고, 남는 곳은 평균색(정규화하면 0)으로 채운다.
정사각형 사진(FE는 512×512를 보낸다)은 학습·채점 코드와 똑같이 계산된다.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger("ml")

# nvidia/mit-b5 구조 + 3클래스 머리 (학습 코드의 from_pretrained 결과와 같은 값)
B5 = dict(
    num_channels=3, num_encoder_blocks=4, depths=[3, 6, 40, 3], sr_ratios=[8, 4, 2, 1],
    hidden_sizes=[64, 128, 320, 512], patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
    num_attention_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4], decoder_hidden_size=768,
    num_labels=3, id2label={0: "background", 1: "face", 2: "hair"}, label2id={"background": 0, "face": 1, "hair": 2},
)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FACE, HAIR = 1, 2
DEVICES = ("auto", "cuda", "cpu")


@dataclass
class Masks:
    hair: np.ndarray  # bool (H, W), 입력 사진 크기
    face: np.ndarray  # bool (H, W)


def pick_device(device: str) -> str:
    """auto면 CUDA가 있을 때 cuda, 없으면 cpu (이 PC는 cpu, T4 서버는 cuda)"""
    import torch

    if device not in DEVICES:
        raise ValueError(f"SEG_DEVICE는 {' | '.join(DEVICES)} 중 하나여야 합니다 (지금 값: {device})")
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA를 쓸 수 없어 경계 모델을 CPU에 올립니다")
        return "cpu"
    return device


class HairSegmenter:
    name = "segformer-b5"

    def __init__(self, checkpoint: Path, device: str = "auto", size: int = 512, tta: bool = True):
        import torch
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if not checkpoint.is_file():
            raise FileNotFoundError(f"SEG_CHECKPOINT 파일이 없습니다: {checkpoint}")
        device = pick_device(device)
        model = SegformerForSemanticSegmentation(SegformerConfig(**B5))
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.model = model.eval().to(device)
        self.torch, self.device, self.size, self.tta = torch, device, size, tta
        self.checkpoint = checkpoint.name
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1) * 255

    def describe(self) -> dict:
        info = {"model": self.name, "checkpoint": self.checkpoint, "device": self.device, "tta": self.tta}
        if self.device == "cpu":
            info["threads"] = self.torch.get_num_threads()
        return info

    def predict(self, image: Image.Image) -> Masks:
        torch = self.torch
        F = torch.nn.functional
        w, h = image.size
        n = self.size
        # 긴 변을 n으로 맞추고 비율은 지킨다 (정사각형이면 n×n으로 줄이는 것과 같다)
        rw, rh = max(1, round(w * n / max(w, h))), max(1, round(h * n / max(w, h)))
        rgb = image.convert("RGB")
        if rgb.size != (rw, rh):
            rgb = rgb.resize((rw, rh), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(rgb, dtype=np.float32)).permute(2, 0, 1)[None].to(self.device)
        x = (x - self.mean) / self.std
        left, top = (n - rw) // 2, (n - rh) // 2
        if (rw, rh) != (n, n):  # 남는 곳은 0 (= 정규화한 평균색)
            x = F.pad(x, (left, n - rw - left, top, n - rh - top))

        on_gpu = self.device == "cuda"
        probs = 0
        with torch.inference_mode(), torch.autocast("cuda" if on_gpu else "cpu", dtype=torch.float16, enabled=on_gpu):
            for flip in (False, True) if self.tta else (False,):
                logits = self.model(pixel_values=x.flip(-1) if flip else x).logits  # 1/4 해상도
                p = F.interpolate(logits.float(), size=(n, n), mode="bilinear", align_corners=False).softmax(1)
                probs = probs + (p.flip(-1) if flip else p)
            probs = probs[:, :, top:top + rh, left:left + rw]  # 채운 곳을 잘라 낸다
            if (rw, rh) != (w, h):  # 확률을 사진 크기로 (512 사진이면 그대로)
                probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
        cls = probs.argmax(1)[0].cpu().numpy()
        return Masks(hair=cls == HAIR, face=cls == FACE)


class NoSegmenter:
    """경계 모델이 없을 때: 아무것도 오려내지 않는다"""

    name = "none"
    device = "-"

    def describe(self) -> dict:
        return {"model": self.name}

    def predict(self, image: Image.Image) -> Masks:
        w, h = image.size
        empty = np.zeros((h, w), dtype=bool)
        return Masks(hair=empty, face=empty.copy())
