"""팀 SegFormer-B5 머리 분할 (ms-ai-Learn/hairseg, README 최종 설정: B5 + 좌우 뒤집기 TTA). 클래스: 0 배경 · 1 얼굴 · 2 머리카락
학습 데이터 준비(옛 머리), 염색 쌍 거르기, 평가(새 머리 · 얼굴 찾기)에 쓴다. 서비스와 같은 모델 · 같은 방법이다.
"""
import numpy as np
import torch
import torch.nn.functional as F

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
B5 = dict(num_channels=3, num_encoder_blocks=4, depths=[3, 6, 40, 3], sr_ratios=[8, 4, 2, 1], hidden_sizes=[64, 128, 320, 512],
          patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2], num_attention_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4],
          decoder_hidden_size=768, num_labels=3, id2label={0: "background", 1: "face", 2: "hair"}, label2id={"background": 0, "face": 1, "hair": 2})


def load(ckpt, device="cuda"):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    m = SegformerForSemanticSegmentation(SegformerConfig(**B5))
    sd = torch.load(str(ckpt), map_location="cpu")
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"SegFormer 가중치가 맞지 않습니다: {ckpt} (빠진 것 {missing[:3]} · 남는 것 {unexpected[:3]})")
    return m.to(device).eval()


@torch.no_grad()
def labels(model, imgs):
    """(N, H, W, 3) uint8 RGB 또는 (H, W, 3) 하나 → (N, H, W) 클래스 (원본과 좌우 뒤집기의 확률 평균, fp16 autocast)"""
    one = imgs.ndim == 3
    a = imgs[None] if one else imgs
    x = torch.from_numpy(((a.astype(np.float32) - MEAN) / STD).transpose(0, 3, 1, 2).copy()).cuda()
    acc = 0
    for fl in (False, True):
        xi = x.flip(-1) if fl else x
        with torch.autocast("cuda", dtype=torch.float16):
            lo = model(pixel_values=xi).logits
        p = F.interpolate(lo.float(), size=x.shape[-2:], mode="bilinear", align_corners=False).softmax(1)
        acc = acc + (p.flip(-1) if fl else p)
    lab = acc.argmax(1).to(torch.uint8).cpu().numpy()
    return lab[0] if one else lab


def masks(model, img):
    """(H, W, 3) → (머리카락, 얼굴) bool"""
    lab = labels(model, img)
    return lab == 2, lab == 1


def main_component(mask):
    """가장 큰 덩어리만 (뒤에 찍힌 다른 사람 얼굴을 뺀다)"""
    import cv2

    n, lb, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return mask.astype(bool) if n <= 2 else lb == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
