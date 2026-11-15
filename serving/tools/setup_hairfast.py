#!/usr/bin/env python
"""HairFastGAN(그리기 모델 임시 대체) 준비: 코드 받기 → CPU·GPU 겸용 패치 → 추론 가중치 받기 → 참고 사진 넣기.

  python tools/setup_hairfast.py --dir ../../models/hairfast --cards ../../FE/public/images/styles/cards     내 PC
  python tools/setup_hairfast.py --dir /models/hairfast --cards http://172.16.0.6/images/styles/cards       서버 컨테이너 안
  python tools/setup_hairfast.py --dir ... --patch-only           코드 패치만 다시

- 참고 사진: HairFastGAN은 글자 대신 모양·색 참고 사진을 받는다. 스타일마다 앱 화면의 마네킹 카드(FE public/images/styles/cards/
  <스타일 id>.webp)를 <폴더>/refs/shape/ 로 복사해 모양 참고로 쓴다. --cards에는 FE 폴더 또는 FE 서버 주소를 준다.

- 코드: AIRI-Institute/HairFastGAN (MIT)을 아래 커밋으로 고정해서 받는다. 레포에는 넣지 않는다.
- 패치: 원본은 CUDA 전용이다(StyleGAN2 CUDA 확장을 import할 때 빌드, .cuda()·device='cuda' 고정).
  CUDA 확장 대신 PyTorch 기본 연산을 쓰고 장치를 따르게 고쳐서, 같은 코드가 CPU(내 PC)와 T4(GPU)에서 돈다.
  줄마다 '# [vi-cpu]' 표시를 남기고, 이미 고친 곳은 건너뛴다(다시 실행해도 된다).
- 가중치: Hugging Face AIRI-Institute/HairFastGAN(공개)에서 추론에 쓰는 것만 약 6GB.
  처음 실행할 때 인터넷에서 받는 CLIP ViT-B/16(약 335MB)과 ResNet-18(약 45MB)도 미리 받아 둔다 (서버는 인터넷 없이 시작).
  서버는 TORCH_HOME을 <폴더>/pretrained_models/torch 로 잡아 ResNet-18을 여기서 읽는다 (app/hairfast.py).
"""

import argparse
import hashlib
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "49e98019c9243d1991c19d45764fc3340a498de2"  # 2024-11-15 main
CODE_URL = f"https://github.com/AIRI-Institute/HairFastGAN/archive/{COMMIT}.zip"
HF_REPO = "AIRI-Institute/HairFastGAN"
WEIGHTS = [  # 추론에 쓰는 파일 (학습·채점용 STAR, 예전 체크포인트, ffhq.pkl 등은 받지 않음)
    "pretrained_models/StyleGAN/ffhq.pt",
    "pretrained_models/StyleGAN/ffhq_PCA.npz",
    "pretrained_models/encoder4editing/e4e_ffhq_encode.pt",
    "pretrained_models/FeatureStyleEncoder/143_enc.pth",
    "pretrained_models/FeatureStyleEncoder/79999_iter.pth",
    "pretrained_models/FeatureStyleEncoder/backbone.pth",
    "pretrained_models/FeatureStyleEncoder/psp_ffhq_encode.pt",
    "pretrained_models/BiSeNet/face_parsing_79999_iter.pth",
    "pretrained_models/ShapeAdaptor/mask_generator.pth",
    "pretrained_models/ShapeAdaptor/shape_predictor_68_face_landmarks.dat",
    "pretrained_models/Rotate/rotate_best.pth",
    "pretrained_models/Blending/checkpoint.pth",
    "pretrained_models/PostProcess/pp_model.pth",
    "pretrained_models/PostProcess/latent_avg.pt",
    "pretrained_models/ArcFace/backbone_ir50.pth",
    "pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_G.pth",
    "input/*",  # 예시 얼굴 (참고 사진 시험용)
]
EXTRA = [  # (내려받을 곳, 주소, SHA256 앞부분) — 원본 코드가 처음 실행할 때 인터넷에서 받는 것들
    ("pretrained_models/clip/ViT-B-16.pt",  # Blending 체크포인트가 고른 CLIP (clip.load download_root)
     "https://openaipublic.azureedge.net/clip/models/"
     "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
     "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"),
    ("pretrained_models/torch/hub/checkpoints/resnet18-5c106cde.pth",  # BiSeNet 초기화 (TORCH_HOME)
     "https://download.pytorch.org/models/resnet18-5c106cde.pth", "5c106cde"),
]

CUDA_OPS_OFF = 'None if os.environ.get("HAIRFAST_CUDA_OPS") != "1" else load(  # [vi-cpu] CUDA 확장은 원할 때만 빌드'
DEVICE = '"cuda" if torch.cuda.is_available() else "cpu"'
NATIVE_FUSED = '''def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2 ** 0.5):
    if fused is None or input.device.type == "cpu":  # [vi-cpu] PyTorch 기본 연산
        rest_dim = [1] * (input.ndim - bias.ndim - 1)
        return torch.nn.functional.leaky_relu(
            input + bias.view(1, bias.shape[0], *rest_dim), negative_slope=negative_slope) * scale
    return FusedLeakyReLUFunction.apply(input, bias, negative_slope, scale)'''
NATIVE_UPFIRDN = '''def upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0)):
    if upfirdn2d_op is None or input.device.type == "cpu":  # [vi-cpu] PyTorch 기본 연산 (예전 형식: N*C, H, W, 1)
        n, c, h, w = input.shape
        out = upfirdn2d_native(input.reshape(-1, h, w, 1), kernel, up, up, down, down, pad[0], pad[1], pad[0], pad[1])
        return out.reshape(n, c, out.shape[1], out.shape[2])
    out = UpFirDn2d.apply('''

OLD_OPS = ["models/encoder4editing/models/stylegan2/op", "models/FeatureStyleEncoder/pixel2style2pixel/models/stylegan2/op"]
PATCHES = [  # (파일, 원래 글자, 바꿀 글자)
    # StyleGAN2 연산: 기본 복사본은 CPU 분기가 있어서 빌드만 끄고 GPU에서도 기본 연산을 쓰게 한다
    ("models/stylegan2/op/fused_act.py", "fused = load(", "fused = " + CUDA_OPS_OFF),
    ("models/stylegan2/op/fused_act.py", '    if input.device.type == "cpu":\n        rest_dim',
     '    if input.device.type == "cpu" or fused is None:  # [vi-cpu]\n        rest_dim'),
    ("models/stylegan2/op/upfirdn2d.py", "upfirdn2d_op = load(", "upfirdn2d_op = " + CUDA_OPS_OFF),
    ("models/stylegan2/op/upfirdn2d.py", '    if input.device.type == "cpu":\n        out = upfirdn2d_native(',
     '    if input.device.type == "cpu" or upfirdn2d_op is None:  # [vi-cpu]\n        out = upfirdn2d_native('),
    # e4e·FS 인코더 안의 예전 복사본: CPU 분기가 없어서 기본 연산 분기를 넣는다
    *[p for d in OLD_OPS for p in (
        (f"{d}/fused_act.py", "fused = load(", "fused = " + CUDA_OPS_OFF),
        (f"{d}/fused_act.py",
         "def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2 ** 0.5):\n"
         "    return FusedLeakyReLUFunction.apply(input, bias, negative_slope, scale)", NATIVE_FUSED),
        (f"{d}/upfirdn2d.py", "upfirdn2d_op = load(", "upfirdn2d_op = " + CUDA_OPS_OFF),
        (f"{d}/upfirdn2d.py", "from torch.autograd import Function\n",
         "from torch.autograd import Function\nfrom torch.nn import functional as F  # [vi-cpu] upfirdn2d_native가 씀\n"),
        (f"{d}/upfirdn2d.py", "def upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0)):\n    out = UpFirDn2d.apply(",
         NATIVE_UPFIRDN),
    )],
    # CLIP·PostProcess: 'cuda' 고정 → 장치를 따름, CLIP 가중치는 pretrained_models/clip 에서 (서버는 인터넷 없이)
    ("models/Encoders.py", 'self.clip_model, _ = clip.load(clip_model, device="cuda")',
     f'self.clip_model, _ = clip.load(clip_model, device={DEVICE}, download_root="pretrained_models/clip")  # [vi-cpu]'),
    ("models/Encoders.py", 'self.clip_model, _ = clip.load("ViT-B/32", device="cuda")',
     f'self.clip_model, _ = clip.load("ViT-B/32", device={DEVICE}, download_root="pretrained_models/clip")  # [vi-cpu]'),
    ("models/Encoders.py", "map_location=torch.device('cuda'))", f"map_location=torch.device({DEVICE}))  # [vi-cpu]"),
    ("models/Encoders.py", '        if not image_tensor.is_cuda:\n            image_tensor = image_tensor.to("cuda")',
     '        image_tensor = image_tensor.to(next(self.clip_model.parameters()).device)  # [vi-cpu]'),
    # 얼굴 분할(BiSeNet)
    ("models/CtrlHair/external_code/face_parsing/my_parsing_util.py",
     "FaceParsing.bise_net = FaceParsing.bise_net.cuda()", f"FaceParsing.bise_net = FaceParsing.bise_net.to({DEVICE})  # [vi-cpu]"),
    # SEAN: GPU 번호·잡음·평균 스타일 코드
    ("models/sean_codes/models/pix2pix_model.py", "SEAN_OPT = Namespace(name='CelebA-HQ_pretrained', gpu_ids=[0],",
     "SEAN_OPT = Namespace(name='CelebA-HQ_pretrained', gpu_ids=[0] if torch.cuda.is_available() else [],  # [vi-cpu]\n                    "),
    ("models/sean_codes/models/pix2pix_model.py", "style_code_path + '.npy'))).cuda()",
     f"style_code_path + '.npy'))).to({DEVICE})  # [vi-cpu]"),
    ("models/sean_codes/models/networks/normalization.py", "x.shape[2], 1, device='cuda')",
     "x.shape[2], 1, device=x.device)"),  # [vi-cpu] 식 가운데라 줄 끝 표시는 달지 않는다
    # 그 밖의 'cuda' 고정
    ("utils/bicubic.py", "self.cuda = '.cuda' if cuda else ''",
     "self.cuda = '.cuda' if cuda and torch.cuda.is_available() else ''  # [vi-cpu]"),
    ("models/FeatureStyleEncoder/FSencoder.py",
     "config = yaml.load(open(f'{current_dir}/configs/' + opts.config + '.yaml', 'r'), Loader=yaml.FullLoader)\n",
     "config = yaml.load(open(f'{current_dir}/configs/' + opts.config + '.yaml', 'r'), Loader=yaml.FullLoader)\n"
     f"config['device'] = {DEVICE}  # [vi-cpu]\n"),
    ("utils/time.py", "    torch.cuda.current_stream().synchronize()",
     "    if torch.cuda.is_available():  # [vi-cpu]\n        torch.cuda.current_stream().synchronize()"),
    # CPU의 nearest 보간은 정수 텐서를 받지 않는다 (CUDA는 받음). 실수로 바꿔 보간하면 값이 그대로라 결과가 같다
    ("utils/image_utils.py", "        mask = F.interpolate(mask, size=(256, 256), mode='nearest')",
     "        mask = F.interpolate(mask.float(), size=(256, 256), mode='nearest').to(mask.dtype)  # [vi-cpu]"),
    # 추론에 쓰지 않는 무거운 패키지는 없어도 되게 (face_alignment는 numba까지 끌고 옴)
    ("models/encoder4editing/models/psp.py", "import matplotlib\n\nmatplotlib.use('Agg')\n",
     "try:  # [vi-cpu] 그림 백엔드 설정만 해서 matplotlib이 없어도 된다\n    import matplotlib\n    matplotlib.use('Agg')\n"
     "except ImportError:\n    pass\n"),
    ("models/FeatureStyleEncoder/trainer.py", "import face_alignment\n",
     "try:  # [vi-cpu] 학습용. 추론에서는 쓰지 않는다\n    import face_alignment\nexcept ImportError:\n    face_alignment = None\n"),
]


def fetch_code(root: Path) -> None:
    if (root / "hair_swap.py").exists():
        print(f"코드: 이미 있음 ({root})")
        return
    print(f"코드: {CODE_URL} 받는 중")
    data = urllib.request.urlopen(CODE_URL, timeout=300).read()
    n = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():  # 맨 위 폴더(HairFastGAN-<커밋>)를 빼고 풀어 경로를 짧게 한다
            rel = info.filename.split("/", 1)[1] if "/" in info.filename else ""
            if rel and not info.is_dir():
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
                n += 1
    print(f"코드: {n}개 파일 ({COMMIT[:8]})")


def apply_patches(root: Path) -> None:
    done = skipped = 0
    for rel, old, new in PATCHES:
        path = root / rel
        text = path.read_text(encoding="utf-8")
        if new in text:
            skipped += 1
            continue
        if text.count(old) != 1:
            sys.exit(f"패치 실패: {rel}에서 바꿀 곳을 찾지 못했습니다 ({old[:60]!r}). 코드 커밋이 {COMMIT[:8]}인지 확인하세요")
        path.write_text(text.replace(old, new), encoding="utf-8")
        done += 1
    print(f"패치: {done}곳 고침, {skipped}곳은 이미 고쳐져 있음 (전체 {len(PATCHES)}곳)")


def fetch_weights(root: Path) -> None:
    from huggingface_hub import snapshot_download

    print(f"가중치: {HF_REPO} 에서 받는 중 (이미 있는 파일은 건너뜀, 약 6GB)")
    snapshot_download(HF_REPO, local_dir=str(root), allow_patterns=WEIGHTS)
    for rel, url, sha in EXTRA:
        target = root / rel
        if target.exists():
            continue
        print(f"가중치: {url.rsplit('/', 1)[-1]} 받는 중")
        data = urllib.request.urlopen(url, timeout=600).read()
        if not hashlib.sha256(data).hexdigest().startswith(sha):
            sys.exit(f"{rel} 파일 확인(SHA256) 실패")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    missing = [w for w in WEIGHTS + [e[0] for e in EXTRA] if "*" not in w and not (root / w).exists()]
    if missing:
        sys.exit(f"받지 못한 가중치: {missing}")
    size = sum(p.stat().st_size for p in (root / "pretrained_models").rglob("*") if p.is_file()) / 2**30
    print(f"가중치: 준비 완료 ({size:.1f}GB)")


def fetch_cards(root: Path, cards: str, refresh: bool = False) -> None:
    """data/prompts.json의 스타일 id마다 마네킹 카드를 refs/shape/<id>.webp 로 (이미 있으면 refresh일 때만 바꾼다)"""
    import json

    catalog = json.loads((Path(__file__).resolve().parent.parent / "data" / "prompts.json").read_text(encoding="utf-8"))
    ids = [s["id"] for s in catalog.get("styles", [])]
    if not ids:
        sys.exit("data/prompts.json에 styles 목록이 없습니다")
    out = root / "refs" / "shape"
    out.mkdir(parents=True, exist_ok=True)
    got, missing = 0, []
    for sid in ids:
        target = out / f"{sid}.webp"
        if target.exists() and not refresh:
            got += 1
            continue
        try:
            if cards.startswith(("http://", "https://")):
                data = urllib.request.urlopen(f"{cards.rstrip('/')}/{sid}.webp", timeout=60).read()
            else:
                data = (Path(cards).expanduser() / f"{sid}.webp").read_bytes()
        except OSError:
            missing.append(sid)
            continue
        target.write_bytes(data)
        got += 1
    print(f"참고 사진: 스타일 {len(ids)}개 중 {got}개 준비" + (f", 없음: {missing}" if missing else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, type=Path, help="HairFastGAN 폴더 (서버 설정 HAIRFAST_DIR와 같은 곳)")
    ap.add_argument("--cards", help="마네킹 카드가 있는 FE 폴더 또는 FE 서버 주소 (…/images/styles/cards)")
    ap.add_argument("--refresh-cards", action="store_true", help="이미 있는 카드도 다시 받는다 (FE 카드를 고쳤을 때)")
    ap.add_argument("--patch-only", action="store_true")
    args = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "0"  # 서버 이미지는 HF_HUB_OFFLINE=1 이라 받을 때만 끈다
    root = args.dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not args.patch_only:
        fetch_code(root)
    apply_patches(root)
    if not args.patch_only:
        fetch_weights(root)
    if args.cards:
        fetch_cards(root, args.cards, args.refresh_cards)
    print(f"끝: 서버 설정 PAINT_ENGINE=hairfast, HAIRFAST_DIR={root}")


if __name__ == "__main__":
    main()
