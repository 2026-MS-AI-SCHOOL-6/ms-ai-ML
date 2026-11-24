#!/usr/bin/env bash
# 2단계: Blob의 10k 데이터셋을 /mnt에 풀고, Blob의 requirements.txt로 conda 환경 ML(Python 3.12)을 만든다.
#
#   bash 2_unzip.sh             전부. 처음 한 번은 20~30분 (PyTorch·SAM3 설치) → tmux 안에서 실행 권장
#   bash 2_unzip.sh --check     할 일·크기·남은 공간만 보여 준다 (아무것도 바꾸지 않음)
#   bash 2_unzip.sh --no-env    데이터셋만 푼다 (환경은 건너뜀)
#
# 하는 일 (이미 된 것은 건너뛴다. 중간에 끊기면 같은 명령을 다시 실행):
#   1/2 데이터셋  Blob datasets/hairseg-v1-10k/hairseg-v1-10k.tar → SHA256 확인 → /mnt/hairseg-v1-10k (1분 안팎)
#   2/2 환경      conda 환경 ML = Python 3.12(conda-forge) + Blob requirements.txt의 패키지(pip, PyTorch CUDA 12.8 포함)
#                 + SAM3 코드 ~/sam3(데이터 담당과 같은 커밋) + libGL + Jupyter 커널 "Python (ML · T4)"
#                 Blob의 requirements.txt가 바뀌면 다음 실행 때 맞춰 채운다
#   채점 스크립트  Blob tools/eval_methods.py → 이 폴더 (바뀌었을 때만 복사). 끝에 사용법을 보여 준다
# Blob은 읽기만 한다. /mnt는 머신을 끄면 지워진다 → 다시 켜면 이 폴더에서: bash 1_mount.sh && bash 2_unzip.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOUNT="$HERE/miro-data"                            # 1_mount.sh가 붙이는 곳
NAME="hairseg-v1-10k"                              # 팀 데이터셋 (고정)
SRC="$MOUNT/datasets/$NAME/$NAME.tar"
SUMS="$MOUNT/datasets/$NAME/SHA256SUMS"
DEST_ROOT="${DEST_ROOT:-/mnt}"
DEST="$DEST_ROOT/$NAME"                            # hairseg_check_10k.ipynb가 /mnt/hairseg-v1-10k를 읽는다
REQ="$MOUNT/requirements.txt"                      # 팀 환경 패키지 목록 (데이터 담당이 Blob에서 관리)
EVAL_SRC="$MOUNT/tools/eval_methods.py"            # 팀 공용 채점 스크립트 (데이터 담당이 Blob에서 관리)
EVAL_DST="$HERE/eval_methods.py"
ENV_NAME="ML"
KERNEL_NAME="ml"
KERNEL_DISPLAY="Python (ML · T4)"
KERNEL_JSON="$HOME/.local/share/jupyter/kernels/$KERNEL_NAME/kernel.json"
SAM3_DIR="$HOME/sam3"
SAM3_URL="https://github.com/facebookresearch/sam3.git"
SAM3_REF="f1647e8d0c1d280991f4d1b7d974c2704537fe66"   # 데이터 담당 환경과 같은 SAM3 커밋 (2026-11-08)
T4_ENV=(PYTORCH_ALLOC_CONF=expandable_segments:True   # 16GB VRAM에서 메모리 조각화로 생기는 OOM 줄이기
        TORCH_CUDA_ARCH_LIST=7.5)                      # 소스에서 빌드되는 CUDA 확장은 T4(sm_75)용으로만
STAMP=".team-env"                                  # 환경 폴더에 남기는 지문 (requirements.txt + SAM3 커밋). 다르면 다시 채운다
ENV_MIN_GB=20                                      # 새로 설치할 때 필요한 OS 디스크 여유 (PyTorch CUDA 빌드·SAM3·pip 캐시)
GiB=$((1024 * 1024 * 1024))

die() { echo "멈춤: $*" >&2; exit 1; }
human() { awk -v b="$1" 'BEGIN { printf (b >= 1e9 ? "%.2fGB" : "%.1fMB"), (b >= 1e9 ? b / 1e9 : b / 1e6) }'; }
free_bytes() { df -PB1 "$1" 2>/dev/null | awk 'NR == 2 { print $4 }'; }

ensure_dir() {   # /mnt는 root 소유라 처음 한 번 sudo로 만들고 내 것으로 바꾼다 (그 폴더만)
  { mkdir -p -- "$1" 2>/dev/null && [ -w "$1" ]; } && return 0
  { sudo -n mkdir -p -- "$1" && sudo -n chown "$(id -u):$(id -g)" -- "$1"; } || die "$1 를 만들 수 없습니다 (sudo 권한 확인)"
}

step_dataset() {   # 1/2 Blob의 tar → SHA256 확인 → /mnt/hairseg-v1-10k
  if [ -f "$DEST/.unpacked" ]; then
    echo "1/2 데이터셋: 이미 풀려 있습니다 → $DEST ($(cat "$DEST/.unpacked"))"
    return 0
  fi
  if ! mountpoint -q "$MOUNT"; then
    if [ "$CHECK" -eq 1 ]; then echo "1/2 데이터셋: Blob이 붙어 있지 않아 확인하지 못했습니다 ($MOUNT) → 먼저 bash 1_mount.sh"; return 0; fi
    die "Blob이 붙어 있지 않습니다: $MOUNT (이 폴더에서 bash 1_mount.sh 를 먼저 실행하세요)"
  fi
  [ -f "$SRC" ] || die "Blob에 데이터셋이 없습니다: $SRC (데이터 담당에게 알려 주세요)"
  local size need free want got="" rows files t0=$SECONDS
  size=$(stat -L -c %s -- "$SRC")
  need=$((size * 2 + GiB))   # 푼 것 + Blob 캐시(같은 /mnt 디스크) + 여유 1GB
  free=$(free_bytes "$( [ -d "$DEST_ROOT" ] && echo "$DEST_ROOT" || echo / )")
  if [ "$CHECK" -eq 1 ]; then
    echo "1/2 데이터셋: $NAME ($(human "$size")) → $DEST · 필요 약 $(human "$need") · 남은 공간 $(human "$free") → $( [ "$free" -ge "$need" ] && echo 충분 || echo 모자람)"
    return 0
  fi
  [ "$free" -ge "$need" ] || die "공간 부족 ($DEST_ROOT): 남음 $(human "$free"), 필요 약 $(human "$need")"
  echo "1/2 데이터셋: $NAME ($(human "$size")) → $DEST"
  if [ -f "$SUMS" ]; then
    want="$(awk -v f="$NAME.tar" '$2 == f || $2 == "*" f { print $1 }' "$SUMS")"
    got="$(sha256sum -- "$SRC" | awk '{ print $1 }')"
    { [ -n "$want" ] && [ "$want" = "$got" ]; } || die "SHA256이 다릅니다 (Blob에서 읽다가 손상). 다시 실행하고, 또 나오면 데이터 담당에게 알려 주세요"
    echo "  SHA256 확인: 정상"
  else
    echo "  SHA256SUMS가 없어 손상 확인은 건너뜁니다"
  fi
  ensure_dir "$DEST"   # tar 안은 모두 hairseg-v1-10k/ 아래라, 이 폴더만 내 것이면 /mnt 권한 없이 풀린다
  tar -xf "$SRC" -C "$DEST_ROOT" || die "풀기 실패: $SRC → $DEST (같은 명령을 다시 실행하세요)"
  [ -f "$DEST/manifest.csv" ] || die "$DEST/manifest.csv 가 없습니다"
  rows=$(( $(wc -l < "$DEST/manifest.csv") - 1 ))
  files=$(find "$DEST" -type f \( -name '*.jpg' -o -name '*.png' \) | wc -l)
  [ "$files" -eq $((rows * 2)) ] || die "파일 수가 목록과 다릅니다: 목록 ${rows}장이면 사진·마스크 $((rows * 2))개인데 ${files}개 (같은 명령을 다시 실행하세요)"
  echo "$(date '+%Y-%m-%d %H:%M') · ${rows}장 · sha256 ${got:-확인 안 함}" > "$DEST/.unpacked"
  echo "  풀었습니다: ${rows}장 (사진·마스크 ${files}개) · $((SECONDS - t0))초 · 설명 $DEST/README.md"
}

env_prefix() { conda env list 2>/dev/null | awk -v n="$ENV_NAME" '$1 == n { print $NF; exit }'; }
env_stamp() { { cat -- "$REQ"; echo "sam3 $SAM3_REF"; } | sha256sum | awk '{ print $1 }'; }

gpu_check() {   # CUDA 12.8 빌드 PyTorch를 돌릴 수 있는 드라이버인지
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "  주의: GPU가 없습니다 (nvidia-smi 없음). 설치는 되지만 CPU로만 돕니다"
    return 0
  fi
  local name cuda
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null)"
  cuda="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+')"
  echo "  GPU ${name:-?} · 드라이버가 지원하는 CUDA ${cuda:-?}"
  if [ -n "$cuda" ] && [ "${cuda%%.*}" -lt 12 ]; then
    die "드라이버가 CUDA ${cuda}까지만 지원해서 CUDA 12.8 PyTorch를 쓸 수 없습니다. 최신 이미지로 인스턴스를 새로 만드세요"
  fi
}

step_env() {   # 2/2 conda 환경 ML ← Blob requirements.txt
  if [ "$NO_ENV" -eq 1 ]; then echo "2/2 환경: --no-env라 건너뜁니다"; return 0; fi
  command -v conda >/dev/null 2>&1 || die "conda가 없습니다. Azure ML 컴퓨팅 인스턴스의 터미널에서 실행하세요"
  if ! mountpoint -q "$MOUNT"; then
    if [ "$CHECK" -eq 1 ]; then echo "2/2 환경: Blob이 붙어 있지 않아 확인하지 못했습니다 ($MOUNT) → 먼저 bash 1_mount.sh"; return 0; fi
    die "Blob이 붙어 있지 않습니다: $MOUNT (이 폴더에서 bash 1_mount.sh 를 먼저 실행하세요)"
  fi
  [ -f "$REQ" ] || die "Blob에 환경 목록이 없습니다: $REQ (데이터 담당에게 알려 주세요)"
  local prefix stamp free py
  prefix="$(env_prefix)"
  stamp="$(env_stamp)"
  if [ -n "$prefix" ] && [ -f "$KERNEL_JSON" ] && [ "$(cat "$prefix/$STAMP" 2>/dev/null)" = "$stamp" ]; then
    echo "2/2 환경: conda 환경 $ENV_NAME 이 Blob의 requirements.txt와 맞습니다 → 건너뜀 ($prefix)"
    return 0
  fi
  free=$(free_bytes "$HOME")
  if [ "$CHECK" -eq 1 ]; then
    if [ -n "$prefix" ]; then echo "2/2 환경: conda 환경 $ENV_NAME 을 Blob의 requirements.txt에 맞춰 채울 예정 ($prefix)"
    else echo "2/2 환경: conda 환경 $ENV_NAME 새로 설치 예정 (20~30분) · OS 디스크 남은 공간 $(human "$free") (필요 약 ${ENV_MIN_GB}GB)"; fi
    return 0
  fi
  if [ -z "$prefix" ] && [ "$free" -lt $((ENV_MIN_GB * GiB)) ]; then
    die "OS 디스크 공간 부족: 남음 $(human "$free"), 필요 약 ${ENV_MIN_GB}GB (pip cache purge 등으로 비우세요)"
  fi
  echo "2/2 환경: conda 환경 $ENV_NAME ← Blob requirements.txt $([ -n "$prefix" ] && echo "(있는 환경에 맞춰 채움)" || echo "(새로 설치, 처음에는 20~30분)")"
  [ -n "${TMUX:-}" ] || echo "  참고: tmux 밖입니다. 터미널이 끊기면 설치도 멈추니, 그때는 bash 2_unzip.sh 를 다시 실행하세요"
  gpu_check
  if [ -z "$prefix" ]; then   # conda는 Python만 만든다. conda-forge만 쓴다 (Anaconda 기본 채널은 약관 동의 확인에서 멈춤). 패키지는 모두 pip
    conda create -y -q -n "$ENV_NAME" -c conda-forge --override-channels python=3.12 pip || die "conda 환경 $ENV_NAME 을 만들지 못했습니다"
    prefix="$(env_prefix)"
    [ -n "$prefix" ] || die "만든 conda 환경 $ENV_NAME 을 찾지 못했습니다 (conda env list 로 확인하세요)"
  fi
  py="$prefix/bin/python"
  "$py" -c 'import sys; assert sys.version_info[:2] == (3, 12)' 2>/dev/null \
    || die "'$ENV_NAME' 환경의 Python이 3.12가 아닙니다. conda env remove -n $ENV_NAME 으로 지운 뒤 다시 실행하세요"
  "$py" -m pip install -q --upgrade pip
  echo "  패키지: Blob requirements.txt (처음에는 PyTorch 등 몇 GB를 받아 오래 걸림)"
  "$py" -m pip install -r "$REQ" || die "패키지 설치가 끝나지 않았습니다. 같은 명령을 다시 실행하세요 (받은 것은 pip 캐시에서 다시 씀)"
  if ! ldconfig -p 2>/dev/null | grep -q 'libGL\.so\.1'; then
    echo "  OpenCV가 쓰는 시스템 라이브러리 libGL 설치"
    { sudo -n apt-get update -qq && sudo -n apt-get install -y -qq libgl1; } >/dev/null 2>&1 \
      || echo "  libgl1 설치 실패 (sudo 권한 확인). import cv2가 안 되면: sudo apt-get install -y libgl1"
  fi
  if [ ! -d "$SAM3_DIR/.git" ]; then
    { git clone -q "$SAM3_URL" "$SAM3_DIR" && git -C "$SAM3_DIR" checkout -q "$SAM3_REF"; } \
      || die "SAM3 코드를 받지 못했습니다: $SAM3_DIR (그 폴더를 지우고 다시 실행하세요)"
  fi
  echo "  SAM3 코드: $SAM3_DIR (커밋 $(git -C "$SAM3_DIR" rev-parse --short HEAD 2>/dev/null || echo '?'))"
  "$py" -m pip install -q -e "${SAM3_DIR}[notebooks,train]" || die "SAM3 설치가 끝나지 않았습니다. 같은 명령을 다시 실행하세요"
  "$py" -m ipykernel install --user --name "$KERNEL_NAME" --display-name "$KERNEL_DISPLAY" >/dev/null || die "Jupyter 커널을 등록하지 못했습니다"
  "$py" - "$KERNEL_NAME" "${T4_ENV[@]}" <<'EOF' || die "Jupyter 커널 설정(kernel.json)을 쓰지 못했습니다"
import json, os, sys
from jupyter_client.kernelspec import KernelSpecManager

name, pairs = sys.argv[1], sys.argv[2:]
path = os.path.join(KernelSpecManager().get_kernel_spec(name).resource_dir, "kernel.json")
with open(path, encoding="utf-8") as f:
    spec = json.load(f)
spec.setdefault("env", {}).update(p.split("=", 1) for p in pairs)   # 노트북 커널에도 T4용 값
with open(path, "w", encoding="utf-8") as f:
    json.dump(spec, f, ensure_ascii=False, indent=1)
EOF
  conda env config vars set -n "$ENV_NAME" "${T4_ENV[@]}" >/dev/null 2>&1 \
    || echo "  주의: conda 환경 변수(T4용)를 넣지 못했습니다. 터미널에서만 영향이 있고 노트북 커널에는 들어갔습니다"
  "$py" - <<'EOF' || die "설치 확인에 실패했습니다. 위 메시지를 보고 같은 명령을 다시 실행하세요"
import importlib.metadata as md
import sys

import torch
import sam3  # noqa: F401  SAM3 코드가 불러와지는지

print(f"  Python {sys.version.split()[0]} · torch {torch.__version__} (CUDA 빌드 {torch.version.cuda}) · SAM3 {md.version('sam3')}")
if not torch.cuda.is_available():
    print("  GPU를 쓸 수 없습니다 (GPU가 없는 크기이거나 드라이버 문제). CPU로만 돕니다")
    sys.exit(0)
p = torch.cuda.get_device_properties(0)
arch = torch.cuda.get_arch_list()
print(f"  GPU {p.name} · 연산 능력 {p.major}.{p.minor} · VRAM {p.total_memory / 2**30:.1f}GiB · T4(sm_75)용 코드 {'있음' if 'sm_75' in arch else '없음!'}")
x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
(x @ x).sum().item()
print("  fp16 GPU 연산: 정상")
if p.major < 8:
    print("  참고: 이 GPU는 bf16을 지원하지 않습니다. 예제·학습 설정의 bf16은 fp16(또는 fp32)으로 바꾸세요")
EOF
  "$py" -m pip check >/dev/null 2>&1 || echo "  참고: 패키지끼리 버전이 안 맞는 것이 있습니다 → $py -m pip check 로 확인"
  echo "$stamp" > "$prefix/$STAMP"
  echo "  환경 준비 끝: $prefix"
}

step_eval() {   # Blob의 채점 스크립트 → 이 폴더. 크기·수정 시각이 같으면 그대로 둔다 (없어도 멈추지 않음)
  local part
  if [ ! -f "$EVAL_SRC" ]; then
    echo "채점 스크립트: Blob에 없습니다 ($EVAL_SRC) → 건너뜀 (데이터 담당에게 알려 주세요)"
    return 0
  fi
  if [ -f "$EVAL_DST" ] && [ "$(stat -L -c '%s %Y' -- "$EVAL_SRC")" = "$(stat -L -c '%s %Y' -- "$EVAL_DST")" ]; then
    echo "채점 스크립트: Blob 것과 같습니다 → $EVAL_DST"
    return 0
  fi
  if [ "$CHECK" -eq 1 ]; then echo "채점 스크립트: Blob tools/eval_methods.py → $EVAL_DST 복사 예정"; return 0; fi
  part="$EVAL_DST.part"
  if ! cp -- "$EVAL_SRC" "$part" || [ "$(stat -L -c %s -- "$part" 2>/dev/null)" != "$(stat -L -c %s -- "$EVAL_SRC")" ]; then
    rm -f -- "$part"
    echo "채점 스크립트: 복사하지 못했습니다 ($EVAL_SRC). 같은 명령을 다시 실행하세요"
    return 0
  fi
  touch -r "$EVAL_SRC" -- "$part"
  mv -f -- "$part" "$EVAL_DST"
  echo "채점 스크립트: Blob tools/eval_methods.py → $EVAL_DST"
}

eval_usage() {   # 끝에 보여 주는 채점 스크립트 사용법
  [ -f "$EVAL_DST" ] || return 0
  cat <<EOF

채점 스크립트 실행법 (conda activate $ENV_NAME 한 뒤 이 폴더에서):
  python eval_methods.py --pred 마스크폴더 --name 이름                # hairseg 시험 1,000장 채점 (마스크: <id>.png, 머리카락 255)
  python eval_methods.py --pred 마스크폴더 --gt 정답폴더 --name 이름   # 내 데이터셋 채점 (정답과 같은 파일 이름)
  python eval_methods.py --show 실행폴더                              # 저장된 점수 다시 보기
  python eval_methods.py --compare 실행폴더A 실행폴더B                 # 두 실행을 같은 사진끼리 비교
  python eval_methods.py --selftest                                  # 채점 코드 자체 시험
  파이썬에서 모델을 바로 채점: import eval_methods as em; em.evaluate(predict, name="모델")   # predict(사진) → 마스크
  점수 = J&F = (J 영역 IoU + F 경계 F1 ±3px) / 2 · 자세한 설명: python eval_methods.py --help
EOF
}

CHECK=0; NO_ENV=0
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;;
    --no-env) NO_ENV=1 ;;
    -h | --help) sed -n '2,/^set -uo/{/^set -uo/!p}' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "모르는 옵션: $a (--check, --no-env, --help)" ;;
  esac
done
[ "$CHECK" -eq 1 ] && echo "확인만 합니다 (--check, 아무것도 바꾸지 않음)"
step_dataset
step_eval
step_env
[ "$CHECK" -eq 1 ] && exit 0
echo
echo "끝."
echo "- 데이터셋: $DEST (설명 README.md · 확인 노트북 hairseg_check_10k.ipynb는 커널 \"Python 3.8 - AzureML\")"
if [ "$NO_ENV" -eq 0 ]; then
  echo "- 환경: conda activate $ENV_NAME · 노트북 커널 \"$KERNEL_DISPLAY\" · SAM3 코드 $SAM3_DIR"
  echo "- SAM3 가중치 (처음 한 번): huggingface.co/facebook/sam3 에서 접근 요청 → 승인 후 conda activate $ENV_NAME && hf auth login"
  echo "  가중치(약 3.4GB)는 SAM3 모델을 처음 만들 때 받습니다. 미리 받으려면: hf download facebook/sam3 sam3.pt config.json"
fi
if [ -d "$MOUNT/example" ]; then echo "- 예시 사진: $MOUNT/example/ (읽기 전용)"; fi
echo "- 머신을 다시 켜면 이 폴더에서: bash 1_mount.sh && bash 2_unzip.sh"
eval_usage
