#!/usr/bin/env bash
# 2단계: A100 학습 준비 전부 — 디스크 · 파이썬 환경 · 데이터 · 모델 · 분할 · 지시문 값 · 염색 쌍 · 기준 평가 · 점검
#
# 처음 한 번 (새 A100의 빈 폴더. 그 폴더에 local.env와 팀 1_mount.sh를 둔다):
#   MOUNT_NEXT=dev/a100_lora_kit/2_setup.sh bash 1_mount.sh    Blob 붙이기 + 이 파일을 지금 폴더에 "2_unzip.sh"라는 이름으로 받기
#   bash 2_unzip.sh                                         = 이 파일. 키트(lora4b_kit.tgz)를 받아 풀고 아래 단계를 이어 간다
# 그다음부터 (다시 실행하면 끝난 단계는 건너뛴다. 머신을 다시 켠 뒤에도 같은 명령):
#   bash lora4b_kit/2_setup.sh                전부
#   bash lora4b_kit/2_setup.sh --check        어디에 무엇을 할지와 남은 공간만 본다 (아무것도 바꾸지 않음)
#   bash lora4b_kit/2_setup.sh --redo dye     한 단계를 다시 (단계 이름은 아래)
#   bash lora4b_kit/2_setup.sh --smoke        작은 크기로 (작은 GPU에서 키트 점검)
# 단계와 예상 시간 (A100, 추정): disk · env 5분 · data 2분 · models 3분 · index 1분 · segment 15~25분 · embed 3분 · dye 25분 · baseline 5분 · check 5분 → 약 1시간
# 디스크: 큰 것(데이터 · 모델 · 준비물 · 파이썬 환경, 약 60GB)은 NVMe(/nvme). 결과(runs/ · logs/)는 작업 폴더(OS 디스크, 머신을 멈춰도 남음)
#   빈 NVMe는 포맷해서 /nvme에 붙인다 (sudo. yes로 묻는다. 묻지 않으려면 NVME_FORMAT=yes). 다른 디스크를 쓰려면 LORA4B_DISK=/경로
# local.env는 읽지 않는다 (4B 모델은 토큰 없이 받는다). Blob은 읽기만 한다
set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HERE="$(dirname "$SELF")"
KIT_BLOB="${KIT_BLOB:-dev/a100_lora_kit}"

# ---------------------------------------------------------------- 부트스트랩 (2_unzip.sh로 받은 것: 키트 밖에서 실행됨)
if [ ! -f "$HERE/hairlora/__init__.py" ]; then
  die() { echo "$*" >&2; exit 1; }
  W="$HERE"
  B=""
  if [ -n "${BLOB_MOUNT:-}" ]; then [ -d "$BLOB_MOUNT" ] && B="$BLOB_MOUNT"
  else for m in "$W/miro-data" "$(dirname "$W")/miro-data" "$HOME/miro-data"; do
         if mountpoint -q -- "$m" 2>/dev/null; then B="$m"; break; fi; done
  fi
  [ -n "$B" ] || die "Blob이 붙어 있지 않습니다. 먼저 이 폴더에서: MOUNT_NEXT=$KIT_BLOB/2_setup.sh bash 1_mount.sh (또는 BLOB_MOUNT=/붙은/경로)"
  SRC="$B/$KIT_BLOB"
  { [ -f "$SRC/lora4b_kit.tgz" ] && [ -f "$SRC/SHA256SUMS" ]; } || die "Blob에 키트가 없습니다: $SRC/lora4b_kit.tgz · SHA256SUMS"
  want="$(awk '$2 == "lora4b_kit.tgz" || $2 == "*lora4b_kit.tgz" { print $1 }' "$SRC/SHA256SUMS")"
  [ -n "$want" ] || die "SHA256SUMS에 lora4b_kit.tgz 줄이 없습니다: $SRC/SHA256SUMS"
  if [ -f "$W/lora4b_kit/.kit_sha256" ] && [ "$(cat "$W/lora4b_kit/.kit_sha256")" = "$want" ]; then
    echo "키트가 이미 풀려 있습니다: $W/lora4b_kit (sha256 ${want:0:12})"
  else
    mkdir -p "$W/.kit_download"
    echo "키트 받기: $SRC/lora4b_kit.tgz → $W (로컬에 복사한 뒤 확인하고 푼다. Blob 위에서 풀지 않는다)"
    cp -- "$SRC/lora4b_kit.tgz" "$W/.kit_download/lora4b_kit.tgz.part"
    mv -f -- "$W/.kit_download/lora4b_kit.tgz.part" "$W/.kit_download/lora4b_kit.tgz"
    got="$(sha256sum -- "$W/.kit_download/lora4b_kit.tgz" | awk '{ print $1 }')"
    [ "$got" = "$want" ] || die "키트 SHA256이 다릅니다 (복사 중 손상). 같은 명령을 다시 실행하세요"
    old=""
    if [ -d "$W/lora4b_kit" ]; then
      old="$W/lora4b_kit.old-$(date +%Y%m%d-%H%M%S)"
      mv -- "$W/lora4b_kit" "$old"
      echo "옛 키트를 $old 로 옮겼습니다 (kit.env는 새 키트로 가져감)"
    fi
    tar --no-same-owner -xzf "$W/.kit_download/lora4b_kit.tgz" -C "$W"
    if [ -n "$old" ] && [ -f "$old/kit.env" ]; then cp -- "$old/kit.env" "$W/lora4b_kit/kit.env"; fi
    echo "$want" > "$W/lora4b_kit/.kit_sha256"
    rm -rf -- "$W/.kit_download"
    echo "키트를 풀었습니다: $W/lora4b_kit (sha256 ${want:0:12})"
  fi
  export BLOB_MOUNT="$B"
  exec bash "$W/lora4b_kit/2_setup.sh" "$@"
fi

# ---------------------------------------------------------------- 키트 안에서
KIT="$HERE"
W="$(dirname "$KIT")"
source "$KIT/lib.sh"
SMOKE=0
CHECK=0
REDO=""
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1 ;;
    --check) CHECK=1 ;;
    --redo) [ $# -ge 2 ] || die "--redo <단계>"; REDO="$2"; shift ;;
    -h|--help) sed -n '2,17p' "$SELF"; exit 0 ;;
    *) die "모르는 옵션: $1 (bash 2_setup.sh --help)" ;;
  esac
  shift
done
STEPS=(disk env data models index segment embed dye baseline check)
if [ -n "$REDO" ] && [[ " ${STEPS[*]} " != *" $REDO "* ]]; then die "단계 이름: ${STEPS[*]}"; fi
mkdir -p "$W/logs"
if [ "$CHECK" -eq 0 ]; then
  exec > >(tee -a "$W/logs/2_setup.log") 2>&1
  history_log "2_setup.sh start$([ "$SMOKE" -eq 1 ] && echo " --smoke")$([ -n "$REDO" ] && echo " --redo $REDO")"
  trap 'rc=$?; history_log "2_setup.sh end exit $rc"' EXIT
fi
T_ALL=$(date +%s)
echo "=== 2_setup.sh · $(date '+%F %T') · 키트 $KIT · 작업 폴더 $W$([ "$SMOKE" -eq 1 ] && echo " · smoke")"
# 경로: 환경 변수로 직접 준 값(점검용)만 따르고, 나머지는 매번 같은 규칙으로 정한다. 옛 kit.env에서는 결과 폴더(runs)만 이어 쓴다
for k in LORA4B_WORK LORA4B_DATA LORA4B_HF LORA4B_PREP LORA4B_RUNS LORA4B_VENV LORA4B_SEGFORMER; do eval "OV_$k=\"\${$k:-}\""; done
OLD_RUNS=""
OLD_BLOB=""
if [ -f "$KIT/kit.env" ]; then
  OLD_RUNS="$(sed -n '/^LORA4B_RUNS=/{s///p;q}' "$KIT/kit.env" || true)"
  OLD_BLOB="$(sed -n '/^LORA4B_BLOB=/{s///p;q}' "$KIT/kit.env" || true)"
fi
B="${BLOB_MOUNT:-$OLD_BLOB}"
if [ -z "$B" ] || [ ! -d "$B" ]; then B="$(find_blob "$W" || true)"; fi

# ---------------------------------------------------------------- 1 disk
NEED_FORMAT=0
NVME_DEV=""
choose_disk() {
  if [ -n "${LORA4B_DISK:-}" ]; then DISK="$LORA4B_DISK"; return; fi
  if [ -n "${LORA4B_WORK:-}" ] && [ -d "$LORA4B_WORK" ]; then DISK="$(dirname "$LORA4B_WORK")"; return; fi
  if mountpoint -q /nvme 2>/dev/null; then DISK=/nvme; return; fi
  local d rc cands=()
  for d in $(lsblk -dnpo NAME,TYPE 2>/dev/null | awk '$2 == "disk" && $1 ~ /\/nvme/ { print $1 }'); do
    [ -z "$(lsblk -nro MOUNTPOINT "$d" | tr -d '[:space:]')" ] || continue          # 그 디스크와 파티션이 어디에도 안 붙음
    [ "$(lsblk -nro NAME "$d" | wc -l)" -eq 1 ] || continue                           # 파티션 없음
    [ -z "$(lsblk -dno FSTYPE,PTTYPE "$d" | tr -d '[:space:]')" ] || continue          # 파일 시스템 · 파티션 표 없음
    set +e; sudo -n blkid -p "$d" >/dev/null 2>&1; rc=$?; set -e
    [ "$rc" -eq 2 ] && cands+=("$d")                                                   # blkid 2 = 서명 없음(빈 디스크). 그 밖은 건드리지 않음
  done
  if [ "${#cands[@]}" -ge 1 ]; then NVME_DEV="${cands[0]}"; DISK=/nvme; NEED_FORMAT=1; return; fi
  local mp
  mp="$(lsblk -lnpo NAME,MOUNTPOINT 2>/dev/null | awk '$1 ~ /\/nvme/ && NF > 1 { print $2; exit }' || true)"
  if [ -n "$mp" ]; then DISK="$mp"; return; fi
  DISK=/mnt
}
choose_disk
WORK="${LORA4B_WORK:-$DISK/lora4b}"
NEED_GB=$([ "$SMOKE" -eq 1 ] && echo 30 || echo 70)
echo "작업 디스크: $DISK$([ "$NEED_FORMAT" -eq 1 ] && echo " (빈 NVMe $NVME_DEV · $(lsblk -dno SIZE "$NVME_DEV" | tr -d ' ') → 포맷해서 붙일 예정)") · 작업 폴더 $WORK"
RUNS_DIR="${OV_LORA4B_RUNS:-${OLD_RUNS:-$W/runs}}"
echo "결과 폴더(OS 디스크): $RUNS_DIR · 남음 $(human "$(free_bytes "$W")")"
echo "Blob: ${B:-못 찾음} · GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo 없음)"
if [ "$CHECK" -eq 1 ]; then
  [ "$NEED_FORMAT" -eq 1 ] || echo "작업 디스크 남음: $(human "$(free_bytes "$WORK")") (필요 약 ${NEED_GB}GB)"
  for s in "${STEPS[@]}"; do printf '  %-9s %s\n' "$s" "$([ -f "$WORK/stamps/$s.done" ] && echo "끝남 ($(cat "$WORK/stamps/$s.done"))" || echo "할 일")"; done
  exit 0
fi
if [ "$NEED_FORMAT" -eq 1 ]; then
  if [ "${NVME_FORMAT:-}" != "yes" ]; then
    read -r -p "NVMe $NVME_DEV 가 비어 있습니다 (파일 시스템 · 파티션 없음). 포맷해서 /nvme 에 붙일까요? 머신을 멈추면 지워지는 디스크입니다 [yes/no] " ans
    [ "$ans" = "yes" ] || die "멈춤. 다른 디스크를 쓰려면 LORA4B_DISK=/경로 bash $SELF"
  fi
  [ -z "$(sudo -n wipefs -n "$NVME_DEV" 2>/dev/null)" ] || die "$NVME_DEV 에 서명이 있습니다 (wipefs). 포맷하지 않고 멈춥니다"
  sudo -n mkfs.ext4 -q -F -L lora4b "$NVME_DEV"
  sudo -n mkdir -p /nvme
  sudo -n mount -o noatime "$NVME_DEV" /nvme
  sudo -n chown "$(id -u):$(id -g)" /nvme
  echo "NVMe $NVME_DEV 를 /nvme 에 붙였습니다"
fi
ensure_dir "$WORK"
mkdir -p "$WORK/stamps"
free="$(free_bytes "$WORK")"
if [ "$free" -lt $((NEED_GB * GB)) ] && [ ! -f "$WORK/stamps/models.done" ] && [ "${LORA4B_SKIP_SPACE_CHECK:-0}" != "1" ]; then
  die "작업 디스크 공간이 모자랍니다: $WORK 남음 $(human "$free"), 필요 약 ${NEED_GB}GB. 큰 디스크를 LORA4B_DISK=/경로 로 지정하세요 (확인을 건너뛰려면 LORA4B_SKIP_SPACE_CHECK=1)"
fi
# 경로 파일: 정해지자마자 쓴다 (모든 스크립트가 스스로 읽는다). 값은 경로뿐 (비밀 값 없음)
PREP_DEFAULT="$WORK/prep$([ "$SMOKE" -eq 1 ] && echo -smoke || true)"
cat > "$KIT/kit.env" <<EOF
# 2_setup.sh가 $(date '+%F %T')에 씀. 경로만 들어 있다. train.py · eval.py · 3_save.sh가 스스로 읽는다
LORA4B_WORK=$WORK
LORA4B_DATA=${OV_LORA4B_DATA:-$WORK/hairstyle-v1}
LORA4B_HF=${OV_LORA4B_HF:-$WORK/hf}
LORA4B_PREP=${OV_LORA4B_PREP:-$PREP_DEFAULT}
LORA4B_RUNS=$RUNS_DIR
LORA4B_VENV=${OV_LORA4B_VENV:-$WORK/venv}
LORA4B_SEGFORMER=${OV_LORA4B_SEGFORMER:-$WORK/models/segformer-b5_hairseg_ep15_best.pt}
LORA4B_BLOB=$B
EOF
unset LORA4B_DATA LORA4B_HF LORA4B_PREP LORA4B_RUNS LORA4B_VENV LORA4B_SEGFORMER LORA4B_WORK LORA4B_BLOB
read_kit_env
mkdir -p "$LORA4B_RUNS"
echo "경로 파일: $KIT/kit.env"
sed -n '2,20p' "$KIT/kit.env" | sed 's/^/  /'
PY="$LORA4B_VENV/bin/python"
cd "$KIT"                      # 파이썬 단계(python -m hairlora.…)는 키트 폴더에서 실행한다
export PYTHONUNBUFFERED=1 LORA4B_NO_REEXEC=1
SMOKE_ARG=()
[ "$SMOKE" -eq 1 ] && SMOKE_ARG=(--smoke)

step() {   # step <이름> <설명>: 끝난 표시가 있으면 건너뛴다 (--redo면 다시)
  local name="$1"
  if [ "$REDO" = "$name" ]; then rm -f "$WORK/stamps/$name.done"; fi
  if [ -f "$WORK/stamps/$name.done" ]; then
    echo "--- $name: 이미 끝남 ($(cat "$WORK/stamps/$name.done")) · 다시 하려면 --redo $name"
    return 1
  fi
  echo "--- $name: $2 · $(date '+%T')"
  T_STEP=$(date +%s)
  return 0
}
done_step() {
  echo "$(date '+%F %T') · $(($(date +%s) - T_STEP))초" > "$WORK/stamps/$1.done"
  echo "--- $1: 끝 · $(($(date +%s) - T_STEP))초"
  history_log "2_setup.sh step $1 done $(($(date +%s) - T_STEP))s"
}

# ---------------------------------------------------------------- 2 env
if step env "파이썬 환경 (torch 2.10 cu128 + requirements.txt)"; then
 if [ "$LORA4B_VENV" != "$WORK/venv" ] && [ -x "$PY" ]; then
  echo "밖에서 정한 파이썬 환경을 그대로 씁니다 (설치하지 않음): $LORA4B_VENV"
  "$PY" -c "import diffusers, peft, torch, transformers, cv2, pandas, pyarrow; print('확인:', torch.__version__, diffusers.__version__, transformers.__version__, peft.__version__)"
 else
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi가 없습니다. GPU 드라이버가 깔린 머신인지 확인하세요"
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk -F. 'NR == 1 { print $1; exit }' || true)"
  [ "${drv:-0}" -ge 570 ] || echo "주의: 드라이버 $drv — CUDA 12.8용 torch는 570 이상이 필요합니다"
  export UV_CACHE_DIR="$WORK/uv-cache" PIP_CACHE_DIR="$WORK/pip-cache"
  UV="$(command -v uv || true)"
  for c in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do [ -n "$UV" ] || { [ -x "$c" ] && UV="$c"; }; done
  if [ -z "$UV" ]; then   # 우분투 기본 파이썬은 venv 모듈이 없을 수 있다 → uv를 받는다 (파이썬까지 받아 준다)
    echo "uv 설치 (사용자 폴더 ~/.local/bin, sudo 없음)"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh >/dev/null       # ~/.bashrc는 고치지 않는다
    UV="$HOME/.local/bin/uv"
    [ -x "$UV" ] || die "uv를 설치하지 못했습니다. 인터넷 연결을 확인하세요"
  fi
  [ -x "$PY" ] || "$UV" venv --python 3.12 "$LORA4B_VENV"
  "$UV" pip install --python "$PY" "torch==2.10.0" --index-url https://download.pytorch.org/whl/cu128
  "$UV" pip install --python "$PY" -r "$KIT/requirements.txt"
  "$PY" - <<'EOF'
import diffusers, peft, torch, transformers
assert torch.cuda.is_available(), "torch가 GPU를 못 봅니다 (드라이버 · CUDA 판 확인)"
cap = torch.cuda.get_device_capability()
print(f"준비됨: torch {torch.__version__} · diffusers {diffusers.__version__} · peft {peft.__version__} · transformers {transformers.__version__} · "
      f"GPU {torch.cuda.get_device_name(0)} {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f}GiB · {'bf16' if cap[0] >= 8 else 'fp16 (점검용)'}")
EOF
 fi
  done_step env
fi
[ -x "$PY" ] || die "파이썬 환경이 없습니다: $PY (bash $SELF --redo env)"

# ---------------------------------------------------------------- 3 data
if step data "데이터셋 hairstyle-v1 (Blob → 작업 디스크, SHA256 확인 뒤 풀기)"; then
  DEST="$LORA4B_DATA"
  if [ -f "$DEST/manifest.csv" ] && [ -f "$DEST/lora/vocab.json" ] && [ ! -f "$DEST/.unpacked" ]; then
    echo "이미 있는 데이터셋을 씁니다: $DEST (Blob에서 받지 않음)"
  else
    [ -n "$B" ] || die "Blob을 찾지 못했습니다 (BLOB_MOUNT=/붙은/경로)"
    SRC="$B/datasets/hairstyle-v1/hairstyle-v1.tar"
    SUMS="$B/datasets/hairstyle-v1/SHA256SUMS"
    [ -f "$SRC" ] || die "Blob에 데이터셋이 없습니다: $SRC"
    want="$(awk '$2 == "hairstyle-v1.tar" || $2 == "*hairstyle-v1.tar" { print $1 }' "$SUMS" 2>/dev/null || true)"
    have="$(grep -oE 'sha256 [0-9a-f]{64}' "$DEST/.unpacked" 2>/dev/null | awk '{ print $2 }' || true)"
    if [ -n "$have" ] && { [ -z "$want" ] || [ "$have" = "$want" ]; }; then
      echo "이미 풀려 있습니다: $DEST (sha256 ${have:0:12})"
    else
      [ -z "$have" ] || die "Blob에 새 판이 있습니다 (풀린 판 ${have:0:12} · Blob ${want:0:12}). 옛 판을 지운 뒤 다시: rm -rf $DEST"
      mkdir -p "$DEST/.download"
      tarf="$DEST/.download/hairstyle-v1.tar"
      echo "Blob → 디스크 복사 $(human "$(stat -L -c %s -- "$SRC")") (몇 분 걸릴 수 있습니다)"
      cp -- "$SRC" "$tarf.part" && mv -f -- "$tarf.part" "$tarf"
      got="$(sha256sum -- "$tarf" | awk '{ print $1 }')"
      if [ -n "$want" ] && [ "$got" != "$want" ]; then rm -f -- "$tarf"; die "SHA256이 다릅니다 (복사 중 손상). 다시 실행하세요"; fi
      tar --no-same-owner -xf "$tarf" -C "$DEST" --strip-components=1
      rm -rf -- "$DEST/.download"
      { [ -f "$DEST/manifest.csv" ] && [ -f "$DEST/lora/vocab.json" ]; } || die "풀었는데 manifest.csv · lora/vocab.json이 없습니다 (Blob 판 확인)"
      echo "$(date '+%F %T') · sha256 $got" > "$DEST/.unpacked"
      echo "풀었습니다: $DEST (sha256 ${got:0:12}$([ "$got" = "$want" ] && echo " · 정상"))"
    fi
  fi
  done_step data
fi

# ---------------------------------------------------------------- 4 models
if step models "모델: FLUX.2 klein 기본판 4B(학습) · 증류판 4B(평가 · 염색 쌍 · 지시문 값) · SegFormer"; then
  "$PY" -m hairlora.prep download
  if [ -f "$LORA4B_SEGFORMER" ]; then
    echo "SegFormer: 있는 파일을 씁니다 → $LORA4B_SEGFORMER"
  else
    [ -n "$B" ] || die "Blob을 찾지 못했습니다 (BLOB_MOUNT=/붙은/경로)"
    SF="$B/$KIT_BLOB/segformer-b5_hairseg_ep15_best.pt"
    [ -f "$SF" ] || die "Blob에 SegFormer 가중치가 없습니다: $SF"
    mkdir -p "$(dirname "$LORA4B_SEGFORMER")"
    cp -- "$SF" "$LORA4B_SEGFORMER.part"
    want="$(awk '$2 ~ /segformer-b5_hairseg_ep15_best\.pt$/ { print $1 }' "$B/$KIT_BLOB/SHA256SUMS")"
    got="$(sha256sum -- "$LORA4B_SEGFORMER.part" | awk '{ print $1 }')"
    if [ -n "$want" ] && [ "$got" != "$want" ]; then rm -f -- "$LORA4B_SEGFORMER.part"; die "SegFormer SHA256이 다릅니다. 다시 실행하세요"; fi
    mv -f -- "$LORA4B_SEGFORMER.part" "$LORA4B_SEGFORMER"
    echo "SegFormer: $LORA4B_SEGFORMER ($(human "$(stat -c %s "$LORA4B_SEGFORMER")") · sha256 ${got:0:12})"
  fi
  done_step models
fi

# ---------------------------------------------------------------- 5~8 준비 (파이썬)
if step index "학습 · 검증 목록과 염색 쌍 후보"; then "$PY" -m hairlora.prep index "${SMOKE_ARG[@]}"; done_step index; fi
if step segment "SegFormer로 학습 · 검증 사진의 머리카락 계산 (A100 15~25분 예상)"; then "$PY" -m hairlora.prep segment "${SMOKE_ARG[@]}"; done_step segment; fi
if step embed "지시문 값 미리 계산 (글 인코더 Qwen3-4B)"; then "$PY" -m hairlora.prep embed "${SMOKE_ARG[@]}"; done_step embed; fi
if step dye "염색 쌍 만들기 (기본 증류판 4B로 염색 → 모양 · 색으로 거르기. A100 약 25분 예상)"; then "$PY" -m hairlora.prep dye "${SMOKE_ARG[@]}"; done_step dye; fi

# ---------------------------------------------------------------- 9 baseline
EVAL_SET=$([ "$SMOKE" -eq 1 ] && echo smoke || echo full)
if step baseline "기본 모델(LoRA 없음) 평가 = 같은 GPU 기준값 ($EVAL_SET 세트)"; then
  "$PY" "$KIT/eval.py" --base --set "$EVAL_SET"
  done_step baseline
fi

# ---------------------------------------------------------------- 10 check
if step check "점검 그림 · 숫자 + 12스텝 학습 점검 (저장 · 이어 하기 · 저장본 평가까지)"; then
  "$PY" -m hairlora.prep check "${SMOKE_ARG[@]}"
  "$PY" "$KIT/train.py" --smoke --fresh
  done_step check
fi

echo "=== 준비 끝 · $(( ($(date +%s) - T_ALL) / 60 ))분 · $(date '+%F %T')"
echo "볼 것: $LORA4B_PREP/check/style_pairs.jpg · dye_pairs.jpg · check.json · $LORA4B_PREP/dye/train/report.json · $LORA4B_RUNS/lora4b/eval/base-$EVAL_SET/"
echo "다음 (학습, A100 약 3.3시간 예상. 접속이 끊겨도 계속 돌게):"
echo "  cd $KIT && nohup python train.py >> $W/logs/train.log 2>&1 &   →   tail -f $W/logs/train.log"
echo "  속도부터 보려면: python train.py --max-steps 200 (같은 결과 폴더라 본 학습이 201스텝부터 이어 간다)"
