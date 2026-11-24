#!/usr/bin/env bash
# 3단계: 학습 결과를 한 파일로 묶는다 (작업 내역 · 로그 · 평가 · LoRA 가중치). Blob에 올리는 것은 따로 허락받고
#   bash lora4b_kit/3_save.sh                  묶기만 (작업 폴더 results/에. 크기를 보여 줌)
#   bash lora4b_kit/3_save.sh --upload         묶은 뒤 Blob에 올릴 크기와 대략의 비용만 보여 줌 (올리지 않음)
#   bash lora4b_kit/3_save.sh --upload --yes   Blob miro-data/dev/a100_lora_kit/results/<날짜-시각>/ 에 올림
#   선택: --name lora4b (학습 이름, 기본 config.json의 name) · --with-state (이어서 학습할 상태 train_state.pt 2.3GB도. 다른 머신에서 이어 하려면)
# 묶는 것: LoRA 저장본 전부(lora/) · train_log.csv · train_setup.json · 평가(eval/) · 로그(logs/: 2_setup · train · 작업 내역 history.tsv)
#          준비 숫자(index_info · 염색 쌍 색별 표 · 점검 그림) · 설정(config.json · kit.env 경로) · 환경 정보(패키지 판 · GPU · 디스크) · SHA256SUMS
# 묶지 않는 것: local.env · 토큰 · 모델 원본 · 데이터셋 · 지시문 값(다시 만들 수 있음)
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="$(dirname "$KIT")"
source "$KIT/lib.sh"
UPLOAD=0
YES=0
STATE=0
NAME=""
while [ $# -gt 0 ]; do
  case "$1" in
    --upload) UPLOAD=1 ;;
    --yes) YES=1 ;;
    --with-state) STATE=1 ;;
    --name) [ $# -ge 2 ] || die "--name <학습 이름>"; NAME="$2"; shift ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "모르는 옵션: $1" ;;
  esac
  shift
done
read_kit_env
[ -n "${LORA4B_RUNS:-}" ] || die "kit.env가 없습니다. 먼저 bash 2_setup.sh"
PY="${LORA4B_VENV:-}/bin/python"
[ -n "$NAME" ] || NAME="$(sed -n '/"name":/{s/.*"name": *"\([^"]*\)".*/\1/p;q}' "$KIT/config.json" || true)"
RUN="$LORA4B_RUNS/$NAME"
[ -d "$RUN" ] || die "학습 폴더가 없습니다: $RUN"
history_log "3_save.sh start name=$NAME upload=$UPLOAD yes=$YES state=$STATE"
STAMP="$(date +%Y%m%d-%H%M)"
OUT="$W/results"
mkdir -p "$OUT"
STAGE="$OUT/.stage-$STAMP"
PKG="lora4b_result_$STAMP"
mkdir -p "$STAGE/$PKG"
D="$STAGE/$PKG"

# 학습 결과 (하드링크라 공간을 거의 쓰지 않는다. 안 되면 복사)
link() { cp -al -- "$1" "$2" 2>/dev/null || cp -a -- "$1" "$2"; }
mkdir -p "$D/run"
for it in lora eval train_log.csv train_setup.json; do
  if [ -e "$RUN/$it" ]; then link "$RUN/$it" "$D/run/"; fi
done
if [ "$STATE" -eq 1 ] && [ -f "$RUN/train_state.pt" ]; then link "$RUN/train_state.pt" "$D/run/"; fi
if [ -d "$LORA4B_RUNS/$NAME-smoke" ]; then   # 2_setup.sh의 12스텝 점검 (가중치는 빼고 기록만)
  mkdir -p "$D/smoke"
  for it in train_log.csv train_setup.json eval; do if [ -e "$LORA4B_RUNS/$NAME-smoke/$it" ]; then cp -a -- "$LORA4B_RUNS/$NAME-smoke/$it" "$D/smoke/"; fi; done
fi
# 로그 · 작업 내역
if [ -d "$W/logs" ]; then cp -a -- "$W/logs" "$D/logs"; fi
# 준비 숫자 · 점검 그림
P="${LORA4B_PREP:-}"
if [ -n "$P" ] && [ -d "$P" ]; then
  mkdir -p "$D/prep"
  for f in index_info.json check dye/train/report.json dye/val/report.json dye/train/pairs.parquet dye/val/pairs.parquet; do
    if [ -e "$P/$f" ]; then mkdir -p "$D/prep/$(dirname "$f")"; cp -a -- "$P/$f" "$D/prep/$f"; fi
  done
fi
# 설정 · 환경 정보 (비밀 값 없음: kit.env는 경로뿐)
mkdir -p "$D/env"
cp -a -- "$KIT/config.json" "$D/env/"
cp -a -- "$KIT/kit.env" "$D/env/" 2>/dev/null || true
[ -f "$KIT/.kit_sha256" ] && cp -a -- "$KIT/.kit_sha256" "$D/env/kit_sha256.txt"
{
  echo "date: $(date '+%F %T %Z') · host: $(hostname)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
  echo; df -h "$W" "${LORA4B_WORK:-/}" 2>/dev/null || true
} > "$D/env/machine.txt"
if [ -x "$PY" ]; then "$PY" -m pip freeze > "$D/env/pip_freeze.txt" 2>/dev/null || "$PY" -c "import importlib.metadata as m; print('\n'.join(sorted(f'{d.name}=={d.version}' for d in m.distributions())))" > "$D/env/pip_freeze.txt" || true; fi
# 혹시 섞인 비밀 파일 확인 (있으면 멈춘다)
bad="$(find "$D" \( -name 'local.env' -o -name '*.yaml' -o -name '*token*' -o -name '.env' \) -print -quit 2>/dev/null || true)"
[ -z "$bad" ] || { rm -rf -- "$STAGE"; die "묶음에 비밀 파일로 보이는 것이 있어 멈춥니다: $bad"; }
# 목록 · SHA256
(cd "$D" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
n_files="$(wc -l < "$D/SHA256SUMS")"
raw="$(du -sbL -- "$D" | awk '{ print $1 }')"
# 묶기 (zstd가 있으면 여러 코어로 빠르게, 없으면 gzip -1). LoRA 가중치는 거의 줄지 않는다
if command -v zstd >/dev/null 2>&1; then ARC="$OUT/$PKG.tar.zst"; tar -C "$STAGE" -cf - "$PKG" | zstd -q -T0 -3 -o "$ARC"
else ARC="$OUT/$PKG.tar.gz"; tar -C "$STAGE" -cf - "$PKG" | gzip -1 > "$ARC"; fi
rm -rf -- "$STAGE"
(cd "$OUT" && sha256sum -- "$(basename "$ARC")" > "$(basename "$ARC").sha256")
size="$(stat -c %s -- "$ARC")"
echo "묶음: $ARC · $(human "$size") (풀면 $(human "$raw") · 파일 $n_files개)"
echo "  LoRA 저장본: $(ls "$RUN/lora" 2>/dev/null | tr '\n' ' ')"
history_log "3_save.sh packed $(basename "$ARC") $size bytes"
[ "$UPLOAD" -eq 1 ] || { echo "Blob에 올리려면: bash $KIT/3_save.sh --upload (크기 · 비용 확인) → --upload --yes"; exit 0; }

# Blob 올리기: 크기와 대략의 비용을 먼저 보여 준다
B="${LORA4B_BLOB:-}"
{ [ -n "$B" ] && [ -d "$B" ]; } || B="$(find_blob "$W" || true)"
[ -n "$B" ] || die "Blob이 붙어 있지 않습니다 (팀 1_mount.sh, 또는 BLOB_MOUNT=/경로)"
DEST="$B/${KIT_BLOB:-dev/a100_lora_kit}/results/$STAMP"
mb=$((size / 1048576))
ops=$((2 + mb / 8 + 1))     # 큰 파일은 8~16MB 블록으로 나뉘어 올라간다 → 쓰기 요청 수 (많게 잡음)
awk -v ops="$ops" -v gb="$(awk -v b="$size" 'BEGIN { print b / 1e9 }')" -v dest="$DEST" 'BEGIN {
  printf "올릴 곳: %s\n크기: %.2f GB · 쓰기 요청 약 %d건\n대략의 비용 (Hot · LRS 기준, 지역에 따라 다름): 쓰기 약 %.3f달러(1만 건당 약 0.065달러) + 보관 월 약 %.2f달러(GB당 약 0.02달러)\n", dest, gb, ops, ops / 10000 * 0.065, gb * 0.02 }'
if [ "$YES" -ne 1 ]; then echo "올리려면: bash $KIT/3_save.sh --upload --yes  (같은 결과를 다시 묶어 올립니다)"; exit 0; fi
[ -w "$B" ] || die "Blob이 읽기 전용으로 붙어 있습니다 (쓰기 권한이 있는 연결로 다시 붙이세요)"
mkdir -p -- "$DEST"
cp -- "$ARC" "$DEST/" && cp -- "$ARC.sha256" "$DEST/"
echo "올렸습니다: $DEST/$(basename "$ARC")"
history_log "3_save.sh uploaded $(basename "$ARC") → $DEST"
echo "결과를 옮긴 뒤에는 머신을 멈추세요 (A100 시간당 약 4.96달러 · NVMe는 멈추면 지워짐 · 결과 폴더 $LORA4B_RUNS 는 OS 디스크에 남음)"
