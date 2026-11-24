# 키트의 셸 스크립트들이 같이 쓰는 함수 (직접 실행하지 않는다: source "$KIT/lib.sh")
# KIT(키트 폴더)와 W(작업 폴더 = 키트의 한 단계 위)는 부르는 스크립트가 정한다.

GB=1000000000

die() { echo "$*" >&2; exit 1; }
human() { numfmt --to=iec --suffix=B "$1" 2>/dev/null || echo "${1}B"; }

free_bytes() {   # 아직 없는 폴더면 있는 윗폴더의 디스크를 본다
  local p="$1"
  while [ ! -d "$p" ]; do p="$(dirname "$p")"; done
  df -P -B1 "$p" | awk 'NR == 2 { print $4 }'
}

ensure_dir() {   # /mnt · /nvme는 보통 root 소유라 처음 한 번 sudo로 그 폴더만 만들고 내 것으로 바꾼다
  { mkdir -p -- "$1" 2>/dev/null && [ -w "$1" ]; } && return 0
  { sudo -n mkdir -p -- "$1" && sudo -n chown "$(id -u):$(id -g)" -- "$1"; } \
    || die "$1 를 만들 수 없습니다 (sudo 권한 확인, 또는 쓸 수 있는 큰 디스크를 LORA4B_DISK=/경로 로 지정)"
}

find_blob() {   # Blob(miro-data)이 붙은 곳: BLOB_MOUNT → <작업 폴더>/miro-data → 한 단계 위 → ~/miro-data
  local m
  if [ -n "${BLOB_MOUNT:-}" ]; then
    [ -d "$BLOB_MOUNT" ] && { echo "$BLOB_MOUNT"; return 0; }
    return 1
  fi
  for m in "$1/miro-data" "$(dirname "$1")/miro-data" "$HOME/miro-data"; do
    if mountpoint -q -- "$m" 2>/dev/null; then echo "$m"; return 0; fi
  done
  return 1
}

read_kit_env() {   # kit.env(경로만)를 셸 변수로. 환경 변수에 이미 있으면 그것이 먼저
  local line key val
  [ -f "$KIT/kit.env" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    [[ "$line" =~ ^(LORA4B_[A-Z]+)=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[2]}"
    [ -n "${!key:-}" ] && continue
    printf -v "$key" '%s' "$val"
    export "${key?}"
  done < "$KIT/kit.env"
}

history_log() {   # 작업 내역: 무엇을 언제 실행했고 어떻게 끝났는지 (3_save.sh가 묶는다)
  mkdir -p "$W/logs"
  printf '%s\t%s\t%s\n' "$(date '+%F %T')" "$(hostname)" "$*" >> "$W/logs/history.tsv"
}
