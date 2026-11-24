#!/usr/bin/env bash
# 1단계: Blob 컨테이너(miro-data)를 지금 폴더에 붙이고(BlobFuse2), 다음 단계 스크립트(2_unzip.sh)를 지금 폴더로 복사한다.
#
#   bash 1_mount.sh              붙이기 + 2_unzip.sh 복사. 머신을 켤 때마다 한 번 (이미 붙어 있으면 복사만 확인)
#   bash 1_mount.sh --check      어디에 어떻게 붙일지만 보여 준다 (비밀 값은 보여 주지 않음)
#   bash 1_mount.sh --unmount    떼기
#   bash 1_mount.sh --install    BlobFuse2 설치 (없을 때만. sudo 필요, Azure ML 컴퓨팅 인스턴스에는 보통 이미 있음)
#
# 실행하면 지금 폴더에 생기는 것:
#   miro-data/      Blob 컨테이너 (팀원 SAS는 읽기·목록 권한이라 읽기 전용으로 붙음)
#   2_unzip.sh      다음 단계 (Blob 맨 위의 2_unzip.sh 복사본. Blob 것이 바뀌면 다시 받음) → bash 2_unzip.sh
#
# 설정은 local.env에서 읽는다 (지금 폴더 → 이 파일 폴더 순, 이미 있는 환경 변수가 먼저).
#   팀원:        BLOB_SAS_URL=<데이터 담당이 준 Blob SAS URL>                → 읽기 전용
#   데이터 담당:  BLOB_CONNECTION_STRING=<key1 연결 문자열> + BLOB_CONTAINER   → 읽기·쓰기
#   키 없이:      BLOB_ACCOUNT_URL + BLOB_AUTH=cli(az login) 또는 mi(관리 ID) + BLOB_CONTAINER
#   선택:         MOUNT_READONLY · MOUNT_CACHE_MB(기본 51200) · MOUNT_CACHE_ROOT(기본 /mnt/blobfuse2cache) · MOUNT_NEXT(Blob 안 경로, 기본 2_unzip.sh)
# 붙는 곳은 언제나 <지금 폴더>/<컨테이너 이름>이다 (MOUNT_DIR은 쓰지 않음). 캐시는 /mnt(빠른 임시 디스크)에 붙는 곳마다 따로 둔다.
# local.env에는 비밀 값이 들어간다. chmod 600으로 내 홈 폴더에 두고, Git·채팅·~/cloudfiles(작업 영역 공유 폴더)에는 올리지 않는다.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF_DIR="$HOME/.blobfuse2"
NEXT="2_unzip.sh"   # 지금 폴더에 둘 다음 단계 스크립트 (Blob의 MOUNT_NEXT, 기본 맨 위 2_unzip.sh에서 복사)
ENV_FILES=()

die() { echo "$*" >&2; exit 1; }

read_env() {   # local.env를 셸로 실행하지 않고 KEY=VALUE만 읽는다 (연결 문자열의 ;, SAS의 & 때문). Blob 관련 항목만
  local file="$1" line key val
  [ -f "$file" ] || return 0
  ENV_FILES+=("$file")
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    [[ "$line" == "export "* ]] && line="${line#export }"
    [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
    key="${line%%=*}"; val="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    val="${val#"${val%%[![:space:]]*}"}"; val="${val%"${val##*[![:space:]]}"}"
    if [ "${#val}" -ge 2 ] && { [[ "$val" == \"*\" ]] || [[ "$val" == \'*\' ]]; }; then val="${val:1:${#val}-2}"; fi
    [[ "$key" =~ ^(BLOB_[A-Z_]+|MOUNT_[A-Z_]+|AZURE_STORAGE_CONNECTION_STRING|DEFAULT_IDENTITY_CLIENT_ID)$ ]] || continue
    [ -n "$val" ] || continue
    [ -n "${!key:-}" ] && continue
    printf -v "$key" '%s' "$val"
    export "${key?}"
  done < "$file"
}

resolve() {   # local.env 값 → ACCOUNT CONTAINER MODE SECRET RO DIR CACHE CACHE_MB CONF SOURCE NEXT_SRC
  ACCOUNT="" CONTAINER="" MODE="" SECRET="" APPID="" SOURCE=""
  local conn="${BLOB_CONNECTION_STRING:-${AZURE_STORAGE_CONNECTION_STRING:-}}"
  if [ -n "${MOUNT_KEY:-}" ] || [ -n "${MOUNT_SAS:-}" ]; then
    if [ -n "${MOUNT_KEY:-}" ] && [ -n "${MOUNT_SAS:-}" ]; then die "local.env에 MOUNT_KEY와 MOUNT_SAS 중 하나만 넣으세요"; fi
    ACCOUNT="${MOUNT_ACCOUNT:-}"; CONTAINER="${MOUNT_CONTAINER:-}"
    if [ -n "${MOUNT_KEY:-}" ]; then MODE=key; SECRET="$MOUNT_KEY"; else MODE=sas; SECRET="${MOUNT_SAS#\?}"; fi
    SOURCE="MOUNT_$([ "$MODE" = key ] && echo KEY || echo SAS)"
    if [ -z "$ACCOUNT" ] || [ -z "$CONTAINER" ]; then die "MOUNT_KEY·MOUNT_SAS를 쓰면 MOUNT_ACCOUNT와 MOUNT_CONTAINER도 넣으세요"; fi
  elif [ -n "${BLOB_SAS_URL:-}" ]; then
    [[ "$BLOB_SAS_URL" == *\?* ]] || die "BLOB_SAS_URL에 SAS(?sv=...)가 없습니다. 받은 'Blob SAS URL'을 통째로 넣으세요"
    local base="${BLOB_SAS_URL%%\?*}" host path
    SECRET="${BLOB_SAS_URL#*\?}"; MODE=sas; SOURCE="BLOB_SAS_URL"
    host="${base#*://}"; path="${host#*/}"; host="${host%%/*}"
    [ "$path" = "$host" ] && path=""
    ACCOUNT="${host%%.*}"; CONTAINER="${path%%/*}"
    if [ -z "$CONTAINER" ]; then
      CONTAINER="${MOUNT_CONTAINER:-${BLOB_CONTAINER:-}}"
    elif [ -n "${MOUNT_CONTAINER:-}" ] && [ "$MOUNT_CONTAINER" != "$CONTAINER" ]; then
      die "BLOB_SAS_URL은 '$CONTAINER' 컨테이너용이라 '$MOUNT_CONTAINER'를 붙일 수 없습니다"
    fi
  elif [ -n "$conn" ]; then
    local part k v key="" sas="" endpoint="" parts
    IFS=';' read -ra parts <<< "$conn"
    for part in "${parts[@]}"; do
      k="${part%%=*}"; v="${part#*=}"
      case "$k" in
        AccountName) ACCOUNT="$v" ;;
        AccountKey) key="$v" ;;
        SharedAccessSignature) sas="$v" ;;
        BlobEndpoint) endpoint="$v" ;;
      esac
    done
    if [ -z "$ACCOUNT" ] && [ -n "$endpoint" ]; then ACCOUNT="${endpoint#*://}"; ACCOUNT="${ACCOUNT%%.*}"; fi
    if [ -n "$key" ]; then MODE=key; SECRET="$key"
    elif [ -n "$sas" ]; then MODE=sas; SECRET="${sas#\?}"
    else die "연결 문자열에 AccountKey가 없습니다. 포털 '액세스 키'의 key1 '연결 문자열'을 통째로 넣으세요"; fi
    CONTAINER="${MOUNT_CONTAINER:-${BLOB_CONTAINER:-}}"; SOURCE="BLOB_CONNECTION_STRING"
  elif [ -n "${BLOB_ACCOUNT_URL:-}" ]; then
    local host="${BLOB_ACCOUNT_URL#*://}"; host="${host%%/*}"
    ACCOUNT="${host%%.*}"; CONTAINER="${MOUNT_CONTAINER:-${BLOB_CONTAINER:-}}"
    case "${BLOB_AUTH:-}" in
      cli) MODE=azcli ;;
      mi) MODE=msi; APPID="${DEFAULT_IDENTITY_CLIENT_ID:-}" ;;
      *) die "BLOB_ACCOUNT_URL로 붙이려면 local.env에 BLOB_AUTH=cli(az login) 또는 BLOB_AUTH=mi(관리 ID)를 넣으세요" ;;
    esac
    SOURCE="BLOB_ACCOUNT_URL + BLOB_AUTH=$BLOB_AUTH"
  else
    local where="${ENV_FILES[*]:-없음 (지금 폴더 $PWD 에 local.env가 없음)}"
    die "Blob 설정이 없습니다 (읽은 local.env: $where). 받은 local.env를 지금 폴더에 두고 다시 실행하세요"
  fi
  [ -n "$ACCOUNT" ] || die "스토리지 계정 이름을 찾지 못했습니다. $SOURCE 값을 확인하세요"
  [ -n "$CONTAINER" ] || die "붙일 컨테이너가 없습니다. local.env에 BLOB_CONTAINER(또는 MOUNT_CONTAINER)를 넣으세요"
  [[ "$CONTAINER" =~ ^[a-z0-9]([a-z0-9-]*[a-z0-9])?$ ]] || die "컨테이너 이름이 이상합니다: $CONTAINER (영문 소문자·숫자·-만)"

  local re='(^|&)sp=([^&]*)'
  case "${MOUNT_READONLY:-}" in
    true|1|yes) RO=true ;;
    false|0|no) RO=false ;;
    "") RO=false   # 키·az login·관리 ID는 읽기·쓰기. SAS는 쓰기(w) 권한이 보일 때만 읽기·쓰기 (정책으로 만든 SAS는 권한이 안 보여 읽기 전용)
        if [ "$MODE" = sas ]; then
          RO=true
          if [[ "$SECRET" =~ $re ]] && [[ "${BASH_REMATCH[2]}" == *w* ]]; then RO=false; fi
        fi ;;
    *) die "MOUNT_READONLY는 true 또는 false로 넣으세요" ;;
  esac
  DIR="$PWD/$CONTAINER"   # 언제나 지금 폴더
  local id
  id="$(printf '%s' "$DIR" | tr -c 'A-Za-z0-9._-' '_')"   # 붙는 곳마다 캐시·설정을 따로 둔다 (같은 머신의 ~/miro-data 같은 다른 마운트와 섞이지 않게)
  CACHE="${MOUNT_CACHE_ROOT:-/mnt/blobfuse2cache}/$id"
  CACHE_MB="${MOUNT_CACHE_MB:-51200}"
  [[ "$CACHE_MB" =~ ^[0-9]+$ ]] || die "MOUNT_CACHE_MB는 숫자(MB)로 넣으세요"
  CONF="$CONF_DIR/$ACCOUNT$id.yaml"
  NEXT_SRC="${MOUNT_NEXT:-$NEXT}"; NEXT_SRC="${NEXT_SRC#/}"
}

check_env_files() {   # local.env가 공유 폴더에 있거나 남도 읽을 수 있으면 알린다
  local f real
  for f in ${ENV_FILES[@]+"${ENV_FILES[@]}"}; do
    real="$(readlink -f "$f" 2>/dev/null || echo "$f")"
    case "$real" in
      */cloudfiles/*|/mnt/batch/tasks/shared/*)
        echo "주의: $real 은 작업 영역 공유 폴더라 작업 영역의 모든 사람이 볼 수 있습니다. 내 홈 폴더(예: ~/work)로 옮기세요" >&2 ;;
    esac
    if [ -n "$(find "$f" -perm /077 2>/dev/null)" ] && chmod 600 "$f" 2>/dev/null; then
      echo "  $f 를 나만 읽게(600) 바꿨습니다"
    fi
  done
}

show() {   # 설정 요약 (비밀 값은 보여 주지 않음)
  echo "  계정 $ACCOUNT · 컨테이너 $CONTAINER · 인증 $MODE ($SOURCE) · $([ "$RO" = true ] && echo "읽기 전용" || echo "읽기·쓰기")"
  echo "  붙는 곳 $DIR · 캐시 $CACHE (최대 ${CACHE_MB}MB)"
  echo "  다음 단계 스크립트 Blob $CONTAINER/$NEXT_SRC → $PWD/$NEXT"
  if [ -n "${MOUNT_DIR:-}" ]; then echo "  참고: local.env의 MOUNT_DIR은 이 스크립트에서 쓰지 않습니다 (언제나 지금 폴더에 붙임)"; fi
}

write_conf() {   # local.env로 BlobFuse2 설정 파일을 만든다. 비밀 값이 들어가니 나만 읽게(700/600)
  local ro_line="" tmo=120 attr=60 auth=""
  if [ "$RO" = true ]; then ro_line="read-only: true"; tmo=86400; attr=300; fi
  case "$MODE" in
    key) auth="  account-key: \"$SECRET\"" ;;
    sas) auth="  sas: \"$SECRET\"" ;;
    msi) [ -n "$APPID" ] && auth="  appid: $APPID" ;;
  esac
  (umask 077; mkdir -p "$CONF_DIR")
  chmod 700 "$CONF_DIR"
  (umask 077; cat > "$CONF" <<EOF
# 1_mount.sh가 local.env로 만든 파일 ($DIR 용). 직접 고치지 말고 local.env를 고친 뒤 다시 붙인다
$ro_line
logging:
  type: syslog
  level: log_warning
components:
  - libfuse
  - file_cache
  - attr_cache
  - azstorage
libfuse:
  attribute-expiration-sec: 60
  entry-expiration-sec: 60
  negative-entry-expiration-sec: 60
file_cache:
  path: $CACHE
  timeout-sec: $tmo
  max-size-mb: $CACHE_MB
  cleanup-on-start: true
attr_cache:
  timeout-sec: $attr
azstorage:
  type: block
  account-name: $ACCOUNT
  container: $CONTAINER
  mode: $MODE
$auth
  virtual-directory: true
EOF
  )
  chmod 600 "$CONF"
}

do_mount() {
  command -v blobfuse2 >/dev/null || die "blobfuse2가 없습니다. 먼저 bash $0 --install 을 실행하세요"
  if mountpoint -q "$DIR"; then
    echo "이미 붙어 있습니다: $DIR (local.env를 바꿨으면 --unmount 한 뒤 다시 붙이세요)"
    show
    return 0
  fi
  mkdir -p "$DIR"
  [ -z "$(ls -A "$DIR" 2>/dev/null)" ] || die "$DIR 가 비어 있지 않아 붙일 수 없습니다. 안의 파일을 옮기거나 다른 폴더에서 실행하세요"
  if ! { mkdir -p "$CACHE" 2>/dev/null && [ -w "$CACHE" ]; }; then   # /mnt는 root 소유라 처음 한 번 sudo로 만든다 (머신을 다시 켜면 비워짐)
    sudo mkdir -p "$CACHE"
    sudo chown "$(id -u):$(id -g)" "$CACHE"
  fi
  local free
  free="$(df -Pm "$CACHE" 2>/dev/null | awk 'NR==2 {print $4}')"
  if [ -n "$free" ] && [ "$free" -lt "$CACHE_MB" ]; then
    echo "주의: 캐시 위치의 남은 공간(${free}MB)이 캐시 최대 크기(${CACHE_MB}MB)보다 작습니다. local.env의 MOUNT_CACHE_MB를 줄이세요"
  fi
  write_conf
  if ! blobfuse2 mount "$DIR" --config-file="$CONF"; then
    die "붙이지 못했습니다. 이유: grep -i blobfuse2 /var/log/syslog | tail -20"
  fi
  for _ in 1 2 3 4 5 6 7 8 9 10; do mountpoint -q "$DIR" && break; sleep 1; done
  mountpoint -q "$DIR" || die "붙이지 못했습니다. 이유: grep -i blobfuse2 /var/log/syslog | tail -20"
  echo "붙였습니다: $DIR"
  show
}

copy_next() {   # Blob의 2_unzip.sh를 지금 폴더로 복사한다. 같은 파일(크기·시각)이면 건너뛰고, Blob 것이 바뀌었으면 바꾼다
  local src="$DIR/$NEXT_SRC" dst="$PWD/$NEXT" part
  [ -f "$src" ] || die "Blob에 다음 단계 스크립트가 없습니다: $CONTAINER/$NEXT_SRC (데이터 담당에게 알려 주세요)"
  if [ -f "$dst" ] && [ "$(stat -L -c '%s %Y' -- "$src")" = "$(stat -L -c '%s %Y' -- "$dst")" ]; then
    echo "다음 단계 스크립트: Blob 것과 같습니다 → $dst"
    return 0
  fi
  part="$dst.part"
  if ! cp -- "$src" "$part" || [ "$(stat -L -c %s -- "$part" 2>/dev/null)" != "$(stat -L -c %s -- "$src")" ]; then
    rm -f -- "$part"
    die "다음 단계 스크립트를 복사하지 못했습니다: $src"
  fi
  touch -r "$src" -- "$part"   # Blob 파일의 시각을 붙여 두어, 다음 실행 때 같은 파일인지 알아본다
  chmod +x -- "$part"
  mv -f -- "$part" "$dst"
  echo "다음 단계 스크립트: Blob $CONTAINER/$NEXT_SRC → $dst"
}

do_unmount() {
  if mountpoint -q "$DIR"; then
    fusermount3 -u "$DIR" && echo "뗐습니다: $DIR"
  else
    echo "붙어 있지 않습니다: $DIR"
  fi
}

do_install() {
  if command -v blobfuse2 >/dev/null; then echo "이미 설치돼 있습니다: $(blobfuse2 --version)"; return 0; fi
  local ver tmp
  ver="$(lsb_release -rs 2>/dev/null || echo "?")"
  case "$ver" in
    22.04|24.04) ;;
    *) die "Ubuntu $ver: 자동 설치는 22.04·24.04에서만 합니다 (20.04는 fuse3 설치가 기존 fuse 패키지를 지울 수 있음)" ;;
  esac
  tmp="$(mktemp -d)"
  wget -q -O "$tmp/packages-microsoft-prod.deb" "https://packages.microsoft.com/config/ubuntu/$ver/packages-microsoft-prod.deb"
  sudo dpkg -i "$tmp/packages-microsoft-prod.deb"
  sudo apt-get update -q
  sudo apt-get install -y fuse3 blobfuse2
  rm -rf "$tmp"
  blobfuse2 --version
}

cmd="${1:-mount}"
case "$cmd" in
  -h|--help) sed -n '2,/^set -euo/{/^set -euo/!p}' "${BASH_SOURCE[0]}"; exit 0 ;;
  --install) do_install; exit 0 ;;
  mount|--check|--unmount) ;;
  *) die "모르는 옵션: $cmd (--check, --unmount, --install, --help)" ;;
esac
case "$(stat -f -c %T "$PWD" 2>/dev/null)" in
  fuse*) die "지금 폴더가 Blob 마운트 안입니다: $PWD. 내 폴더로 옮겨서 실행하세요 (예: mkdir -p ~/work && cd ~/work)" ;;
esac
read_env "$PWD/local.env"
[ "$PWD" = "$HERE" ] || read_env "$HERE/local.env"
resolve
check_env_files
case "$cmd" in
  mount)
    do_mount
    copy_next
    echo
    echo "다음: bash $NEXT   (데이터셋 hairseg-v1-10k · conda 환경 ML)"
    ;;
  --check)
    show
    if mountpoint -q "$DIR"; then
      if [ -f "$DIR/$NEXT_SRC" ]; then echo "  Blob $NEXT_SRC: 있음"
      else echo "  Blob $NEXT_SRC: 없음 ($CONTAINER/$NEXT_SRC)"; fi
    fi
    echo "  (--check라 붙이거나 복사하지 않았습니다)"
    ;;
  --unmount) do_unmount ;;
esac
