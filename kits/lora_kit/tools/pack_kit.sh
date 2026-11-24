#!/usr/bin/env bash
# 키트를 Blob에 올릴 묶음으로 만든다 (데이터 담당의 T4에서). 올리는 것은 따로, 크기 · 비용을 보여 주고 허락받은 뒤
#   bash tools/pack_kit.sh [<내보낼 폴더>]      기본 ~/workspace/p/lora4b_dist
# 만드는 것 (Blob miro-data/dev/a100_lora_kit/에 그대로 올릴 6개):
#   2_setup.sh · lora4b_kit.tgz · segformer-b5_hairseg_ep15_best.pt · HANDOVER.md(인계 문서) · README.md · SHA256SUMS
# 묶지 않는 것: kit.env(머신마다 다른 경로) · .kit_sha256 · __pycache__ · local.env(키트에 두지 않는다)
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$HOME/workspace/p/lora4b_dist}"
SEGF="${SEGF:-$HOME/workspace/p/segment/ms-ai-Learn/hairseg/segformer-b5_hairseg_ep15_best.pt}"
[ -f "$SEGF" ] || { echo "SegFormer 가중치가 없습니다: $SEGF" >&2; exit 1; }
[ -f "$KIT/eval_set/sets.json" ] || { echo "평가 세트가 없습니다. 먼저 tools/build_eval_set.py" >&2; exit 1; }
for f in "$KIT"/*.sh "$KIT"/tools/*.sh; do bash -n "$f"; done
python3 -m py_compile "$KIT"/hairlora/*.py "$KIT"/*.py "$KIT"/tools/*.py
mkdir -p "$OUT"
STAGE="$(mktemp -d)"
trap 'rm -rf -- "$STAGE"' EXIT
mkdir -p "$STAGE/lora4b_kit"
tar -C "$KIT" --exclude='kit.env' --exclude='.kit_sha256' --exclude='__pycache__' --exclude='*.pyc' -cf - . | tar -C "$STAGE/lora4b_kit" -xf -
bad="$(find "$STAGE" \( -name 'local.env' -o -name '*.env' -o -name '*token*' \) | head -n 3)"
[ -z "$bad" ] || { echo "묶음에 비밀 파일로 보이는 것이 있어 멈춥니다: $bad" >&2; exit 1; }
tar -C "$STAGE" --owner=0 --group=0 -czf "$OUT/lora4b_kit.tgz" lora4b_kit
cp -- "$KIT/2_setup.sh" "$KIT/README.md" "$KIT/HANDOVER.md" "$OUT/"
cp -- "$SEGF" "$OUT/"
(cd "$OUT" && sha256sum lora4b_kit.tgz 2_setup.sh HANDOVER.md README.md "$(basename "$SEGF")" > SHA256SUMS)
echo "내보낼 폴더: $OUT"
ls -la "$OUT"
echo "합계: $(du -sh "$OUT" | cut -f1) · 키트 tgz 파일 수 $(tar -tzf "$OUT/lora4b_kit.tgz" | grep -vc '/$')"
cat "$OUT/SHA256SUMS"
