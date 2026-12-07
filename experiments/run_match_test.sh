#!/usr/bin/env bash
# 8 runs: content {0004,0005} x style {PA001, PA004, PA009, all PA}
# Usage: bash experiments/run_match_test.sh <gpu_id> <content_id...>
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # make GPU ids match nvidia-smi
GPU=${1:-1}; shift || true
CONTENTS=${@:-0004 0005}
PY=${PY:-python}  # override: PY=/path/to/python bash ...
ROOT=outputs/match_test

for C in $CONTENTS; do
  for S in PA001 PA004 PA009 PA_all; do
    if [ "$S" = PA_all ]; then STYLES=(style/PixelArt/PA*.png); else STYLES=(style/PixelArt/$S.png); fi
    OUT=$ROOT/c${C}_${S}
    if [ -f "$OUT/result.png" ]; then echo "skip $OUT"; continue; fi
    mkdir -p "$OUT"
    echo "=== $(date +%T) GPU$GPU $OUT"
    CUDA_VISIBLE_DEVICES=$GPU $PY experiments/run_match_test.py \
      --content_image content/$C.png --style_images "${STYLES[@]}" \
      --output_folder "$OUT" > "$OUT/log.txt" 2>&1 \
      && echo "ok $OUT" || echo "FAILED $OUT (see $OUT/log.txt)"
  done
done
