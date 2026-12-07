#!/usr/bin/env bash
# One harmonization run: StyleGallery on content/harmony/<name>.png with its object mask, then paste-back.
# Usage: bash experiments/run_harmony.sh <gpu> <name> <tag> "<extra args>" <style images...>
#   e.g. bash experiments/run_harmony.sh 1 apple_VG003 base_c0.26 "--c_ratio 0.26" style/VanGogh/*.png
# Output: outputs/harmony/<name>__<tag>/{result,harmonized,harmonized_compare,match_vis}.png, matches.json
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=${PY:-python}  # override: PY=/path/to/python bash ...
GPU=$1; NAME=$2; TAG=$3; EXTRA=$4; shift 4
OUT=outputs/harmony/${NAME}__${TAG}
if [ -f "$OUT/harmonized.png" ]; then echo "skip $OUT"; exit 0; fi
mkdir -p outputs/harmony
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$GPU $PY experiments/run_match_test.py \
  --content_image content/harmony/$NAME.png --content_mask_path content/harmony/${NAME}_mask.png --refresh_cache \
  --style_images "$@" --output_folder "$OUT" $EXTRA > "$OUT.log" 2>&1 \
  && $PY experiments/paste_back.py "$OUT" "$NAME" > /dev/null \
  && echo "ok $OUT" || echo "FAILED $OUT (see $OUT.log)"
