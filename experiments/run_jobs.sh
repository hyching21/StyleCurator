#!/usr/bin/env bash
# Run jobs from a job file. Each non-empty, non-# line:  <run_name> <content_image> <style_image_or_glob>...
# Usage: bash experiments/run_jobs.sh <gpu_id> <job_file> [out_root] [line_filter_regex]
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # make GPU ids match nvidia-smi
GPU=$1; JOBS=$2; ROOT=${3:-outputs/match_test}; FILTER=${4:-.}
PY=${PY:-python}  # override: PY=/path/to/python bash ...
EXTRA_ARGS=${EXTRA_ARGS:-}   # e.g. EXTRA_ARGS="--c_ratio 0.15"; NAME_SUFFIX appended to run dir
DONE_FILE=result.png
case " $EXTRA_ARGS " in *" --match_only "*) DONE_FILE=matches.json ;; esac

grep -vE '^\s*(#|$)' "$JOBS" | grep -E "$FILTER" | while read -r NAME CONTENT STYLES; do
  OUT=$ROOT/$NAME${NAME_SUFFIX:-}
  if [ -f "$OUT/$DONE_FILE" ]; then echo "skip $OUT"; continue; fi
  mkdir -p "$OUT"
  echo "=== $(date +%T) GPU$GPU $OUT"
  # shellcheck disable=SC2086  # STYLES may contain globs on purpose
  CUDA_VISIBLE_DEVICES=$GPU $PY experiments/run_match_test.py \
    --content_image "$CONTENT" --style_images $STYLES \
    --output_folder "$OUT" $EXTRA_ARGS > "$OUT/log.txt" 2>&1 < /dev/null \
    && echo "ok $OUT" || echo "FAILED $OUT (see $OUT/log.txt)"
done
