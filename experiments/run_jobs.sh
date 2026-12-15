#!/usr/bin/env bash
# Run jobs from a job file. Each non-empty, non-# line:  <run_name> <content_image> <style_image_or_glob>...
# Usage: bash experiments/run_jobs.sh <gpu_id> <job_file> [out_root] [line_filter_regex]
#   CLAIM=1     claim <gpu_id> first (experiments/gpu_claim.py: hold memory + keep it busy until >= CLAIM_GB
#               is free), and on CUDA OOM claim again and retry the job (up to 3 times)
#   CLAIM_GB=14 memory that must be free before a job starts (default 14)
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # make GPU ids match nvidia-smi
GPU=$1; JOBS=$2; ROOT=${3:-outputs/match_test}; FILTER=${4:-.}
PY=${PY:-python}  # override: PY=/path/to/python bash ...
EXTRA_ARGS=${EXTRA_ARGS:-}   # e.g. EXTRA_ARGS="--c_ratio 0.15"; NAME_SUFFIX appended to run dir
CLAIM=${CLAIM:-0}; CLAIM_GB=${CLAIM_GB:-14}
DONE_FILE=result.png
case " $EXTRA_ARGS " in *" --match_only "*) DONE_FILE=matches.json ;; esac

claim() {
  [ "$CLAIM" = 1 ] || return 0
  local rc
  while :; do
    CUDA_VISIBLE_DEVICES=$GPU $PY experiments/gpu_claim.py --need "$CLAIM_GB"; rc=$?
    [ $rc = 2 ] && { sleep 10; continue; }  # GPU completely full: try to get on it again
    [ $rc = 0 ] && return 0
    echo "claim timed out on GPU$GPU"; exit 1
  done
}

claim
grep -vE '^\s*(#|$)' "$JOBS" | grep -E "$FILTER" | while read -r NAME CONTENT STYLES; do
  OUT=$ROOT/$NAME${NAME_SUFFIX:-}
  if [ -f "$OUT/$DONE_FILE" ]; then echo "skip $OUT"; continue; fi
  mkdir -p "$OUT"
  for TRY in 1 2 3; do
    echo "=== $(date +%T) GPU$GPU $OUT (try $TRY)"
    # shellcheck disable=SC2086  # STYLES may contain globs on purpose
    CUDA_VISIBLE_DEVICES=$GPU $PY experiments/run_match_test.py \
      --content_image "$CONTENT" --style_images $STYLES \
      --output_folder "$OUT" $EXTRA_ARGS > "$OUT/log.txt" 2>&1 < /dev/null \
      && { echo "ok $OUT"; break; }
    if [ "$CLAIM" = 1 ] && grep -q "OutOfMemoryError" "$OUT/log.txt"; then
      echo "OOM $OUT -> claim GPU$GPU again"; claim; continue
    fi
    echo "FAILED $OUT (see $OUT/log.txt)"; break
  done
done
