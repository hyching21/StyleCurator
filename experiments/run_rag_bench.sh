#!/usr/bin/env bash
# Run the frozen RAG benchmark (experiments/jobs_rag.txt) on several GPUs.
# Usage: bash experiments/run_rag_bench.sh <gpu_list e.g. 0,3,4,5> [retrieve args, e.g. --rerank gram]
#   env: PY=/path/to/python  OUT=outputs/rag/bench  CLAIM=1 (claim each GPU first, see run_jobs.sh)
#
# 1. retrieve.py --verify for the hard runs (A*, B*)       -> $OUT/retrieval/
# 2. generation, each in its own folder under $OUT:
#      base      original StyleGallery                     (A, B, controls O9*/O14/O21, oracle references)
#      fallback  original gallery + global fallback        (A, B)
#      noverify  gallery + CLIP top-1 per low cluster       (A, B)            ablation: no verification
#      full      gallery + verified paintings + fallback    (A, B with >=1 accepted; else identical to fallback)
#                each painting is only usable by the cluster it was retrieved for (--rag_dir)
#    Controls have no cluster < tau, so every variant equals base there; eval fills them from base.
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
IFS=, read -r -a GPUS <<< "$1"; shift
RET_ARGS="$*"
PY=${PY:-python}; OUT=${OUT:-outputs/rag/bench}; JOBS=experiments/jobs_rag.txt
FB="--fb_tau 0.35 --fb_mode global"
N=${#GPUS[@]}
TMP=$OUT/_tmp; mkdir -p "$TMP"
lines() { grep -vE '^\s*(#|$)' "$1"; }

# ---- 1. retrieval (one process per GPU, separate out dirs, merged afterwards) ----
if [ -z "$SKIP_RET" ]; then  # SKIP_RET=1: reuse $OUT/retrieval from an earlier run, only generate
lines $JOBS | awk '$1 ~ /^[AB][0-9]/ {print $1}' > "$TMP/hard.txt"
for i in "${!GPUS[@]}"; do
  names=$(awk -v n=$N -v k=$i 'NR % n == k' "$TMP/hard.txt" | paste -sd'|')
  [ -z "$names" ] && continue
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY experiments/rag/retrieve.py --jobs $JOBS --names "^($names)\$" --verify \
    --out "$TMP/ret_$i" $RET_ARGS > "$TMP/ret_$i.log" 2>&1 &
done
wait
mkdir -p "$OUT/retrieval"
: > "$OUT/retrieval/jobs_rag_full.txt"; : > "$OUT/retrieval/jobs_rag_noverify.txt"
for d in "$TMP"/ret_*/; do
  cp -r "$d"/*/ "$OUT/retrieval/" 2>/dev/null
  cat "$d"/jobs_rag_full*.txt >> "$OUT/retrieval/jobs_rag_full.txt"
  cat "$d"/jobs_rag_noverify*.txt >> "$OUT/retrieval/jobs_rag_noverify.txt"
done
fi
echo "retrieval done: $(ls -d "$OUT"/retrieval/*/ | wc -l) runs"

# ---- 2. generation queue: "<variant> <job line>" ----
{
  lines $JOBS | sed 's/^/base /'
  lines $JOBS | awk '$1 ~ /^[AB][0-9]/' | sed 's/^/fallback /'
  lines "$OUT/retrieval/jobs_rag_noverify.txt" | sed 's/^/noverify /'
  # full: only runs where verification accepted a painting for some cluster ("chosen" set in retrieval.json)
  while read -r line; do
    n=${line%% *}
    grep -q '"chosen": "' "$OUT/retrieval/$n/retrieval.json" && echo "full $line"
  done < <(lines "$OUT/retrieval/jobs_rag_full.txt")
} > "$TMP/queue.txt"
echo "generation queue: $(wc -l < "$TMP/queue.txt") runs"

worker() {  # $1 = worker index
  awk -v n=$N -v k=$1 'NR % n == k' "$TMP/queue.txt" | while read -r VAR LINE; do
    case $VAR in fallback) EA="$FB" ;; full) EA="$FB --rag_dir $OUT/retrieval" ;; *) EA="" ;; esac
    echo "$LINE" > "$TMP/job_$1.txt"
    EXTRA_ARGS="$EA" PY=$PY bash experiments/run_jobs.sh "${GPUS[$1]}" "$TMP/job_$1.txt" "$OUT/$VAR" < /dev/null
  done
}
for i in "${!GPUS[@]}"; do worker "$i" > "$TMP/gen_$i.log" 2>&1 & done
wait
echo "generation done: ok $(cat "$TMP"/gen_*.log | grep -c '^ok')  skip $(cat "$TMP"/gen_*.log | grep -c '^skip')  FAILED $(cat "$TMP"/gen_*.log | grep -c FAILED)"
grep -h FAILED "$TMP"/gen_*.log
