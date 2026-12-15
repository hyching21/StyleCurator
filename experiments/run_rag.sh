#!/usr/bin/env bash
# Final RAG method, end to end, for every line of a job file (<name> <content_image> <style_image_or_glob>...):
#   1. scan      StyleGallery clustering + matching only            -> $OUT/scan/<name>/matches.json
#   2. retrieve  WikiArt candidates for regions with match < 0.35 and area >= 10 % (no limit on the number of
#                regions), recolored to the gallery palette, verified by re-matching -> $OUT/ret/<name>/
#   3. gate      Gram gate against the gallery; job file with the accepted paintings -> $OUT/jobs_rag10.txt
#   4. generate  gallery + accepted paintings, each only usable by the region it was retrieved for, remaining
#                low regions -> global fallback                    -> $OUT/rag/<name>/result.png
#                (a job without any accepted painting = gallery + fallback only)
# BASE=1 also runs the original StyleGallery for comparison           -> $OUT/base/<name>/result.png
#
# Usage: bash experiments/run_rag.sh <job_file> <out_dir> <gpu> [gpu ...]
#   env: PY=python  WIKIART_DIR=data/wikiart  BASE=0
# Finished steps are skipped, so rerunning the same command resumes.
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
JOBS=$1; OUT=$2; shift 2; GPUS=("$@"); N=${#GPUS[@]}
PY=${PY:-python}; export PY
[ "$N" -gt 0 ] || { echo "usage: $0 <job_file> <out_dir> <gpu> [gpu ...]"; exit 1; }
mkdir -p "$OUT"/ret "$OUT"/tmp
grep -vE '^\s*(#|$)' "$JOBS" > "$OUT/tmp/jobs.txt"
mapfile -t NAMES < <(awk '{print $1}' "$OUT/tmp/jobs.txt")
each() {  # run "$1 <gpu> <worker index>" on every GPU in parallel
  for i in "${!GPUS[@]}"; do "$1" "${GPUS[$i]}" "$i" & done; wait
}

# 1. scan
scan() { awk -v n=$N -v k=$2 'NR % n == k' "$OUT/tmp/jobs.txt" > "$OUT/tmp/scan_$2.txt"
  EXTRA_ARGS="--match_only" bash experiments/run_jobs.sh "$1" "$OUT/tmp/scan_$2.txt" "$OUT/scan"; }
each scan

# 2. retrieve
ret() { for ((k = $2; k < ${#NAMES[@]}; k += N)); do n=${NAMES[$k]}
  [ -f "$OUT/ret/$n/jobs_rag_full.txt" ] && continue  # written at the end, also when no region is below tau
  CUDA_VISIBLE_DEVICES=$1 $PY experiments/rag/retrieve.py --jobs "$OUT/tmp/jobs.txt" --names "^$(printf %s "$n" | sed 's/[][\.*^$+?(){}|]/\\&/g')\$" --scan "$OUT/scan" \
    --out "$OUT/ret/$n" --verify --recolor > "$OUT/ret/$n.log" 2>&1 < /dev/null && echo "retrieved $n" || echo "FAILED retrieve $n (see $OUT/ret/$n.log)"
done; }
each ret

# 3. Gram gate -> $OUT/jobs_rag10.txt (rag10 = area >= 10 %, no limit on the number of regions)
CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY experiments/rag/s12_prepare.py "$OUT" 2> "$OUT/tmp/gate.err" | grep " rag10 "

# 4. generate
{
  awk 'NR == FNR {added[$1] = 1; next} !($1 in added)' "$OUT/jobs_rag10.txt" "$OUT/tmp/jobs.txt"  # no painting accepted
  grep . "$OUT/jobs_rag10.txt"
} > "$OUT/tmp/gen.txt"
gen() { awk -v n=$N -v k=$2 'NR % n == k' "$OUT/tmp/gen.txt" > "$OUT/tmp/gen_$2.txt"
  EXTRA_ARGS="--fb_tau 0.35 --fb_mode global --rag_dir $OUT/ret" bash experiments/run_jobs.sh "$1" "$OUT/tmp/gen_$2.txt" "$OUT/rag"
  if [ "${BASE:-0}" = 1 ]; then
    awk -v n=$N -v k=$2 'NR % n == k' "$OUT/tmp/jobs.txt" > "$OUT/tmp/base_$2.txt"
    EXTRA_ARGS="" bash experiments/run_jobs.sh "$1" "$OUT/tmp/base_$2.txt" "$OUT/base"
  fi; }
each gen
echo "done: $(ls "$OUT"/rag/*/result.png 2>/dev/null | wc -l) / ${#NAMES[@]} results in $OUT/rag/"
