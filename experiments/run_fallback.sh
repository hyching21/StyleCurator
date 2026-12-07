#!/usr/bin/env bash
# base / global / weak for every job matching a filter. Usage: bash experiments/run_fallback.sh <gpu> <filter> [tau]
set -u
cd "$(dirname "$0")/.."
GPU=$1; FILTER=$2; TAU=${3:-0.35}; ROOT=outputs/fallback
NAME_SUFFIX=__base                                        bash experiments/run_jobs.sh $GPU experiments/jobs_fallback.txt $ROOT "$FILTER"
EXTRA_ARGS="--fb_tau $TAU --fb_mode global"               NAME_SUFFIX=__global bash experiments/run_jobs.sh $GPU experiments/jobs_fallback.txt $ROOT "$FILTER"
EXTRA_ARGS="--fb_tau $TAU --fb_mode weak --fb_weight 0.3" NAME_SUFFIX=__weak   bash experiments/run_jobs.sh $GPU experiments/jobs_fallback.txt $ROOT "$FILTER"
