#!/usr/bin/env bash
# Reproduce every harmonization run in the README tables (composites are already in content/harmony/).
# Usage: bash experiments/run_harmony_all.sh <gpu> [name_filter_regex]
#   variants: base_c0.26, base_c0.18, obj0.30_bg0.18, obj0.40_bg0.18 for every composite,
#             fb_* (global fallback, tau 0.35) for the composites where a cluster scores < 0.35.
# Then: python experiments/eval_harmony.py && python experiments/harmony_table.py
set -u
cd "$(dirname "$0")/.."
GPU=${1:?gpu id}; FILTER=${2:-.}
FB="--fb_tau 0.35 --fb_mode global"
while read -r name gallery fb; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  [[ "$name" =~ $FILTER ]] || continue
  S=(style/$gallery/*.png)
  bash experiments/run_harmony.sh "$GPU" "$name" base_c0.26     "--c_ratio 0.26" "${S[@]}"
  bash experiments/run_harmony.sh "$GPU" "$name" base_c0.18     "--c_ratio 0.18" "${S[@]}"
  bash experiments/run_harmony.sh "$GPU" "$name" obj0.30_bg0.18 "--c_ratio 0.18 --c_ratio_obj 0.30" "${S[@]}"
  bash experiments/run_harmony.sh "$GPU" "$name" obj0.40_bg0.18 "--c_ratio 0.18 --c_ratio_obj 0.40" "${S[@]}"
  if [ "$fb" = fb ]; then
    bash experiments/run_harmony.sh "$GPU" "$name" fb_c0.26          "$FB --c_ratio 0.26" "${S[@]}"
    bash experiments/run_harmony.sh "$GPU" "$name" fb_obj0.30_bg0.18 "$FB --c_ratio 0.18 --c_ratio_obj 0.30" "${S[@]}"
    bash experiments/run_harmony.sh "$GPU" "$name" fb_obj0.40_bg0.18 "$FB --c_ratio 0.18 --c_ratio_obj 0.40" "${S[@]}"
  fi
done <<'LIST'
# name           gallery          fallback-triggers
apple_VG003      VanGogh          -
plant_MO005      Monet            -
apple_PR004      Print            -
plant_FV002      Fauvism          -
kettle_CB004     Cubism           -
plant_WC004      WaterColor       -
chicken_INK003   InkWashPainting  -
chicken_CN007    ChineseStyle     -
apple_EM001      Embroidery       -
kettle_SA003     StreetArt        fb
chicken_OP008    OilPainting      fb
chicken_MO011    Monet            fb
kettle_R004      Romanticism      fb
chicken_AS009    AnimeStyle       fb
kettle_SK008     Sketch           fb
LIST
