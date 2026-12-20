#!/bin/bash
# AP-gap test A3 (DECISIONS 11), scoring on the laptop: CoAlign w/o BA on each set, then the object statistics.
# WAIT_COPY=<fail file>: wait for <scene_dir>.copied before scoring each set (copy running in parallel).
# Usage (env coalign, from CoAlign/): bash opencood/tools/idc_v4/plain_ab_eval.sh OUT_DIR name=scene_dir [name=scene_dir ...]
set -e
out=$1; shift
export PYTHONPATH=$PWD
for a in "$@"; do
  [ -f "$out/${a%%=*}/fusion_noBA/noise_0/frames.pkl" ] && continue     # resume: already scored
  while [ -n "$WAIT_COPY" ] && [ ! -f "${a#*=}.copied" ]; do
    [ -f "$WAIT_COPY" ] && { echo "copy failed"; exit 1; }; sleep 10
  done
  echo "$(date +%T) scoring ${a%%=*}"
  python opencood/tools/idc_bench/run_bench.py --data_dir "${a#*=}" --mode fusion_noBA --noise 0 \
    --model_dir opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05 --out_dir "$out/${a%%=*}"
done
python opencood/tools/idc_v3/env_match.py --ref opv2v_test=dataset/OPV2V/test --sets "$@" --out_dir "$out/env"
for a in "$@"; do echo "${a%%=*} $(grep -hE '^ap_?[357]0:' "$out/${a%%=*}"/fusion_noBA/noise_0/eval_*.yaml | tr '\n' ' ')"; done
