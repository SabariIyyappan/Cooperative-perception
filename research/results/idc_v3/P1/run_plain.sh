#!/bin/bash
# G1 environment-match scenes: 8 plain OPV2V-like scenes, 10 s each, over the v3 towns
cd /home/wencen/cav_research/CoAlign
source ../results/idc_v3/cool_wait.sh
OUT=../data/idc_v3/plain
TOWNS=(Town03 Town04 Town05 Town10HD)
for seed in 1 2 3 4 5 6 7 8; do
  town=${TOWNS[$(( (seed - 1) % 4 ))]}
  carla_up; cool_wait
  timeout 1800 ~/miniconda3/envs/opencda/bin/python opencood/tools/idc_v3/construct/env.py plain \
      --town $town --seed $seed --seconds 10 --out_root $OUT || { echo "seed $seed failed"; docker stop carla912; }
done
echo done
