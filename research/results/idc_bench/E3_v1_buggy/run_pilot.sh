#!/bin/bash
# E3 pilot: 20 hazard scenes + 20 benign twins per type (S1, S2, S5). Needs the CARLA 0.9.12 container on :2000.
cd /home/wencen/cav_research/CoAlign
for seed in $(seq 1 20); do
  for ty in s2_crossing s1_left_turn s5_cut_in; do
    timeout 1800 ~/miniconda3/envs/opencda/bin/python opencood/tools/idc_bench/generate.py scenario --type $ty \
      --seed $seed --twin --out_root /home/wencen/cav_research/data/idc_bench/pilot_s || echo "FAILED $ty $seed"
  done
done
echo PILOT_DONE
