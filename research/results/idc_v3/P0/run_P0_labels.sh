#!/bin/bash
# Phase 0: planner-free labels on existing data (census + labeler sanity check; non-gating)
set -e
cd /home/wencen/cav_research/CoAlign
PY=~/miniconda3/envs/coalign/bin/python
O=../results/idc_v3/P0
lab() { $PY opencood/tools/idc_v3/label_v3.py "$@" --out_dir $O --workers 4; }
lab --source bench --data_dir ../data/idc_bench/s2_pooled --vis ../results/idc_bench/S2_pooled/visibility_pooled.pkl --tag s2_pooled > $O/log_s2_pooled.txt 2>&1
lab --source opv2v --data_dir dataset/OPV2V/test --vis ../results/visrecall/visibility_opv2v_test.pkl --tag opv2v_test > $O/log_opv2v_test.txt 2>&1
lab --source bench --data_dir ../data/idc_bench/pilot_s --vis ../results/idc_bench/E3/visibility_pilot_s.pkl --tag pilot_s > $O/log_pilot_s.txt 2>&1
lab --source deepaccident --data_dir ../data/deepaccident/val --tag deepaccident_val > $O/log_deepaccident_val.txt 2>&1
echo done
