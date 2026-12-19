#!/bin/bash
# run.sh VARIANT WORKERS OUT SCENES...   (from CoAlign/, env coalign)
v=$1; w=$2; out=$3; shift 3
python -u opencood/tools/idc_v4/outcome_openloop.py --data_dir ../data/idc_v3/pilot_suite \
  --labels ../results/idc_v3/P3/labels_v3_suite.pkl --dumps ../results/idc_v3/P3/dumps \
  --systems oracle_full_trk oracle_full_trk_rot oracle_full_trk_rotv oracle_full_trk_rotfc \
  --variant $v --planner pdm --scenes "$@" --workers $w --out $out
