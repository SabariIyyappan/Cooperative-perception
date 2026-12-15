#!/bin/bash
# Diagnostic reference: true boxes with tracker velocities (DECISIONS.md section 8).
cd /home/wencen/cav_research/CoAlign
source ~/miniconda3/etc/profile.d/conda.sh; conda activate coalign
P=../results/idc_v3/P3; O=../results/idc_v4/openloop
for v in track heading; do
  python opencood/tools/idc_v4/outcome_openloop.py --data_dir ../data/idc_v3/pilot_suite --labels $P/labels_v3_suite.pkl \
    --dumps $P/dumps --systems oracle_full_trk --variant $v --planner pdm --workers 6 --out $O/pilot_${v}_pdm_trkoracle.csv
done
echo TRK DONE
