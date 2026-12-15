#!/bin/bash
# RQ1 open-loop outcomes on the 176 v3 pilot scenes (DECISIONS §7). PDM planner; track then heading variant.
cd /home/wencen/cav_research/CoAlign
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
O=../results/idc_v3/P3; OUT=../results/idc_v4/openloop
MODELS="fusion_noBA ego_only heal_attfuse_fusion heal_fcooper_fusion heal_disco_fusion heal_cobevt_fusion heal_attfuse_ego_only heal_cobevt_ego_only"
A="--data_dir ../data/idc_v3/pilot_suite --labels $O/labels_v3_suite.pkl --dumps $O/dumps --planner pdm --workers 6"
[ -f $OUT/pilot_track_pdm.csv ] || python opencood/tools/idc_v4/outcome_openloop.py $A --variant track \
    --systems oracle_full oracle_ego $MODELS --out $OUT/pilot_track_pdm.csv
[ -f $OUT/pilot_heading_pdm.csv ] || python opencood/tools/idc_v4/outcome_openloop.py $A --variant heading \
    --systems $MODELS --out $OUT/pilot_heading_pdm.csv
echo OPENLOOP DONE
