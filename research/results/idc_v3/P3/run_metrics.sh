#!/bin/bash
set -u
cd /home/wencen/cav_research/CoAlign
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
O=../results/idc_v3/P3
D=$O/dumps
# 4. metrics
M="opencood/tools/idc_v3/metrics_v3.py --labels $O/labels_v3_suite.pkl"
python $M --dumps $D --models fusion_noBA ego_only heal_attfuse_fusion heal_fcooper_fusion heal_disco_fusion \
    heal_cobevt_fusion heal_attfuse_ego_only heal_cobevt_ego_only \
    --group_by target_condition template family occluder_kind connected_occluder town \
    --out_dir $O/metrics_models > $O/logs/metrics_models.txt 2>&1
python $M --dumps $D \
    --group_by target_condition --out_dir $O/metrics_robust --reps 500 > $O/logs/metrics_robust.txt 2>&1
echo METRICS DONE
