#!/bin/bash
cd /home/wencen/cav_research/CoAlign
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
O=../results/idc_v3/P3
python opencood/tools/idc_v4/metrics_ext.py --labels $O/labels_v3_suite.pkl --dumps $O/dumps \
  --models fusion_noBA ego_only heal_attfuse_fusion heal_fcooper_fusion heal_disco_fusion heal_cobevt_fusion heal_attfuse_ego_only heal_cobevt_ego_only \
  --group_by template --out_dir ../results/idc_v4/metrics/v3_pilot
echo METRICS_EXT DONE
