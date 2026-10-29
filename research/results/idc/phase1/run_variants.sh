#!/bin/bash
# Pre-registered single-knob robustness variants (DECISIONS.md section 0) + one "all relaxed" run.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
cd /home/wencen/cav_research/CoAlign
L="python opencood/tools/idc/label_idc.py --data_dir dataset/OPV2V/test --vis ../results/visrecall/visibility_opv2v_test.pkl --out_dir ../results/idc/phase1 --split test --workers 8"
$L --override vis_tau=1 --suffix _tau1
$L --override vis_tau=10 --suffix _tau10
$L --override vis_label=geom --suffix _geom
$L --override horizon_s=2.0 --suffix _h2
$L --override horizon_s=4.0 --suffix _h4
$L --override box_inflation_m=0.3 --suffix _infl0.3
$L --override box_inflation_m=0.8 --suffix _infl0.8
$L --override prediction=oracle --suffix _oracle
$L --override planner=idm --suffix _idm
$L --override ttc_rule=ahead --suffix _ttcahead
$L --override virtual_stop_lines=false --suffix _nostop
$L --override cav_states_known=false --suffix _withcav
$L --override vis_tau=1 horizon_s=4.0 ttc_threshold_s=2.0 cav_states_known=false virtual_stop_lines=false --suffix _relaxed
echo ALL_VARIANTS_DONE
