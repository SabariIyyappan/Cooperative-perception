#!/bin/bash
# score the HPC impairment runs (HEAL) and the laptop CoAlign impairment runs with metrics_ext (point values)
cd /home/wencen/cav_research/CoAlign
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
O=../results/idc_v4/impair_hpc
rsync -a -e "ssh -o BatchMode=yes" sjsu-hpc:cav_research/results/idc_v4/impair_hpc/dumps/ $O/dumps/ || exit 1
M=""; for d in $O/dumps/*/; do M="$M $(basename $d)"; done
M="$M $(for n in 0.2; do for d in fcooper attfuse disco cobevt; do echo -n "heal_${d}_fusion@noise_$n "; done; done)"
C="fusion_noBA fusion_noBA@noise_0.2 fusion_noBA_latency1 fusion_noBA_latency2 fusion_noBA_target0 fusion_noBA_target_rand0 ego_only"
python opencood/tools/idc_v4/metrics_ext.py --labels ../results/idc_v3/P3/labels_v3_suite.pkl --dumps $O/dumps ../results/idc_v3/P3/dumps \
  --models $M $C --reps 0 --out_dir $O/metrics
echo SCORE DONE
