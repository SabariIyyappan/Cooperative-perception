#!/bin/bash
# Track R3 rerun with HEAL's native pipeline (DECISIONS 11): the first HEAL runs went through MDrive's
# perception_runner, whose transposed pairwise transform and other differences gave AttFuse AP@0.7 0.48 on OPV2V test
# against the published 0.794 (HEAL's own inference reproduces 0.794 here). Starts after the GPU chain and M1, so only
# one GPU job runs at a time.
set -u
R=/home/wencen/cav_research/results/idc_bench; D=/home/wencen/cav_research/data/idc_bench
CO=/home/wencen/cav_research/CoAlign; OPV=$CO/dataset/OPV2V/test
CK=/home/wencen/cav_research/tools/MDrive/ckpt/heter_baseline
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
cd $CO
until [ -f $R/M1/DONE ] || ! pgrep -f run_M1.sh >/dev/null; do sleep 60; done
BASE=$R/E3/dumps/fusion_noBA/noise_0/frames.pkl
OBASE=/home/wencen/cav_research/results/visrecall/fusion_noBA/noise_0/frames.pkl
N=$R/E5/native; mkdir -p $N/opv2v
# 1. validity on OPV2V test: our scoring vs the authors' eval file (140.8 x 40 range)
for det in attfuse fcooper disco cobevt; do
  python -I opencood/tools/idc_bench/run_bench_heal.py detect_native --detector $det --base $OBASE --data_dir $OPV \
    --out $N/opv2v/$det.pkl > $N/opv2v/log_$det.txt 2>&1
  python opencood/tools/idc_bench/run_bench_heal.py merge --pred $N/opv2v/$det.pkl --base $OBASE \
    --out_dir $N/opv2v/dumps >> $N/opv2v/log_merge.txt 2>&1
  pub=$(grep -m1 ap_70 $CK/${det}_lidaronly/eval_intermediate_140.8_40_epoch*.yaml | head -1 | awk '{print $2}')
  echo "$det published_ap70 $pub" >> $N/opv2v/published.txt
done
# 2. our scenes
for det in attfuse fcooper disco cobevt; do
  python -I opencood/tools/idc_bench/run_bench_heal.py detect_native --detector $det --base $BASE --data_dir $D/pilot_s \
    --out $N/heal_${det}_fusion.pkl > $N/log_detect_$det.txt 2>&1
done
python -I opencood/tools/idc_bench/run_bench_heal.py detect_native --detector attfuse --mode ego_only --base $BASE \
  --data_dir $D/pilot_s --out $N/heal_attfuse_ego_only.pkl > $N/log_detect_attfuse_ego.txt 2>&1
for p in $N/heal_*.pkl; do
  python opencood/tools/idc_bench/run_bench_heal.py merge --pred $p --base $BASE --out_dir $N/dumps >> $N/log_merge.txt 2>&1
done
# 3. RQ3 metrics: CoAlign + HEAL (native)
A=$N/all_dumps; mkdir -p $A
ln -sfn $R/E3/dumps/fusion_noBA $A/coalign_fusion_noBA
ln -sfn $R/E3/dumps/ego_only $A/coalign_ego_only
for m in $N/dumps/*; do ln -sfn $m $A/$(basename $m); done
python opencood/tools/idc_bench/metrics.py --labels $R/E3/labels_pilot_s.pkl --dumps $A --out_dir $N > $N/log_metrics.txt 2>&1
python opencood/tools/idc_bench/analyze_bench.py --labels $R/E3/labels_pilot_s.pkl --dumps $A \
  --data_dir $D/pilot_s --out_dir $N > $N/log_analyze.txt 2>&1
echo R3_NATIVE_DONE > $N/DONE
