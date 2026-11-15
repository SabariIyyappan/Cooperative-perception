#!/bin/bash
# Dry run of the audit pipeline on the 9 accepted template test scenes (dev_suite)
set -e
cd /home/wencen/cav_research/CoAlign
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
S=../data/idc_v3/dev_suite; O=../results/idc_v3/P3/dryrun; D=$O/dumps
MD=opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05
# combine done: python opencood/tools/idc_v3/suite_tools.py combine --suite $S --caches ../results/idc_v3/P1/dev/cache --out_dir $O
# done
# done
# (HEAL needs the GPU without CARLA) python -I opencood/tools/idc_bench/run_bench_heal.py detect_native --detector attfuse --mode fusion \
#    --base
# python opencood/tools/idc_bench/run_bench_heal.py merge --pred $O/heal_attfuse_fusion.pkl --base $D/fusion_noBA/noise_0/frames.pkl --out_dir $D
python opencood/tools/idc_bench/run_bench.py --data_dir $S --model_dir $MD --mode fusion_noBA --noise 0 --out_dir $D \
    --num_workers 2 --impair target --level 0 --labels $O/targets_suite.pkl
python opencood/tools/idc_v3/metrics_v3.py --labels $O/labels_v3_suite.pkl --dumps $D --out_dir $O/metrics --reps 200 \
    --group_by template
echo DRYRUN DONE
