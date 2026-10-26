#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
cd /home/wencen/cav_research/CoAlign
D=/home/wencen/cav_research/data/idc_bench/pilot_s; O=/home/wencen/cav_research/results/idc_bench/E3
for m in fusion_noBA ego_only; do
  python opencood/tools/idc_bench/run_bench.py --data_dir $D --model_dir opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05 \
    --mode $m --noise 0 --out_dir $O/dumps --num_workers 4 > $O/log_infer_$m.txt 2>&1
done
python opencood/tools/idc_bench/analyze_bench.py --labels $O/labels_pilot_s.pkl --dumps $O/dumps --data_dir $D --out_dir $O > $O/log_analyze.txt 2>&1
echo INFER_ANALYZE_DONE
