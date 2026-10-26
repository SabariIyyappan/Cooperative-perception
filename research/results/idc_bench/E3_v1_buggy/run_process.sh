#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
cd /home/wencen/cav_research/CoAlign
D=/home/wencen/cav_research/data/idc_bench/pilot_s; O=/home/wencen/cav_research/results/idc_bench/E3
python opencood/tools/idc_bench/validate_scenes.py --data_dir $D --out_dir $O > $O/log_validate.txt 2>&1
python opencood/tools/rq1/compute_visibility.py --data_dir $D --out $O/visibility_pilot_s.pkl --workers 6 > $O/log_vis.txt 2>&1
python opencood/tools/idc_bench/label_bench.py --data_dir $D --vis $O/visibility_pilot_s.pkl --out_dir $O --tag pilot_s --workers 6 > $O/log_label.txt 2>&1
echo CPU_DONE
