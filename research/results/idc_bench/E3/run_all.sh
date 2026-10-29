#!/bin/bash
# E3 pilot v2 (bug-fixed generator, no tuning): generate -> validate -> visibility -> labels -> inference -> G1 analysis
D=/home/wencen/cav_research/data/idc_bench/pilot_s; O=/home/wencen/cav_research/results/idc_bench/E3
cd /home/wencen/cav_research/CoAlign
for pass in 1 2; do                           # second pass fills scenes lost to simulator crashes
  for seed in $(seq 1 20); do
    for ty in s2_crossing s1_left_turn s5_cut_in; do
      if ! docker ps --filter name=carla912 --format '{{.Status}}' | grep -q Up; then
        docker run -d --rm --name carla912 --gpus all --net=host carlasim/carla:0.9.12 /bin/bash ./CarlaUE4.sh \
          -RenderOffScreen -nosound -carla-rpc-port=2000 >/dev/null; sleep 40
      fi
      timeout 1800 ~/miniconda3/envs/opencda/bin/python opencood/tools/idc_bench/generate.py scenario --type $ty \
        --seed $seed --twin --out_root $D || echo "FAILED $ty $seed"
    done
  done
  for d in $D/*; do [ -f $d/scenario_meta.yaml ] || { mkdir -p ${D}_incomplete; mv $d ${D}_incomplete/$(basename $d)_$(date +%s); }; done
done
echo GENERATION_DONE $(ls $D | wc -l)
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
python opencood/tools/idc_bench/validate_scenes.py --data_dir $D --out_dir $O > $O/log_validate.txt 2>&1
python opencood/tools/visrecall/compute_visibility.py --data_dir $D --out $O/visibility_pilot_s.pkl --workers 8 > $O/log_vis.txt 2>&1
python opencood/tools/idc_bench/label_bench.py --data_dir $D --vis $O/visibility_pilot_s.pkl --out_dir $O --tag pilot_s --workers 8 > $O/log_label.txt 2>&1
for m in fusion_noBA ego_only; do
  python opencood/tools/idc_bench/run_bench.py --data_dir $D --model_dir opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05 \
    --mode $m --noise 0 --out_dir $O/dumps --num_workers 4 > $O/log_infer_$m.txt 2>&1
done
python opencood/tools/idc_bench/analyze_bench.py --labels $O/labels_pilot_s.pkl --dumps $O/dumps --data_dir $D --out_dir $O > $O/log_analyze.txt 2>&1
echo ALL_DONE
