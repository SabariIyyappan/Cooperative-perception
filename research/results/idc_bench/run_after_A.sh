#!/bin/bash
# Unattended GPU chain after Phase A (plan PLAN_S2_RQ1_RQ4.md). Steps in priority order; each logs to its folder.
#   1. Track R3: HEAL detectors (AttFuse already detected) -> merged dumps -> RQ3 metrics and detection/driving tables
#   2. Phase C: tuned scenes (DECISIONS 10) -> validation -> visibility -> labels -> closed loop -> RQ1/RQ2 -> G2 tables
#   3. Track R4 (E6 pilot, S2 crossing scenes only): CoAlign w/o BA under every impairment
set -u
R=/home/wencen/cav_research/results/idc_bench; D=/home/wencen/cav_research/data/idc_bench
SP=/tmp/claude-1000/-home-wencen-cav-research/382d5967-d5dc-4799-84c5-35036f9e1436/scratchpad
CO=/home/wencen/cav_research/CoAlign; MODEL=opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
cd $CO
while pgrep -f "run_bench_heal.py detect" >/dev/null; do sleep 30; done
BASE=$R/E3/dumps/fusion_noBA/noise_0/frames.pkl
# ---- 1. R3
[ -f $SP/heal_smoke.pkl ] && mv $SP/heal_smoke.pkl $R/E5/heal_attfuse_fusion.pkl
for det in fcooper disco cobevt; do
  [ -f $R/E5/heal_${det}_fusion.pkl ] || python -I opencood/tools/idc_bench/run_bench_heal.py detect --detector $det \
    --base $BASE --data_dir $D/pilot_s --out $R/E5/heal_${det}_fusion.pkl > $R/E5/log_detect_$det.txt 2>&1
done
for det in attfuse fcooper disco cobevt; do
  [ -f $R/E5/heal_${det}_fusion.pkl ] && python opencood/tools/idc_bench/run_bench_heal.py merge \
    --pred $R/E5/heal_${det}_fusion.pkl --base $BASE --out_dir $R/E5/dumps >> $R/E5/log_merge.txt 2>&1
done
mkdir -p $R/E5/all_dumps
for m in fusion_noBA ego_only; do ln -sfn $R/E3/dumps/$m $R/E5/all_dumps/coalign_$m; done
for m in $R/E5/dumps/*; do ln -sfn $m $R/E5/all_dumps/$(basename $m); done
python opencood/tools/idc_bench/metrics.py --labels $R/E3/labels_pilot_s.pkl --dumps $R/E5/all_dumps \
  --out_dir $R/E5 > $R/E5/log_metrics.txt 2>&1
python opencood/tools/idc_bench/analyze_bench.py --labels $R/E3/labels_pilot_s.pkl --dumps $R/E5/all_dumps \
  --data_dir $D/pilot_s --out_dir $R/E5 > $R/E5/log_analyze.txt 2>&1
echo R3_DONE
# ---- 2. Phase C
T=$D/tuned; mkdir -p $T
for pass in 1 2; do
  for seed in $(seq 101 120); do
    for ty in s2_crossing s1_left_turn s5_cut_in s2_crossing_occ_opv2v; do
      if ! docker ps --filter name=carla912 --format '{{.Status}}' | grep -q Up; then
        docker run -d --rm --name carla912 --gpus all --net=host carlasim/carla:0.9.12 /bin/bash ./CarlaUE4.sh \
          -RenderOffScreen -nosound -carla-rpc-port=2000 >/dev/null; sleep 40
      fi
      timeout 1800 ~/miniconda3/envs/opencda/bin/python opencood/tools/idc_bench/generate.py scenario --type $ty \
        --seed $seed --twin --out_root $T >> $R/C_tuned/log_generate.txt 2>&1 || echo "FAILED $ty $seed" >> $R/C_tuned/log_generate.txt
    done
  done
  for d in $T/*; do [ -f $d/scenario_meta.yaml ] || { mkdir -p ${T}_incomplete; mv $d ${T}_incomplete/$(basename $d)_$(date +%s); }; done
done
docker stop carla912 >/dev/null 2>&1
python opencood/tools/idc_bench/validate_scenes.py --data_dir $T --out_dir $R/C_tuned > $R/C_tuned/log_validate.txt 2>&1
python opencood/tools/visrecall/compute_visibility.py --data_dir $T --out $R/C_tuned/visibility_tuned.pkl --workers 8 > $R/C_tuned/log_vis.txt 2>&1
python opencood/tools/idc_bench/label_bench.py --data_dir $T --vis $R/C_tuned/visibility_tuned.pkl --out_dir $R/C_tuned --tag tuned --workers 8 > $R/C_tuned/log_label.txt 2>&1
python opencood/tools/idc_bench/analyze_bench.py --labels $R/C_tuned/labels_tuned.pkl --data_dir $T --out_dir $R/C_tuned > $R/C_tuned/log_analyze.txt 2>&1
python opencood/tools/idc_bench/closed_loop.py --data_dir $T --vis $R/C_tuned/visibility_tuned.pkl --out_dir $R/C_tuned/closed_loop \
  --validation $R/C_tuned/validation.csv --workers 8 > $R/C_tuned/log_closed_loop.txt 2>&1
python opencood/tools/idc_bench/analyze_rq12.py --labels $R/C_tuned/labels_tuned.pkl --out_dir $R/C_tuned/rq12 > $R/C_tuned/log_rq12.txt 2>&1
echo C_DONE
# ---- 3. R4 / E6 pilot (S2 crossing scenes)
L=$R/E3/labels_pilot_s.pkl
run() { python opencood/tools/idc_bench/run_bench.py --data_dir $D/subset_s2 --model_dir $MODEL --mode fusion_noBA \
          --out_dir $R/E6_s2/dumps --num_workers 4 "$@" >> $R/E6_s2/log_infer.txt 2>&1; }
run --noise 0 0.1 0.2 0.4 0.8
for l in 1 2 3 5; do run --noise 0 --impair latency --level $l; done
for l in 0.1 0.3 0.5; do run --noise 0 --impair loss --level $l; run --noise 0 --impair drop --level $l; done
run --noise 0 --impair target --level 0 --labels $L
run --noise 0 --impair target_rand --level 0 --labels $L
python opencood/tools/idc_bench/analyze_bench.py --labels $L --dumps $R/E6_s2/dumps --data_dir $D/subset_s2 \
  --out_dir $R/E6_s2 > $R/E6_s2/log_analyze.txt 2>&1
echo ALL_DONE
