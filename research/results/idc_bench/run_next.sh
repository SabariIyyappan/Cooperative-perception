#!/bin/bash
# Restart queue after G2 (DECISIONS 12, user-approved 2026-10-30). One GPU job at a time, in this order:
#   1. S2 scale-up at two speeds -> binary PCD -> pooled S2 validation, visibility, labels, closed loop, RQ1/RQ2
#   2. Track R3 with HEAL's native pipeline (run_R3_native.sh)
#   3. Track R4 / E6 pilot on the pilot S2 scenes (CoAlign w/o BA under every impairment)
#   4. Track M step M1 (run_M1.sh)
# Waits for the PCD conversion of the existing data first, so the disk has room.
set -u
R=/home/wencen/cav_research/results/idc_bench; D=/home/wencen/cav_research/data/idc_bench
CO=/home/wencen/cav_research/CoAlign; MODEL=opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
cd $CO
while pgrep -f "pcd_to_binary[.]py" >/dev/null; do sleep 60; done
echo "$(date +%T) start"

# ---- 1. S2 scale-up (seeds 201-220, four specs, hazard + twin)
T=$D/s2_scale; O=$R/S2_scale; mkdir -p $T $O
for pass in 1 2; do
  for seed in $(seq 201 220); do
    for ty in s2_crossing s2_crossing_occ_opv2v s2_crossing_slow s2_crossing_occ_opv2v_slow; do
      if ! docker ps --filter name=carla912 --format '{{.Status}}' | grep -q Up; then
        docker run -d --rm --name carla912 --gpus all --net=host carlasim/carla:0.9.12 /bin/bash ./CarlaUE4.sh \
          -RenderOffScreen -nosound -carla-rpc-port=2000 >/dev/null; sleep 40
      fi
      timeout 1800 ~/miniconda3/envs/opencda/bin/python opencood/tools/idc_bench/generate.py scenario --type $ty \
        --seed $seed --twin --out_root $T >> $O/log_generate.txt 2>&1 || echo "FAILED $ty $seed" >> $O/log_generate.txt
    done
  done
  for d in $T/*; do [ -f $d/scenario_meta.yaml ] || { mkdir -p ${T}_incomplete; mv $d ${T}_incomplete/$(basename $d)_$(date +%s); }; done
done
docker stop carla912 >/dev/null 2>&1
nice -n 19 python opencood/tools/idc_bench/pcd_to_binary.py --roots $T --workers 3 > $O/log_pcd.txt 2>&1
# pooled S2 set: the tuned round's S2 scenes plus this round (symlinks)
P=$D/s2_pooled; mkdir -p $P
for d in $D/tuned/s2_crossing* $T/s2_crossing*; do ln -sfn $d $P/$(basename $d); done
OP=$R/S2_pooled; mkdir -p $OP
python opencood/tools/idc_bench/validate_scenes.py --data_dir $P --out_dir $OP > $OP/log_validate.txt 2>&1
python opencood/tools/visrecall/compute_visibility.py --data_dir $P --out $OP/visibility_pooled.pkl --workers 6 > $OP/log_vis.txt 2>&1
python opencood/tools/idc_bench/label_bench.py --data_dir $P --vis $OP/visibility_pooled.pkl --out_dir $OP --tag pooled --workers 6 > $OP/log_label.txt 2>&1
python opencood/tools/idc_bench/analyze_bench.py --labels $OP/labels_pooled.pkl --data_dir $P --out_dir $OP \
  --exclude_invalid $OP/validation.csv > $OP/log_analyze.txt 2>&1
python opencood/tools/idc_bench/closed_loop.py --data_dir $P --vis $OP/visibility_pooled.pkl --out_dir $OP/closed_loop \
  --validation $OP/validation.csv --workers 6 > $OP/log_closed_loop.txt 2>&1
python opencood/tools/idc_bench/analyze_rq12.py --labels $OP/labels_pooled.pkl --out_dir $OP/rq12 > $OP/log_rq12.txt 2>&1
echo "$(date +%T) S2_DONE"

# ---- 2. R3 with HEAL's native pipeline
bash $R/run_R3_native.sh > $R/run_R3_native.log 2>&1
echo "$(date +%T) R3_NATIVE_DONE"

# ---- 3. E6 pilot (S2 crossing scenes of the pilot)
L=$R/E3/labels_pilot_s.pkl; mkdir -p $R/E6_s2
run() { python opencood/tools/idc_bench/run_bench.py --data_dir $D/subset_s2 --model_dir $MODEL --mode fusion_noBA \
          --out_dir $R/E6_s2/dumps --num_workers 4 "$@" >> $R/E6_s2/log_infer.txt 2>&1; }
run --noise 0 0.1 0.2 0.4 0.8
for l in 1 2 3 5; do run --noise 0 --impair latency --level $l; done
for l in 0.1 0.3 0.5; do run --noise 0 --impair loss --level $l; run --noise 0 --impair drop --level $l; done
run --noise 0 --impair target --level 0 --labels $L
run --noise 0 --impair target_rand --level 0 --labels $L
python opencood/tools/idc_bench/analyze_bench.py --labels $L --dumps $R/E6_s2/dumps --data_dir $D/subset_s2 \
  --out_dir $R/E6_s2 > $R/E6_s2/log_analyze.txt 2>&1
echo "$(date +%T) E6_DONE"

# ---- 4. M1
M1_NOWAIT=1 bash $R/M1/run_M1.sh > $R/M1/run_M1.log 2>&1
echo "$(date +%T) ALL_DONE"
