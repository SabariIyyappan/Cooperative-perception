#!/bin/bash
# Phase 3 audit (brief §8 Phase 3, plan Steps 5-6): CP models on the v3 pilot suite, then metrics_v3.
# GPU jobs run one at a time. CARLA is stopped first (generation is finished), freeing the GPU and CPU.
set -u
cd /home/wencen/cav_research/CoAlign
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
S=../data/idc_v3/pilot_suite
O=../results/idc_v3/P3
D=$O/dumps
MD=opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05
mkdir -p $D $O/heal $O/logs
docker stop carla912 carla912b >/dev/null 2>&1 || true   # free the GPU (8 GB) for the detectors

# 0. labels and visibility of the suite (from the acceptance caches)
python opencood/tools/idc_v3/suite_tools.py combine --suite $S --caches ../results/idc_v3/P1/gen/cache \
    ../results/idc_v3/P2/gen_a/cache ../results/idc_v3/P2/gen_b/cache --out_dir $O > $O/logs/combine.txt 2>&1

run() { local log=$1; shift; [ -f $O/logs/$log.done ] && return 0
        python "$@" > $O/logs/$log.txt 2>&1 && touch $O/logs/$log.done; }

# 1. CoAlign w/o BA: ego-only, fusion with the pose-noise sweep (brief §3 robustness)
run coalign_ego opencood/tools/idc_bench/run_bench.py --data_dir $S --model_dir $MD --mode ego_only --noise 0 --out_dir $D
run coalign_fusion opencood/tools/idc_bench/run_bench.py --data_dir $S --model_dir $MD --mode fusion_noBA \
    --noise 0 0.1 0.2 0.4 0.8 --out_dir $D
BASE=$D/fusion_noBA/noise_0/frames.pkl

# 2. HEAL detectors through HEAL's native pipeline, scored against the CoAlign dump's GT and frames
for det in attfuse fcooper disco cobevt; do
  for mode in fusion ego_only; do
    [ "$mode" = ego_only ] && [ "$det" != attfuse ] && [ "$det" != cobevt ] && continue
    run heal_${det}_${mode} -I opencood/tools/idc_bench/run_bench_heal.py detect_native --detector $det --mode $mode \
        --base $BASE --data_dir $S --out $O/heal/${det}_${mode}.pkl
    run merge_${det}_${mode} opencood/tools/idc_bench/run_bench_heal.py merge --pred $O/heal/${det}_${mode}.pkl \
        --base $BASE --out_dir $D
  done
done

# 3. V2X impairments (CoAlign; impairments are wired into run_bench.py only)
for il in latency:1 latency:2 latency:3 latency:5 loss:0.1 loss:0.3 loss:0.5 drop:0.3 drop:0.5 target:0 target_rand:0; do
  imp=${il%%:*}; lev=${il##*:}
  run coalign_${imp}${lev} opencood/tools/idc_bench/run_bench.py --data_dir $S --model_dir $MD --mode fusion_noBA \
      --noise 0 --out_dir $D --impair $imp --level $lev --labels $O/targets_suite.pkl
done

# 4. metrics
M="opencood/tools/idc_v3/metrics_v3.py --labels $O/labels_v3_suite.pkl"
python $M --dumps $D --models fusion_noBA ego_only heal_attfuse_fusion heal_fcooper_fusion heal_disco_fusion \
    heal_cobevt_fusion heal_attfuse_ego_only heal_cobevt_ego_only \
    --group_by target_condition template family occluder_kind connected_occluder town \
    --out_dir $O/metrics_models > $O/logs/metrics_models.txt 2>&1
python $M --dumps $D \
    --group_by target_condition --out_dir $O/metrics_robust --reps 500 > $O/logs/metrics_robust.txt 2>&1
echo AUDIT DONE
