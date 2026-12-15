#!/bin/bash
# HEAL detectors under V2X impairments on the v3 pilot suite (plan weeks 2-3). Resumable: finished runs leave .done.
set -u
cd /home/wencen/cav_research/CoAlign
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
S=../data/idc_v3/pilot_suite; P=../results/idc_v3/P3; O=../results/idc_v4/impair
BASE=$P/dumps/fusion_noBA/noise_0/frames.pkl
mkdir -p $O/heal $O/logs $O/dumps
run() { local log=$1; shift; [ -f $O/logs/$log.done ] && return 0
        python "$@" > $O/logs/$log.txt 2>&1 && touch $O/logs/$log.done; }
for il in latency:2 target:0 target_rand:0 latency:1 noise:0.2; do
  imp=${il%%:*}; lev=${il##*:}
  for det in fcooper attfuse disco cobevt; do
    if [ $imp = noise ]; then ex="--noise $lev"; tag=noise$lev; else ex="--impair $imp --level $lev --labels $P/targets_suite.pkl"; tag=$imp$lev; fi
    run ${det}_$tag -I opencood/tools/idc_bench/run_bench_heal.py detect_native --detector $det --mode fusion \
        --base $BASE --data_dir $S --out $O/heal/${det}_$tag.pkl $ex
    run merge_${det}_$tag opencood/tools/idc_bench/run_bench_heal.py merge --pred $O/heal/${det}_$tag.pkl \
        --base $BASE --out_dir $O/dumps
  done
done
echo IMPAIR DONE
