#!/bin/bash
# HEAL detectors (clean + V2X impairments) on the v3 pilot suite, one (detector, condition) per array task.
#SBATCH -J heal_imp
#SBATCH -p gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --exclude=cs002
#SBATCH --array=0-23%8
#SBATCH -o /home/019098417/jobs/heal_imp_%A_%a.out
DETS=(fcooper attfuse disco cobevt)
CONDS=(clean latency:2 target:0 target_rand:0 latency:1 noise:0.2)
det=${DETS[$((SLURM_ARRAY_TASK_ID % 4))]}; il=${CONDS[$((SLURM_ARRAY_TASK_ID / 4))]}
imp=${il%%:*}; lev=${il##*:}
R=$HOME/cav_research; P=../results/idc_v3/P3; O=../results/idc_v4/impair_hpc
mkdir -p $R/results/idc_v4/impair_hpc/{heal,logs,dumps}
case $imp in clean) ex=""; tag=clean;; noise) ex="--noise $lev"; tag=noise$lev;;
     *) ex="--impair $imp --level $lev --labels $P/targets_suite.pkl"; tag=$imp$lev;; esac
[ -f $R/results/idc_v4/impair_hpc/logs/${det}_$tag.done ] && { echo "already done"; exit 0; }
echo "$(hostname) $det $tag"; nvidia-smi -L
# wait for the environment fix (torch 2.0.1+cu118) started on hpc1, then compile the cython op once (lock)
for i in $(seq 1 120); do grep -q "ENV OK" $HOME/containers/fix_torch.log 2>/dev/null && break; sleep 30; done
grep -q "2.0.1+cu118 11.8 0.19.0 1.23.5 ENV OK" $HOME/containers/fix_torch.log || { echo "env not ready"; exit 1; }
B="apptainer exec -B $HOME $HOME/containers/py38.sif env PYTHONPATH=$HOME/py38_site"
( flock 9
  for d in $R/tools/HEAL $R/CoAlign; do
    [ -f $d/opencood/utils/.built_hpc ] && continue
    (cd $d && $B python opencood/utils/setup.py build_ext --inplace > /dev/null 2>&1) && touch $d/opencood/utils/.built_hpc && echo "built cython in $d"
  done ) 9> $HOME/jobs/.cython.lock
X="apptainer exec --nv -B $HOME $HOME/containers/py38.sif env PYTHONPATH=$HOME/py38_site:$R/CoAlign LD_LIBRARY_PATH=$HOME/hostlibs:/.singularity.d/libs python -u"
cd $R/CoAlign
$X opencood/tools/idc_bench/run_bench_heal.py detect_native --detector $det --mode fusion \
    --base $P/dumps/fusion_noBA/noise_0/frames.pkl --data_dir ../data/idc_v3/pilot_suite --out $O/heal/${det}_$tag.pkl $ex \
  && $X opencood/tools/idc_bench/run_bench_heal.py merge --pred $O/heal/${det}_$tag.pkl \
    --base $P/dumps/fusion_noBA/noise_0/frames.pkl --out_dir $O/dumps \
  && touch $R/results/idc_v4/impair_hpc/logs/${det}_$tag.done && echo TASK DONE
