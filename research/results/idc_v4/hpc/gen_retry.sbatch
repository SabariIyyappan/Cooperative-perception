#!/bin/bash
# v4 retry fix (DECISIONS 10): C3/C4 retries vary V timing. Pilot sets with known C3/C4 rejections.
#SBATCH -J gen_retry
#SBATCH -p gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=cs002
#SBATCH --array=0-3
#SBATCH -o /home/019098417/jobs/gen_retry_%A_%a.out
T=(X1 M1 T1 X3); t=${T[$SLURM_ARRAY_TASK_ID]}
PORT=$((20000 + (SLURM_JOB_ID % 500) * 10))
D=$HOME/cav_research/data/idc_v4/gen_retry; L=$HOME/cav_research/results/idc_v4/gen_retry/$t
export IDC_VARY_RETRIES=1 PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/py38_site:$HOME/cav_research/CoAlign LD_LIBRARY_PATH=$HOME/hostlibs
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "$(hostname) $t port $PORT"; cd $HOME/cav_research/CoAlign
$HOME/miniconda3/envs/coalign/bin/python -u opencood/tools/idc_v4/generate_hpc.py --templates $t --sets 1 --variant_tries 5 \
    --suite $D/suite --staging $D/staging_$t --log_dir $L --port $PORT
echo "GEN FINISHED rc=$?"
