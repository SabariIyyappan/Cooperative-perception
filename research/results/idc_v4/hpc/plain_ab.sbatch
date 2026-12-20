#!/bin/bash
# AP-gap test A3 (DECISIONS 11): 20 plain scenes x 3 background settings. SEEDS="101" for a small test.
#SBATCH -J plain_ab
#SBATCH -p gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --exclude=cs002
#SBATCH -o /home/019098417/jobs/plain_ab_%j.out
R=$HOME/cav_research; PORT=$((20000 + (SLURM_JOB_ID % 500) * 10))
export PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/py38_site:$R/CoAlign LD_LIBRARY_PATH=$HOME/hostlibs
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "$(hostname) port $PORT"; cd $R/CoAlign
$HOME/miniconda3/envs/coalign/bin/python -u opencood/tools/idc_v4/plain_ab.py \
    --out_root ../data/idc_v4/plain_ab --port $PORT ${SEEDS:+--seeds $SEEDS}
rc=$?; echo "JOB FINISHED rc=$rc"; exit $rc
