#!/bin/bash
# Retest of the revised C3/C4 retries (DECISIONS 10b) on every pilot set (Town03/04/05) with a rejected C3 or C4.
# Accepted pilot scenes are linked in and the pilot try-0 rejections are preloaded, so only retries are built.
#SBATCH -J gen_retry2
#SBATCH -p gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --exclude=cs002
#SBATCH --array=0-7
#SBATCH -o /home/019098417/jobs/gen_retry2_%A_%a.out
JOBS=("X1 1,3,4" "X1 5,9,10" "X3 1,4,5" "X2 1,4" "T2 2,3,4" "T1 1" "L1 2,3" "P1 2,3")
MORE=("M1 1" "M1 2" "" "T2 5" "" "L2 1,5" "" "")
I=$SLURM_ARRAY_TASK_ID; R=$HOME/cav_research
PORT=$((20000 + (SLURM_JOB_ID % 500) * 10))
D=$R/data/idc_v4/gen_retry2; L=$R/results/idc_v4/gen_retry2/job$I
export IDC_VARY_RETRIES=1 PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/py38_site:$R/CoAlign LD_LIBRARY_PATH=$HOME/hostlibs
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p $D/suite $L; [ -f $L/attempts.csv ] || cp $D/pilot_try0.csv $L/attempts.csv
echo "$(hostname) port $PORT"; cd $R/CoAlign
for j in "${JOBS[$I]}" "${MORE[$I]}"; do
  [ -z "$j" ] && continue; set -- $j
  $HOME/miniconda3/envs/coalign/bin/python -u opencood/tools/idc_v4/generate_hpc.py --templates $1 --sets $2 \
      --conditions C3 C4 --variant_tries 5 --suite $D/suite --staging $D/staging_$I --log_dir $L --port $PORT
  echo "GEN FINISHED $j rc=$?"
done
