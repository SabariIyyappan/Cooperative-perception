#!/bin/bash
# Full split (DECISIONS 11). One array task per (part, template); resumes from its attempts.csv and the shared suite.
# Tasks 0-9: main matched, 10-19: main C1 only, 20-25: held out (Town10HD). Run one small test first:
#   sbatch --array=0,20 --export=ALL,SETS=60-60,OUT=gen_full_test gen_full.sbatch
#SBATCH -J gen_full
#SBATCH -p gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 24:00:00
#SBATCH --exclude=cs002
#SBATCH --array=0-25
#SBATCH -o /home/019098417/jobs/gen_full_%A_%a.out
I=$SLURM_ARRAY_TASK_ID; R=$HOME/cav_research
ALL=(X1 X2 X3 T1 T2 M1 L1 L2 R1 P1); MAIN="Town03 Town04 Town05"
if   [ $I -lt 10 ]; then part=main;    t=${ALL[$I]};         sets=11-26; towns=$MAIN;    conds="C1 C2 C3 C4 C5"
elif [ $I -lt 20 ]; then part=main_c1; t=${ALL[$((I-10))]};  sets=27-44; towns=$MAIN;    conds="C1"
else                     part=heldout; t=${ALL[$((I-20))]};  sets=61-70; towns=Town10HD; conds="C1 C2 C3 C4 C5"; fi
sets=${SETS:-$sets}; OUT=${OUT:-full}
suite=full_suite; [ $part = heldout ] && suite=heldout_suite
PORT=$((20000 + (SLURM_JOB_ID % 500) * 10))
D=$R/data/idc_v4/$OUT; L=$R/results/idc_v4/$OUT/${part}_$t
export IDC_VARY_RETRIES=1 PYTHONNOUSERSITE=1 PYTHONPATH=$HOME/py38_site:$R/CoAlign LD_LIBRARY_PATH=$HOME/hostlibs
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p $D/$suite $L; echo "$(hostname) port $PORT $part $t sets $sets towns $towns"; cd $R/CoAlign
$HOME/miniconda3/envs/coalign/bin/python -u opencood/tools/idc_v4/generate_hpc.py --templates $t --sets $sets \
    --towns $towns --conditions $conds --layout_tries 6 --variant_tries 5 --suite $D/$suite \
    --staging $D/staging_${part}_$t --log_dir $L --port $PORT
echo "GEN FINISHED $part $t rc=$?"
