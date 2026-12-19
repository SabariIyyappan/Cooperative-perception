#!/bin/bash
# RQ1 crash test (open-loop outcomes, PDM planner) for the impaired systems on the v3 pilot suite.
# One (system, variant) per array task: 29 systems x 2 variants (track = primary, heading = secondary).
#SBATCH -J crash
#SBATCH -p cpuqs
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --array=0-57%16
#SBATCH -o /home/019098417/jobs/crash_%A_%a.out
R=$HOME/cav_research; C=$R/results/idc_v4/crash
mapfile -t SYS < <(ls $C/dumps)
VARS=(track heading)
n=${#SYS[@]}; s=${SYS[$((SLURM_ARRAY_TASK_ID % n))]}; v=${VARS[$((SLURM_ARRAY_TASK_ID / n))]}
[ -z "$s" ] && { echo "no system for task $SLURM_ARRAY_TASK_ID"; exit 0; }
out=$C/out/${s}_${v}_pdm.csv
[ -f $out ] && { echo "already done $out"; exit 0; }
echo "$(hostname) $s $v"
X="apptainer exec -B $HOME $HOME/containers/py38.sif env PYTHONPATH=$HOME/py38_site:$R/CoAlign LD_LIBRARY_PATH=$HOME/hostlibs python -u"
cd $R/CoAlign
$X opencood/tools/idc_v4/outcome_openloop.py --data_dir ../data/idc_v3/pilot_suite \
   --labels ../results/idc_v3/P3/labels_v3_suite.pkl --dumps $C/dumps --systems $s --variant $v --planner pdm \
   --workers 16 --out $out.tmp && mv $out.tmp $out && echo TASK DONE
