#!/bin/bash
# 30-frame check of the HPC detector environment, all 4 HEAL models, clean + one impaired run + merge
#SBATCH -J heal_smoke
#SBATCH -p gpuqs
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:40:00
#SBATCH --exclude=cs002
#SBATCH -o /home/019098417/jobs/heal_smoke_%j.out
R=$HOME/cav_research; P=../results/idc_v3/P3; O=$R/results/idc_v4/hpc_smoke; mkdir -p $O
X="apptainer exec --nv -B $HOME $HOME/containers/py38.sif env PYTHONPATH=$HOME/py38_site:$R/CoAlign LD_LIBRARY_PATH=$HOME/hostlibs:/.singularity.d/libs python -u"
hostname; cd $R/CoAlign
run() { local t=$1; shift; $X opencood/tools/idc_bench/run_bench_heal.py detect_native --mode fusion --base $P/dumps/fusion_noBA/noise_0/frames.pkl \
  --data_dir ../data/idc_v3/pilot_suite --max_frames 30 --out $O/$t.pkl "$@" && echo "OK $t" || echo "FAIL $t"; }
for d in fcooper attfuse disco cobevt; do run ${d}_clean --detector $d; done
run attfuse_latency2 --detector attfuse --impair latency --level 2
run attfuse_target0 --detector attfuse --impair target --level 0 --labels $P/targets_suite.pkl
run attfuse_noise0.2 --detector attfuse --noise 0.2
$X opencood/tools/idc_bench/run_bench_heal.py merge --pred $O/attfuse_latency2.pkl --base $P/dumps/fusion_noBA/noise_0/frames.pkl --out_dir $O/dumps && echo "OK merge" || echo "FAIL merge"
echo SMOKE FINISHED
