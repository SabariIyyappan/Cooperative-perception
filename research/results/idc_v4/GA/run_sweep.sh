#!/bin/bash
# GA peer-yaw sweep: waits for the unmodified-HEAL OPV2V run, then sweeps 4 HEAL models x {OPV2V, v3}
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
G=/home/wencen/cav_research/results/idc_v4/GA
cd /home/wencen/cav_research/CoAlign
# (wait loop removed: it matched its own launcher shell)
mkdir -p $G/sweep
for m in fcooper cobevt attfuse disco; do
  for src in opv2v v3; do
    [ $src = opv2v ] && D=dataset/OPV2V/test || D=../data/idc_v3/pilot_suite
    [ -f $G/sweep/${m}_${src}.pkl ] && continue
    python -I opencood/tools/idc_v4/heading/sweep.py --model_dir $G/heal_orig/$m --data_dir $D \
        --frames $G/frames_${src}.pkl --out $G/sweep/${m}_${src}.pkl > $G/sweep/${m}_${src}.log 2>&1
  done
done
python opencood/tools/idc_v4/heading/analyze.py --sweeps $G/sweep/*.pkl --out $G/sweep_rows.csv > $G/sweep_tables.txt 2>&1
