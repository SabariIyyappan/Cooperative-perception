#!/bin/bash
# HEAL's unmodified inference.py on OPV2V test, saving per-frame pred/gt boxes (--save_npy)
source ~/miniconda3/etc/profile.d/conda.sh && conda activate coalign
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
G=/home/wencen/cav_research/results/idc_v4/GA/heal_orig
cd /home/wencen/cav_research/tools/HEAL
for m in fcooper attfuse disco cobevt; do
  [ -f $G/$m/done ] && continue
  PYTHONPATH=/home/wencen/cav_research/tools/HEAL python opencood/tools/inference.py --model_dir $G/$m \
      --fusion_method intermediate --save_npy --no_score --save_vis_interval 100000 > $G/$m/log.txt 2>&1 && touch $G/$m/done
done
