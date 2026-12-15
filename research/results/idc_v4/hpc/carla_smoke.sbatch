#!/bin/bash
#SBATCH -J carla_smoke
#SBATCH -p gpuqs
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH --exclude=cs002
#SBATCH -o /home/019098417/jobs/carla_smoke_%j.out
C=$HOME/containers; PORT=$((2000 + RANDOM % 1000 * 3))
echo "node $(hostname) port $PORT"; nvidia-smi -L
apptainer exec --nv -B $HOME/carla_saved:/home/carla/CarlaUE4/Saved $C/carla_0.9.12.sif /home/carla/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 -RenderOffScreen -nosound \
    -carla-rpc-port=$PORT > $HOME/jobs/carla_server_$SLURM_JOB_ID.log 2>&1 &
SRV=$!
for i in $(seq 1 30); do sleep 5; ss -ltn | grep -q $PORT && break; done; echo "server up after $((i*5))s"
PY="apptainer exec -B $HOME $C/py37.sif env PYTHONPATH=$HOME/py37_site python -u"
cd $HOME/CoAlign
for job in "X1 10100 C1 1" "L1 70103 C1 1" "M1 60101 C5 1"; do
  set -- $job; t0=$(date +%s)
  $PY opencood/tools/idc_v3/construct/build.py --template $1 --layout_seed $2 --condition $3 --matched_set $4 \
      --variant_try 0 --out_root $HOME/data/idc_v3/hpc_smoke --port $PORT
  echo "BUILD $1 $3 rc=$? $(( $(date +%s) - t0 ))s"
done
kill $SRV; echo SMOKE DONE
