#!/bin/bash
# Track M step M1 (plan PLAN_S2_RQ1_RQ4.md): does CoDriving run on this 8 GB GPU next to CARLA, and how fast does it
# drive (sets to_mdrive.py --ego_speed)? Runs after run_after_A.sh, since both need the GPU.
#   a. stock MDrive pre-crash scenario A (OPV2V-Safety layout) with codriving
#   b. one ported S2 crossing scene (hazard + benign twin) with codriving and perception_swap_attfuse
# Uses our CARLA 0.9.12 Docker image (not MDrive's patched build) on port 2000. GPU memory is sampled every 2 s.
set -u
R=/home/wencen/cav_research/results/idc_bench; O=$R/M1; MD=/home/wencen/cav_research/tools/MDrive
# CARLA 0.9.12 RPC double-close crash (signal 11 after "close: Bad file descriptor"): MDrive's LD_PRELOAD shim
# (tools/close_ebadf_suppress.c), rebuilt against glibc 2.27 symbols for the Docker image.
[ -n "${M1_NOWAIT:-}" ] || until grep -q ALL_DONE $R/run_after_A.log 2>/dev/null; do sleep 60; done
set +u   # conda's activate.d scripts read unset variables
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tcp_codriving || { echo "env tcp_codriving missing" > $O/FAILED; exit 1; }
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib   # system CUDA 11.8 libcublasLt clashes with torch cu113 cuBLAS (CUBLAS_STATUS_INVALID_VALUE)
pip install -q /home/wencen/cav_research/tools/carla_0.9.12_PythonAPI/carla/dist/carla-0.9.12-cp37-cp37m-manylinux_2_27_x86_64.whl >> $O/log_setup.txt 2>&1
export CARLA_ROOT=/home/wencen/cav_research/tools/carla912_root
export PYTHONPATH=$CARLA_ROOT/PythonAPI:$CARLA_ROOT/PythonAPI/carla
docker rm -f carla912 >/dev/null 2>&1; docker run -d --name carla912 --gpus all --net=host -v $MD/tools/close_ebadf_suppress_glibc227.so:/opt/rpc_shim.so:ro -e LD_PRELOAD=/opt/rpc_shim.so carlasim/carla:0.9.12 /bin/bash ./CarlaUE4.sh \
  -RenderOffScreen -nosound -carla-rpc-port=2000 >/dev/null; sleep 40
(while true; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader >> $O/gpu.csv; sleep 2; done) &
MON=$!
cd $MD
timeout 3600 env -u CONDA_DEFAULT_ENV python tools/run_custom_eval.py --no-auto-workers-per-gpu --no-auto-conda-reexec --planner codriving --routes-dir scenarioset/interaction/precrash/A \
  --port 2000 --no-start-carla --results-tag m1_precrashA_codriving > $O/log_precrashA_codriving.txt 2>&1
for s in s2_crossing_seed0003 s2_crossing_seed0003_benign; do
  for p in codriving perception_swap_attfuse; do
    timeout 3600 env -u CONDA_DEFAULT_ENV python tools/run_custom_eval.py --no-auto-workers-per-gpu --no-auto-conda-reexec --planner $p --routes-dir scenarioset/idc_bench_s2/$s \
      --port 2000 --no-start-carla --results-tag m1_${s}_$p > $O/log_${s}_$p.txt 2>&1
  done
done
kill $MON; docker logs carla912 > $O/carla_server.log 2>&1; docker stop carla912 >/dev/null 2>&1; docker rm carla912 >/dev/null 2>&1
echo M1_DONE > $O/DONE
