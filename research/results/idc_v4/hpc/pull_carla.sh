#!/bin/bash
module load apptainer/1.3.2
export APPTAINER_TMPDIR=$HOME/.apptainer_tmp APPTAINER_CACHEDIR=$HOME/.apptainer_cache
cd $HOME/containers
apptainer pull --disable-cache carla_0.9.12.sif docker://carlasim/carla:0.9.12 && echo PULL DONE
