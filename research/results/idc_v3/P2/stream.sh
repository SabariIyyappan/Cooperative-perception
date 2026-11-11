#!/bin/bash
# usage: stream.sh <name> <port> <container> "<templates>" <sets>   (one generation stream on one CARLA server)
cd /home/wencen/cav_research/CoAlign
~/miniconda3/envs/coalign/bin/python -u opencood/tools/idc_v3/construct/accept.py --templates $4 --sets $5 \
    --suite ../data/idc_v3/pilot_suite --staging ../data/idc_v3/staging_$1 --log_dir ../results/idc_v3/P2/gen_$1 \
    --port $2 --carla_name $3 --layout_tries 6 --variant_tries 3 >> ../results/idc_v3/P2/log_$1.txt 2>&1
echo "STREAM $1 [$4] DONE" >> ../results/idc_v3/P2/log_$1.txt
