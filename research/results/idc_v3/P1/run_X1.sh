#!/bin/bash
# G1 pilot: X1, 10 matched sets x C1-C5 (accepted scenes go to the pilot suite)
cd /home/wencen/cav_research/CoAlign
~/miniconda3/envs/coalign/bin/python -u opencood/tools/idc_v3/construct/accept.py --templates X1 --sets 1-10 \
    --suite ../data/idc_v3/pilot_suite --staging ../data/idc_v3/staging --log_dir ../results/idc_v3/P1/gen \
    --layout_tries 6 --variant_tries 3
echo X1 DONE
