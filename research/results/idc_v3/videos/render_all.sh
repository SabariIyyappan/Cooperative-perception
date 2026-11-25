#!/bin/bash
# Re-render sample suite scenes with roof and top-down RGB cameras (same seeds as the suite)
cd /home/wencen/cav_research/CoAlign
V=../results/idc_v3/videos
S=../data/idc_v3/pilot_suite
for s in X1_m006_C1 X1_m006_C2 X1_m006_C3 X1_m006_C4 X1_m006_C5 X2_m001_C1 X3_m001_C1 T1_m001_C1 T2_m001_C1 M1_m001_C1 L1_m001_C1 L2_m001_C1 R1_m001_C1 P1_m001_C1; do
  [ -f $V/raw/$s/track.json ] && continue
  t=${s%%_*}; c=${s##*_}; ms=$(echo $s | sed 's/.*_m0*\([0-9]*\)_.*/\1/')
  seed=$(grep '^layout_seed:' $S/$s/scenario_meta.yaml | awk '{print $2}')
  vt=$(grep '^variant_try:' $S/$s/scenario_meta.yaml | awk '{print $2}')
  rm -rf $V/raw/$s $V/rec/$s
  echo "$(date +%T) $s seed $seed"
  ~/miniconda3/envs/opencda/bin/python opencood/tools/idc_v3/construct/build.py --template $t --layout_seed $seed \
      --condition $c --matched_set $ms --variant_try $vt --out_root $V/rec --video_dir $V/raw/$s 2>&1 | grep -E "SAVED|Error|NOLAYOUT|NOPEER|NOSECOND"
  rm -rf $V/rec/$s
  sleep 45
done
echo RENDER DONE
