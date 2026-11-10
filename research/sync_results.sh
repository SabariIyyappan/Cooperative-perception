#!/bin/bash
# Copy briefs, plans, reports and small results (CSV < 1 MiB, PNG, TXT, MD, SH) from the workspace into research/
# before a commit. Large outputs (pickles, per-object CSVs, point clouds, checkpoints) stay outside git in
# ../results and ../data.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"            # /home/wencen/cav_research
mkdir -p "$HERE/briefs" "$HERE/plans" "$HERE/reports" "$HERE/results"
cp "$WS/implementation.md" "$HERE/briefs/implementation_v1.md"
[ -f "$WS/implementation(1).md" ] && cp "$WS/implementation(1).md" "$HERE/briefs/implementation_v2.md"
cp "$WS/SETUP_NOTES.md" "$HERE/briefs/SETUP_NOTES.md"
PLAN="$HOME/.claude/plans/read-the-implemeation-md-for-dapper-giraffe.md"
[ -f "$PLAN" ] && cp "$PLAN" "$HERE/plans/PLAN_S2_upto_G1.md"
PLAN3="$HOME/.claude/plans/i-have-added-a-sorted-petal.md"
[ -f "$PLAN3" ] && cp "$PLAN3" "$HERE/plans/PLAN_V3_P1_P3.md"
for d in visrecall idc idc_bench idc_v3; do
  [ -d "$WS/results/$d" ] || continue
  (cd "$WS/results" && find "$d" -type f \( -name '*.md' -o -name '*.sh' -o -name '*.png' -o -name '*.txt' -o \
      \( -name '*.csv' -size -1024k \) \) ! -name 'log_*' ! -name 'REPORT_*' -print0 |
   while IFS= read -r -d '' f; do mkdir -p "$HERE/results/$(dirname "$f")"; cp "$f" "$HERE/results/$f"; done)
done
for f in "$WS"/results/*/REPORT_*.md; do                 # reports live only in reports/
  [ -f "$f" ] && cp "$f" "$HERE/reports/"
done
echo "synced into $HERE"
