#!/bin/bash
# Copy briefs, reports and small results (CSV < 1 MiB, PNG, MD) from the workspace into research/ before a commit.
# Large outputs (pickles, per-object CSVs, point clouds, checkpoints) stay outside git in ../results and ../data.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"            # /home/wencen/cav_research
mkdir -p "$HERE/briefs" "$HERE/reports" "$HERE/results"
cp "$WS/implementation.md" "$HERE/briefs/implementation_v1.md"
[ -f "$WS/implementation(1).md" ] && cp "$WS/implementation(1).md" "$HERE/briefs/implementation_v2.md"
cp "$WS/SETUP_NOTES.md" "$HERE/briefs/SETUP_NOTES.md"
for d in rq1_fixed rq1_v1_withego idc idc_bench; do
  [ -d "$WS/results/$d" ] || continue
  (cd "$WS/results" && find "$d" -type f \( -name '*.md' -o -name '*.sh' -o -name '*.png' -o -name '*.txt' -o \( -name '*.csv' -size -1024k \) \) \
     ! -name 'log_*' -print0 | while IFS= read -r -d '' f; do mkdir -p "$HERE/results/$(dirname "$f")"; cp "$f" "$HERE/results/$f"; done)
done
for f in "$HERE"/results/idc/GATE_REPORT.md "$HERE"/results/idc_bench/GATE_*.md; do
  [ -f "$f" ] && cp "$f" "$HERE/reports/"
done
echo "synced into $HERE"
