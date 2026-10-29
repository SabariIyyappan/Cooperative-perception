# S0 (visrecall, formerly "RQ1"): Does robust fusion suppress objects only one car can see?

Research question: robust collaborative-perception methods work by agreement between cars. Do they
throw away objects that only one agent sees, and does the overall AP score hide it?

**Answer (OPV2V test, CoAlign weights):** No. CoAlign's pose correction does not suppress objects only
a neighbour sees; under pose noise it recovers them best. But those objects are the most fragile as
noise grows, and overall AP hides it.

> **Correction (2026-10-24).** The first version counted the ego car's own body as a ground-truth object
> (peers list the ego among their vehicles). 917 of the 2,276 "peer-only" objects were the ego body, detected
> at about 0.94, which made peer-only recall look higher and steadier. `analyze_visrecall.py` now drops the ego body
> by default (`--include_ego` reproduces the old numbers). The conclusion holds, and the fragility is larger.
> AP is the library's evaluation and is unchanged.

Dashboard (private until shared): https://claude.ai/artifact/TTp7AdnT8yeVwFS5USHof8

## What was run

Same trained CoAlign network, three ways, on 2,170 test frames, at pose noise σ = 0, 0.1, 0.2, 0.4, 0.8
(σ metres of position error and σ degrees of heading error; identical noisy poses for every model):

| Mode | What the ego uses |
|---|---|
| `ego_only` | its own LiDAR only (no fusion) |
| `fusion_noBA` | neighbours' features merged, poses uncorrected |
| `fusion_BA` | CoAlign: poses corrected by box alignment, then merged |

## How objects are classified

1. **Count laser points.** For every real object and every car, count that car's own LiDAR points inside
   the object's 3D box (true poses, ignoring points within 0.2 m of the box bottom).
2. **"Saw it" = 3 or more points.** The visible set V is the cars (used in that frame) that saw it.
3. **Classes:** `co_visible` (|V| ≥ 2), `ego_only` (V = ego), `peer_only` (|V| = 1, not the ego), none (|V| = 0).
4. **The ego's own body is not an object** for these counts (it is in the library GT because peers list it).

A geometric ray cast against other vehicle boxes is stored as a cross-check (about 90% agreement).
Thresholds of 1 and 10 points, ray-cast labels, and excluding connected cars give the same conclusion.

## Results (recall at IoU 0.7, σ = 0 → 0.8)

| Mode | AP70 | Seen by 2+ cars | Ego only | Peer only |
|---|---|---|---|---|
| Fusion, no alignment | 0.915 → 0.755 | 0.961 → 0.824 | 0.906 → 0.891 | **0.655 → 0.097** |
| CoAlign | 0.913 → 0.841 | 0.960 → 0.903 | 0.907 → 0.896 | **0.639 → 0.366** |
| No fusion | 0.743 | 0.847 | 0.893 | 0.100 |

Object counts: 25,164 seen by 2+ cars, 3,564 ego only, 1,359 peer only (4.4 %), 576 seen by nobody.
Box alignment's effect on peer-only recall (CoAlign − no alignment, 95 % scenario-bootstrap CI): −0.015
[−0.027, −0.005] at σ = 0, then +0.06, +0.18, +0.32, +0.27 at σ = 0.1, 0.2, 0.4, 0.8 (all CIs above 0).
Under the largest noise without alignment, peer-only recall falls to the no-fusion level (0.10), while AP
still reads 0.755.

Our CoAlign AP matches the authors' published values at σ = 0, 0.2 and 0.4 (0.913 / 0.901 / 0.889).

## Files

| File | Purpose |
|---|---|
| `compute_visibility.py` | per object and car: LiDAR point count plus geometric ray cast |
| `visrecall_utils.py` | seeded noise per sample, ground truth that keeps object ids, id-aware matching, ego-only slicing |
| `run_visrecall_sweep.py` | noise sweep for one mode; dumps per-frame matches |
| `analyze_visrecall.py` | recall by class, bootstrap intervals, alignment effect, label agreement |
| `plot_visrecall.py` | recall-vs-noise and alignment-effect figures |

## Reproduce

```bash
conda activate coalign && cd CoAlign
python opencood/tools/visrecall/compute_visibility.py --data_dir dataset/OPV2V/test \
    --out ../results/visrecall/visibility_opv2v_test.pkl
for m in fusion_BA fusion_noBA ego_only; do
  python opencood/tools/visrecall/run_visrecall_sweep.py \
    --model_dir opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05 \
    --mode $m --out_dir ../results/visrecall
done
python opencood/tools/visrecall/analyze_visrecall.py --results_dir ../results/visrecall
python opencood/tools/visrecall/plot_visrecall.py --results_dir ../results/visrecall --iou 0.7
```

The library code is unchanged, so the baseline reproduction still holds.

## Limits and next steps

- "Fusion without alignment" is CoAlign's network with a step turned off, not an independently trained
  model (e.g. V2X-ViT). Standard No-Fusion and V2X-ViT models still need to be trained.
- CoAlign uses agreement only to correct poses, not to filter detections. A consensus-filtering method
  is untested.
- RQ2 (did not see vs could not see) will use ray casting through each neighbour's point cloud.
