# Gate GA: is the heading failure a model property or a bug in our runner?

- **Brief:** `implementation_v4.md` §6.1–6.2. **Pre-registration:** `opencood/tools/idc_v4/DECISIONS.md` (H4).
- **Data:** `results/idc_v4/GA/`: `orig_check.txt`, `sweep/*.pkl`, `sweep_rows.csv`, `sweep_tables.txt`.
- **Date:** 2026-12-13.

## Verdict

**It's the models. HEAL's own unmodified script reproduces the failure, and turning only the witness peer's frame
switches it on and off.**

- F-Cooper and AttFuse meet H4 in full.
- DiscoNet meets it on v3 but only partly on OPV2V.
- CoBEVT is immune, but misses the strict "< 10° in every bin" by one v3 bin (12.5°).
- There is also a second failure that AP can't see: when the peer faces the opposite way, the box points backwards
  (a 180° flip).

## 1. Bug check: HEAL's unmodified `inference.py` on OPV2V test

The only change was the modality-assignment path in the config. The table covers cars that only one peer sees and
gives the median heading error, by the witness peer's yaw relative to the ego.

| Peer angle | n (approx.) | F-Cooper | AttFuse | DiscoNet | CoBEVT |
|---|---|---|---|---|---|
| 0–20°, folded | 600–690 | 2.5° | 2.5° | 2.7° | 2.1° |
| 20–70°, folded | 77–93 | 30° | 26° | 29° | 8° |
| 70–110°, folded | 11–17 | **77°** | **75°** | **74°** | 2.6° |
| 160–180°, signed | 134–160 | **176° (68 % flipped)** | **178° (88 %)** | 6° (43 %) | 5° (33 %) |

Our runner (v3 G2 §6) gave the same pattern, so the failure does not come from our pipeline.

## 2. Controlled sweep: turn only the witness peer's frame

- **What changed:** for each frame we turned the witness peer's frame by θ = 0–180° in 15° steps. The world points
  stayed the same, and every θ got the same circular crop, self-mask and shuffle seed.
- **Frames:** 120 OPV2V-test frames (218 cars) and 120 v3 C1 frames (120 cars).
- **φ:** the peer's yaw relative to the ego after the turn, folded to 0–90°.

The table below gives the median folded heading error, among cars that were detected within 2 m.

| φ | F-Cooper OPV2V / v3 | AttFuse | DiscoNet | CoBEVT |
|---|---|---|---|---|
| 0–15° | 3.9 / 4.5 | 3.5 / 3.7 | 3.5 / 4.2 | 2.5 / 3.0 |
| 15–35° | 15.8 / 16.7 | 12.9 / 18.0 | 14.0 / 21.4 | 5.2 / 7.4 |
| 35–55° | 28.4 / 35.1 | 24.2 / 38.5 | 26.7 / 42.1 | 4.4 / **12.5** |
| 55–75° | 70.6 / 65.6 | 45.5 / 66.5 | 22.7 / 65.4 | 3.6 / 8.3 |
| 75–90° | **83.4 / 82.5** | **83.1 / 86.4** | **45.7** / 84.7 | 2.6 / 4.3 |

At φ = 75–90°, the share of boxes off by more than 45° is 0.68–0.97 for F-Cooper and AttFuse, against ≤ 0.08 for
CoBEVT. The error rises smoothly with φ, so the box follows the peer's frame and not the car.

**H4 check** (pre-registered: > 60° at φ ≥ 75°, < 10° at φ ≤ 15°, immune model < 10° everywhere):

| Model | Result |
|---|---|
| F-Cooper | met on both datasets |
| AttFuse | met on both datasets |
| DiscoNet | met on v3; on OPV2V only 45.7° at φ ≥ 75° (a weaker effect, half of the boxes are > 45° off) |
| CoBEVT | immune in practice; strict criterion missed in one v3 bin (35–55°: 12.5°) |

### Opposite-facing peer (signed error, cars detected)

| φ signed | Data | F-Cooper | AttFuse | DiscoNet | CoBEVT |
|---|---|---|---|---|---|
| 0–15° | v3 | 3.7° (10 % flipped) | 4.8° (12 %) | 12.2° (44 %) | 4.6° (23 %) |
| 165–180° | v3 | **165.5° (65 %)** | **173.9° (82 %)** | **162.7° (55 %)** | 4.6° (15 %) |
| 165–180° | OPV2V | 8.9° (36 %) | 8.1° (43 %) | 3.5° (16 %) | 2.5° (12 %) |

On v3, an opposite-facing witness makes the three models point the box backwards most of the time. This is invisible
to AP and to any folded heading check, because the box corners land in the same place.

### A side effect: detection drops too

Turning the peer also costs hits: the 2 m hit rate falls as φ grows.

| Model, OPV2V | θ = 0 | Worst θ |
|---|---|---|
| AttFuse | 0.73 | 0.33 |
| DiscoNet | 0.79 | 0.54 |
| CoBEVT | 0.87 | 0.65 |
| F-Cooper | 0.86 | 0.70 |

So rotation hurts recall in every model, CoBEVT included, but only the three per-pixel fusion models also get the
heading wrong.

## 3. Limits

- The direction classifier has 2 bins, so the 10–20 % signed flips at φ ≈ 0 for every model are baseline noise.
  Compare against that baseline, not against 0.
- The sweep is a counterfactual: real peers are not turned. The real-world rate depends on how often a peer sits at
  an angle to the ego. That's v3 C1 (often about 90°) and OPV2V (mostly 0° or 180°).
- CoAlign was not swept; it uses a different pipeline. It was correct in the v3 box check.
- The cause is not proven yet. Code reading points to `proj_first: false` plus no rotation augmentation in training
  (DECISIONS §2). That is the next step for RQ2 (§6.3).
  *Correction, 2026-12-19:* CoAlign and CoBEVT also use `proj_first: false`, so it cannot explain why only three models
  fail. The main difference in the code is the fusion step. F-Cooper, AttFuse and DiscoNet fuse each map cell separately
  and decode it with 1x1 convolutions. CoBEVT attends over neighbouring cells, and CoAlign fuses at three scales and
  decodes the result further. Not tested yet; a retrained F-Cooper with spatial layers after fusion would test it.
- Effect on driving: see `REPORT_V4_CRASH.md` section 6.

## 4. Decision (STOP)

**Decided 2026-12-13: option 1, keep RQ2 as planned.**

GA passes in substance. The options:

1. **Keep RQ2 as planned (recommended).** Next steps:
   - cause analysis (count witness angles in OPV2V train; a feature probe);
   - the yaw-augmentation fine-tune on HPC (needs OPV2V train);
   - real-data check (V2V4Real, DAIR-V2X).
   - RQ1 then adds an "oracle with rotated headings" reference system.
2. **Keep RQ2 as a finding only.** Report it and skip the fix, which saves HPC time for RQ1.
3. **Drop RQ2.** Not recommended: this is the paper's most novel result.

Also to decide: whether to re-state H4 for DiscoNet and CoBEVT as "met in part". Changing the thresholds after
seeing results would not be honest. The pre-registered result stays as written above.
