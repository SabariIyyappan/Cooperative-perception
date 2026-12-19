# Crash test on the impaired systems (v3 pilot, exploratory)

Date: 2026-12-19. 30 systems: 5 fusion models x 6 V2X conditions. 176 scenes, 47 C1 scenes with an avoidable event
window. Open loop, PDM planner. Definitions: `DECISIONS.md` §5-8. HPC job 194553. CoAlign uses laptop detections, the
HEAL models HPC detections.
Scripts: `idc_v4/analysis/crash_systems.py`, `heading_effect.py`. Tables: `research/results/idc_v4/crash/`.

## 1. Share of C1 scenes with an avoidable at-fault collision (track velocity, primary outcome)

| Model | clean | latency 1 | latency 2 | pose noise 0.2 m | random peer dropped | witness dropped |
|---|---|---|---|---|---|---|
| CoAlign | 0.32 | 0.32 | 0.38 | 0.34 | 0.53 | 0.55 |
| CoBEVT | 0.43 | 0.45 | 0.47 | 0.40 | 0.47 | 0.51 |
| F-Cooper | 0.40 | 0.45 | 0.45 | 0.43 | 0.55 | 0.57 |
| AttFuse | 0.38 | 0.45 | 0.47 | 0.45 | 0.55 | 0.53 |
| DiscoNet | 0.47 | 0.43 | 0.45 | 0.47 | 0.51 | 0.53 |

References: oracle_full 0.00, oracle_full_trk 0.11, oracle_ego 0.53, ego-only models 0.53-0.55.
Dropping the witness brings every model back to the ego-only level. One scene is 0.02, so differences between
neighbouring cells are noise.

## 2. Rank correlation of each metric with the crash rate (negative = good)

95 % CI from resampling C1 scenes for the outcome only (metric values held fixed), so the CIs are too narrow.

| Metric | all 30 systems | 20 systems, no dropped peer | mean within condition (5 models each) |
|---|---|---|---|
| AP@0.7, all objects | **-0.10** (-0.28, +0.07) | -0.68 (-0.80, -0.29) | -0.50 |
| IDC recall IoU 0.7 | -0.76 (-0.80, -0.40) | -0.64 (-0.71, -0.22) | -0.65 |
| IDC recall IoU 0.5 | **-0.85** (-0.89, -0.49) | -0.67 (-0.77, -0.21) | -0.62 |
| IDC recall 2 m | -0.75 (-0.82, -0.32) | **-0.30** (-0.50, +0.17) | -0.15 |
| IDC recall 2 m + heading | **-0.85** (-0.89, -0.53) | -0.61 (-0.76, -0.17) | -0.49 |

- **AP misses the failure that matters most.** Over all 30 systems AP is unrelated to the crash rate. Every IDC metric
  beats it (CI of the difference excludes 0). This comes from the dropped-peer conditions.
- **Without dropped peers, AP does as well as the IDC metrics.** No IDC metric beats it there.
- **The plain 2 m metric is the weakest IDC metric.** Adding heading improves it by 0.30, CI (-0.66, +0.01): not
  quite conclusive.
- **Correction to the gate GB report:** "IoU 0.7 ranks the models best" (-0.97, 5 models) does not hold up with more
  systems.

## 3. Do wrong headings cause crashes (H2)?

Increase in at-fault event frames (secondary outcome, §7) when the planner predicts along the box heading instead of
the tracked velocity. Clean condition:

| Right heading | | Wrong heading | |
|---|---|---|---|
| CoAlign | +0.036 | F-Cooper | +0.109 |
| CoBEVT | +0.019 | AttFuse | +0.095 |
| | | DiscoNet | +0.074 |

- **Group difference +0.065 (0.036, 0.096)**, paired scene bootstrap. It repeats under latency 1, latency 2 and pose
  noise (+0.046 to +0.057, all CIs above 0).
- **The primary outcome (unsafe scenes) does not show it:** -0.043 (-0.106, +0.025). One bad frame already makes a
  scene unsafe, so this outcome saturates.
- **Reading:** support on the secondary outcome only, and only for a planner that trusts box headings. The comparison was
  chosen after seeing the table, so the full split has to confirm it. The gate GB report's "not shown" was based on the
  primary outcome.
- **Follow-up:** section 6 isolates the heading error and finds a clear effect for the same kind of planner.

## 4. Unnecessary braking (H3)

2-8 % of C4/C5 frames. F-Cooper with latency 2 is the highest (7.7 %, clean 4.1 %).
CoAlign stays at about 3 % in every condition.

## 5. For the full split

- Report correlations with and without dropped peers; the pooled number alone overstates the IDC metrics.
- Pre-register the H2 group comparison on at-fault frames.
- Report both planner variants. The tracked-velocity case of section 6 is undecided at 47 scenes.

## 6. Turned-heading test: does a wrong heading alone cause crashes?

Rules fixed before the run: `DECISIONS.md` §12. True boxes and tracked speeds for every car; only the headings of cars
hidden from the ego and seen by one peer are turned. 47 C1 scenes, 834 event frames, PDM planner, run on the laptop. The
unturned rows equal the earlier run in all 4,277 frames. Table: `research/results/idc_v4/turned/summary.txt`.

Share of unsafe C1 scenes, and the difference from unturned (95 % CI, paired scene bootstrap):

| Headings of those cars | Planner predicts along the box heading | Planner uses tracked velocity |
|---|---|---|
| Correct | 0.00 | 0.11 |
| Turned by the witness's angle (**primary**) | **0.45**, +0.45 (+0.30, +0.60) | 0.17, +0.06 (0.00, +0.15) |
| Same, conflict car only | 0.40, +0.40 (+0.28, +0.55) | 0.17, +0.06 (0.00, +0.15) |
| F-Cooper's own error per frame | 0.45, +0.45 (+0.30, +0.60) | 0.26, +0.15 (+0.06, +0.26) |

- **A wrong heading alone causes crashes when the planner trusts it.** 14 of the 21 unsafe scenes have the witness at
  70-110 deg. The same-direction templates L1, L2 and R1 do not change.
- **With tracked velocity the effect is not shown.** The primary CI touches 0. The version with F-Cooper's own errors is
  above 0, so a smaller effect is possible.
- **Limits:** the heading planner takes its direction only from the box, so 0.45 is near a worst case. The real models
  show a smaller difference (section 3). Open loop, pilot scenes.
