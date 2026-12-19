# Gate GB report (pilot): do detection metrics disagree about driving safety?

Date: 2026-12-14. Data: v3 pilot suite (176 scenes, 47 C1 scenes with an avoidable event window). PDM planner.
Definitions: `DECISIONS.md` §5 (metrics), §6 (tracker), §7 (outcome), §8 (deviations recorded before interpreting
model rankings).

> **Superseded in part (2026-12-19):** with 30 systems, "IoU 0.7 tracks the outcome best" does not hold, and H2 has some
> support on a secondary outcome. See `REPORT_V4_CRASH.md`.

## 1. Detection metrics (scene bootstrap, 2,000 resamples)

| Model | IDC recall IoU 0.7 | IDC recall 2 m | IDC recall 2 m + heading | IDC boxes > 30° off | FP in path / frame |
|---|---|---|---|---|---|
| CoAlign | 0.68 (0.59–0.76) | 0.81 (0.73–0.88) | 0.81 (0.73–0.88) | 0 % | 0.02 |
| CoBEVT | 0.23 (0.16–0.31) | 0.83 (0.75–0.89) | 0.78 (0.70–0.86) | 5 % | 0.01 |
| F-Cooper | 0.31 (0.19–0.44) | 0.97 (0.94–1.00) | 0.48 (0.35–0.60) | 51 % | 0.08 |
| DiscoNet | 0.21 (0.12–0.30) | 0.81 (0.72–0.89) | 0.37 (0.24–0.50) | 55 % | 0.13 |
| AttFuse | 0.25 (0.15–0.37) | 0.73 (0.62–0.83) | 0.36 (0.24–0.49) | 50 % | 0.17 |

The three recall metrics give three different "best" models.

## 2. Open-loop outcome: share of C1 scenes with an avoidable at-fault collision (n = 47)

| System | Track velocity (primary) | Heading × speed |
|---|---|---|
| oracle_full (true boxes, true velocity) | 0.00 | – |
| oracle_full_trk (true boxes, tracker velocity) | 0.11 (0.02–0.19) | 0.00 |
| oracle_ego | 0.53 (0.40–0.68) | – |
| ego-only models (3) | 0.53–0.55 | 0.55–0.60 |
| CoAlign | **0.32** (0.19–0.45) | 0.45 |
| F-Cooper | 0.38 (0.26–0.51) | 0.49 |
| AttFuse | 0.38 (0.26–0.53) | 0.51 |
| CoBEVT | 0.43 (0.28–0.57) | 0.51 |
| DiscoNet | 0.47 (0.32–0.60) | 0.45 |

- The measurement works: 0 for the full oracle, 0.53 once the hidden car is unseen; all fusion models in between.
- Tracker lag explains about 0.11 of the gap. The models sit 0.21–0.36 above the tracked oracle, so most of their
  risk is perception.
- Unnecessary hard braking in C4/C5 (fixed rule, §8): 2–4 % of frames for all models, 1.5 % for oracle_full_trk.
  Differences are small; H3 is not supported on the pilot.

## 3. Which metric ranks models like the outcome? (Spearman ρ with C1 unsafe rate; negative = good)

| Metric | 8 systems, track | 5 fusion models, track | 5 fusion models, heading |
|---|---|---|---|
| IDC recall IoU 0.7 | **−0.98** | **−0.97** | −0.16 |
| IDC recall IoU 0.5 | −0.83 | −0.41 | −0.32 |
| IDC recall 2 m | −0.62 | **+0.31** | 0.00 |
| IDC recall 2 m + heading | −0.81 | −0.41 | −0.32 |
| IDC recall 2 m + signed heading | −0.88 | −0.67 | 0.00 |

## 4. Verdict

- **Direction: pass.** Metrics disagree in outcome terms. The 2 m metric ranks F-Cooper first, but F-Cooper is not
  safer than CoAlign; among fusion models the 2 m metric's ranking is unrelated (or opposite) to the outcome.
  The strict box metric (IoU 0.7) tracks the outcome best. The heading-aware metric is better than 2 m but not as
  good as IoU 0.7.
- **Power: not enough.** The outcome CIs of the five fusion models overlap (0.32 vs 0.47, n = 47 scenes). Five
  models cannot separate correlations of −0.97 and −0.41 with confidence. The full split (about 400 C1) and the
  impairment variants (about 56 systems) are needed for the RQ1 claim.
- **H2 (wrong headings cause crashes): not shown.** Switching prediction to heading × speed makes every model worse,
  CoAlign included, so it does not single out the wrong-heading models. The heading variant is noisy with five
  systems.

## 5. Decision needed

1. **Proceed (recommended):** generate the full split on HPC, wire impairments into the HEAL runner, and rerun.
2. Narrow the paper to benchmark + RQ2 now.

## 6. Decision (2026-12-14)

The user chose option 1: proceed with full-split generation, impairments, and rerun.
