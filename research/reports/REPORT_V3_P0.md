# V3 Phase 0 report: tools, tests, census and label agreement (2026-11-10)

Brief: `research/briefs/implementation_v3.md` §8, Phase 0. Phase 0 does not gate anything.
Code: `CoAlign/opencood/tools/idc_v3/`, branch `idc-v3`. Outputs: `results/idc_v3/P0/`.

## Built
| Module | Role | Tests |
|---|---|---|
| `label_v3.py` | Planner-free IDC labeler: visibility, sole peer, path conflict plus footprint-approach/PET timing; conditions C0–C4; sources: generated scenes, OPV2V, DeepAccident | `tests/test_label_v3.py` (16) |
| `metrics_v3.py` | AP, IDC-AP (don't-care), criticality-weighted AP, IDC/peer-only/per-condition recall at IoU 0.5, IoU 0.7 and centre distance 2 m, earliness, scene bootstrap, Kendall τ | `tests/test_metrics_v3.py` (6) |
| `env_match.py` | §1.3 distributions against OPV2V test | smoke run below |
| `phase0_report.py` | Census and agreement tables | — |
| `v3_config.yaml`, `DECISIONS.md` | All thresholds; decisions §0–§3 | — |

Brief §12 tests 3, 4, 5, 6 and 9 pass. The 19 v1/v2 tests still pass. The standard AP from `metrics_v3` equals the
library AP to 1e-7 on the v2 `subset_s2` CoAlign dump.

## Census: natural prevalence of IDC (default τ=3, T=4 s, d=2 m, P=2 s)
| Dataset | Scenes | Object-frames | IDC object-frames | IDC share | IDC events | C3 (ego sees, interacts) | C4 (hidden, 1 peer, no interaction) |
|---|---|---|---|---|---|---|---|
| OPV2V test | 16 | 32,221 | **0** | 0 % | 0 | 315 | 2,577 |
| DeepAccident val (every vehicle as ego) | 416 | 878,704 | 22 | 0.0025 % [0.0003, 0.0059] | 6 | 1,300 | 104,510 |
| v2 S2 pooled (staged) | 205 | 278,824 | 560 | 0.20 % [0.15, 0.26] | 54 | 3,564 | 11,184 |
| v2 pilot_s (staged) | 116 | 147,420 | 30 | 0.020 % | 9 | 2,693 | 4,511 |

In natural data almost every vehicle that interacts with the ego is visible to the ego. Hidden vehicles seen by
one peer are common (C4), but they almost never interact. This agrees with v1 (OPV2V test had 2 PDM-IDC
instances) and supports the brief's framing: IDC is rare in existing datasets, so a targeted suite is needed.
98.6 % of S2 IDC object-frames are the staged conflict vehicle.

## Agreement with the v2 PDM-Closed labels (S2 pooled, 217,544 shared object-frames)
| v2 label | v3 label | Recall of v2 | Precision | AUROC of timing score (−t_int) |
|---|---|---|---|---|
| IDC | IDC | **0.80** (131/163) | 0.23 | 0.87 (among v2 sole-source objects) |
| safety_critical | interacts | 0.86 | 0.09 | 0.92 |

- v3 marks more frames than v2. The extra v3-only IDC frames are the staged conflict vehicle 1.6–4.1 s before
  the conflict, where v2's 3 s planner horizon does not yet see a collision. The planner-free definition is
  broader in time by design (T = 4 s). This is reported, not tuned.
- One labeler bug was found and fixed with a regression test (DECISIONS §1): the follower rule caught a crossing
  vehicle beside an ego on a curve. Recall of v2 IDC rose from 0.58 to 0.80.

## Environment check on existing v2 scenes (preview of the G1 checks)
| Metric | OPV2V test median | v2 plain | v2 S2 pooled |
|---|---|---|---|
| LiDAR points per frame per agent | **57.9k** | 44.3k | 44.7k (KS 1.0) |
| Objects per frame (ego yaml) | 14 | 6 | **3** |
| Ego–object distance (m) | — | 55.7 | 45.7 (in range) |
| Peer–ego distance (m) | — | 20.9 | 36.4 (in range) |

Two mismatches must be fixed in the Phase 1 generator before G1:
1. v2 scenes have about 23 % fewer LiDAR points than OPV2V (the known v2 gap: 64 channels / 1.3M points/s gives
   about 45k, not 57k).
2. S2 scenes have too little background traffic.
Histograms: `P0/env_v2/env_hist.png`.

## Not yet done in Phase 0
Sensitivity sweeps (τ ∈ {1, 10}, T ∈ {2, 3, 5}, d ∈ {1, 3}, P ∈ {1, 3}) on the census. These are cheap (minutes) and
can run any time with `label_v3.py --override`.
