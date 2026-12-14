# idc_v4: decisions and pre-registration

- **Brief:** `implementation_v4.md` (repo root of `cav_research`).
- **Plan:** `~/.claude/plans/i-have-added-a-sorted-petal.md`.
- **Branch:** `idc-v4`, from `idc-v3` at `53db3e4`.

## 1. Pre-registration (written 2026-12-14, before any Phase B–E result)

### Hypotheses

| ID | Hypothesis | Supported if |
|---|---|---|
| H1 | Across systems, IDC-focused metrics predict IDC-scene safety better than AP | Spearman ρ between the metric and the C1 at-fault collision rate is higher for IDC recall @ IoU 0.5 and for heading-aware IDC recall than for AP@0.7, and the 95 % bootstrap CI of the difference excludes 0 |
| H2 | Centre-only IDC recall overrates models with heading errors | In a fit of outcome on IDC recall @ 2 m, F-Cooper, AttFuse and DiscoNet have positive mean residuals (more collisions than predicted), and CoAlign and CoBEVT do not |
| H3 | False positives cost efficiency, not safety | Spearman ρ between false positives per frame and the unnecessary-hard-brake rate in C4/C5 is > 0, with a CI excluding 0. The correlation of false positives per frame with the C1 collision rate is not significant |
| H4 | The heading error of a single-peer car follows the witness peer's yaw relative to the ego, for F-Cooper, AttFuse and DiscoNet only | In the controlled sweep, with φ = the witness's yaw relative to the ego after the turn (original relative yaw + θ, folded to 0–90°): for those three models the median folded heading error is > 60° when φ ≥ 75° and < 10° when φ ≤ 15°. For CoBEVT (and CoAlign, if run) it is < 10° in every φ bin. *Amended 2026-12-14, before any sweep result: the first draft used θ instead of φ, which ignores the witness's original angle (often about 90° in v3).* |
| H5 | The failure also occurs on real data | Same pattern (turned-witness error > 45° median for at least one of the three models, < 10° for at least one immune model) on V2V4Real and/or DAIR-V2X, with checkpoints trained on that dataset |
| H6 | Per-agent yaw augmentation removes it | Fine-tuning with per-agent yaw augmentation brings the median turned-peer (≥ 70°) heading error under 10°, with OPV2V test AP@0.7 within ±1 point of the same fine-tuning schedule without augmentation |

### Primary choices

| Item | Choice |
|---|---|
| Primary outcome | C1 at-fault collision rate with the conflict car, closed loop if gate GC passes, otherwise open loop |
| Primary metric comparison | AP@0.7 vs IDC recall @ IoU 0.5 vs heading-aware IDC recall |
| Heading-aware hit | Centre within 2 m **and** folded heading error ≤ 30° |
| Heading error | Reported two ways: folded to 0–90° (long axis), and signed to 0–180° (from the box corner order, to catch 180° flips) |
| Score threshold | 0.2 (as in v3) |
| Hard brake | Deceleration < −4 m/s² when the oracle-full plan does not brake |
| Statistics | Scene bootstrap with 2,000 resamples, seed 303. Spearman and Kendall correlations at system level. Event-level logistic regression with system as a random effect |
| Gates | GA (heading: model vs runner), GB (open-loop metric disagreement), GC (closed-loop sanity), GD (real data). Each is a STOP for the user |

## 2. Known before starting (from code reading, 2026-12-13)

- **Runner path.**
  - `idc_bench/run_bench_heal.py detect_native` uses HEAL's own dataset, model and `inference_intermediate_fusion`
    unchanged.
  - It overrides only the modality (`m1`), `test_dir` and `comm_range` (ego-only), and it never changes yaw.
- **HEAL checkout:** `tools/HEAL` at commit `96812ed`. Checkpoints are in `tools/heal_ckpt/HeterBaseline_opv2v_lidar_*`.
- **Shared settings of all four HEAL checkpoints.**
  - Model: `heter_model_baseline`, PointPillar.
  - `proj_first: false`: each agent encodes in its own frame, and features are then warped spatially with
    `warp_affine_simple`.
  - Anchors: `anchor_yaw [0, 90]`, direction classifier with 2 bins.
  - Rotation augmentation: `random_world_rotation` is listed, but HEAL's intermediate dataset never calls the
    augmentor, so training saw **no rotation augmentation**.
- **Fusion operator per model:**

  | Model | Fusion | Feature stride |
  |---|---|---|
  | F-Cooper | max | 2 |
  | AttFuse | per-pixel attention | 2 |
  | DiscoNet | per-pixel weights | 2 |
  | CoBEVT | windowed attention across agents and space | 4 |

- **Fidelity checks to run.**
  - DiscoNet loads `net_epoch_bestval_at23.pth`; the `at21` file has a trailing `_`.
  - CoBEVT loads `at39`.
  - Confirm both against published AP.

## 3. GA implementation notes

- **Sweep** (`heading/sweep.py`): the witness's yaw becomes yaw + θ, and its points are re-expressed so the world
  points are identical (tests in `tests/test_heading.py`).
- **Same treatment at every θ:**
  - all agents get a circular crop (R = 102.4 m) and the ego self-hit mask, applied in the original frame;
  - HEAL's point shuffle is seeded per frame.
- **Smoke test:** on 3 frames, θ = 0 and θ = 360 give identical boxes (max difference 0.0).
- **Frames** (`heading/pick_frames.py`, seed 303):
  - OPV2V test: 200 frames, 364 single-peer cars;
  - v3: 250 frames, 250 C1 cars.
- **Unmodified HEAL script:** `tools/HEAL/opencood/tools/inference.py --save_npy` on OPV2V test, in
  `results/idc_v4/GA/heal_orig/`. The only change is the modality-assignment path in a copied `config.yaml`: the file
  `opv2v_4modality.json` is missing from the checkout, and all modalities map to `m1` anyway.

## 4. Gate GA result and decision (2026-12-13)

- **Result** (`research/reports/REPORT_V4_GA.md`):
  - It's a model property: HEAL's unmodified `inference.py` reproduces it.
  - H4 is met in full for F-Cooper and AttFuse.
  - DiscoNet meets it on v3 only (45.7° on OPV2V at φ ≥ 75°).
  - CoBEVT misses "< 10° everywhere" in one v3 bin (12.5°).
  - The thresholds stay as pre-registered.
- **New finding:** 180° flips when the witness faces the opposite way (v3: 55–82 % for the three models, 15 % for
  CoBEVT).
- **User decision:** keep RQ2 as planned (cause → yaw-augmentation fix → real data). RQ1 adds an oracle-full system
  with rotated headings.
