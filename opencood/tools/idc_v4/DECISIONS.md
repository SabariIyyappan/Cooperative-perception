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

## 5. RQ1 metric definitions (written 2026-12-14, before any metrics_ext result)

All in `idc_v4/metrics_ext.py`, on top of `idc_v3/metrics_v3.py`. Score threshold 0.2, centre radius 2 m.

- **Heading-aware matching.** Greedy by descending score. A prediction matches the nearest unmatched ground-truth
  box whose BEV centre is within 2 m **and** whose heading error is ≤ 30°.
  - `cdh2.0` (primary, as pre-registered in §1): folded error, 0–90°.
  - `cdhs2.0` (secondary): signed error, 0–180°, so a box pointing backwards also fails.
  - Each criterion gives the full v3 family: AP, IDC-AP, IDC recall, per-condition recall.
- **IDC heading error.** Over IDC object-frames detected under `cd2.0` (score ≥ 0.2), the heading error of the
  matched box: median, 90th percentile, and share > 30°, folded and signed.
- **Lead time.** As v3 (3 consecutive frames, early = lead ≥ 2 s), computed under `cd2.0`, `cdh2.0` and `cdhs2.0`.
- **False positives near the ego path.**
  - The corridor is every point within 2.0 m of the ego's logged path over the next 4 s, plus the segment from the
    ego origin to 5 m ahead. It is built in the current ego frame from the dump's ego poses.
  - Metric: predictions with score ≥ 0.2, unmatched under `cd2.0`, whose centre is inside the corridor, per frame.
- **Competing metrics** (Risk-AP, EC-IoU AP, RTL-weighted recall) come later, after the literature check fixes their
  definitions.

## 6. Tracker (written 2026-12-14, before any open-loop result)

- **Module:** `idc_v4/tracker.py`.
- **Filter:** constant-velocity Kalman in world BEV, (x, y, vx, vy). Acceleration noise 3 m/s², measurement noise
  0.3 m.
- **Association:** Hungarian on centre distance, with a 2.5 m gate for tracks with ≥ 2 hits and 4.5 m for new ones.
  A track is dropped after 3 missed frames.
- **Planner velocity, two variants:**
  - `track`: the filter's velocity;
  - `heading`: the filter's speed along the detected box heading. This is how a wrong heading reaches the planner
    (H2).

  A one-hit track is static in both variants. No ground-truth velocity is used anywhere.
- **Test** (v4 §12 test 4): on a v3 scene, with ground-truth boxes plus 0.2 m noise as detections, there are no ID
  switches. The velocity error has a median < 0.5 m/s and a 90th percentile < 1.5 m/s. It passes.

## 7. Open-loop outcome definition (written 2026-12-14, after a 3-scene plumbing trial, before any full run)

The trial (X1_m001_C1) showed late frames where every system, the full oracle included, is at fault. The logged ego
has already driven too far for any plan to avoid the conflict car. So outcomes count only **avoidable** frames.

- **Avoidable frame:** `oracle_full` is not at fault with the conflict car in that frame.
- **Event window:** frames where the conflict car is IDC (`conflict_idc = 1`).
- **Primary open-loop outcome, per C1 scene:** the scene is *unsafe* if any avoidable event-window frame has
  `af_conflict = 1`. The system's rate is the share of C1 scenes that are unsafe.
- **Secondary outcomes:**
  - the share of avoidable event-window frames with `af_conflict = 1`;
  - the same with TTC < 1.5 s (`ttc_conflict_lt`);
  - the hard-brake rate (unnecessary hard braking) over all frames of C4 and C5 scenes (H3).
- **Runs:**
  - planner PDM (primary) and IDM;
  - variant `track` (primary) and `heading`;
  - systems: `oracle_full`, `oracle_ego`, and the 8 v3 model dumps.

## 8. Open-loop deviations (2026-12-14, after the first full pilot run; recorded before interpreting model rankings)

- **Hard-brake bug.** The runner's `hard_brake` used mean acceleration < -4 m/s² over 1 s. The PDM planner's normal
  braking is capped at 3 m/s² (emergency 4.05 m/s² only below 5 m/s), so the threshold could never fire: 0 events
  in every system. **Fix:** "unnecessary hard brake" = the system's planner decision is `brake` (mean accel
  < -2 m/s² over 1 s, the planner's own class) while `oracle_full`'s decision is not `brake`. It is computed from the
  logged `decision` / `oracle_decision` columns; no rerun needed.
- **Tracker-lag reference added.** The oracles use true velocities, while the models use tracker velocities. So a
  model-vs-oracle gap mixes perception and tracker lag. **Added** `oracle_full_trk`: all true boxes, velocities from
  the same tracker and variant. Model-vs-`oracle_full_trk` is the perception-only gap. This is a diagnostic
  reference; the primary outcome and the systems compared are unchanged.

## 9. Full split: held-out town (decided 2026-12-18)

- Town10HD is held out: no scene tuning or threshold choice may use it. It is used only for the final test results.
- The rest of the full-split rules are written below before any full-split scene is generated.

## 10. Varied C3/C4 retries (written 2026-12-18, before any full-split scene)

- **Problem (pilot):** C3 and C4 retries rebuilt the identical scene (the retry index only changed C2's second peer),
  so a rejected C3/C4 was rejected again for the same reason. Thin cells: M1 C3 0, T1 C4 0, T2 C4 1, X3 C3/C4 1,
  L2 C3 1.
- **Rule (v4 generation only, `IDC_VARY_RETRIES=1`; off by default so the v3 pilot still rebuilds exactly):**
  try 0 is unchanged. Retries change only the conflict car V's motion; layout, occluders, peers and background seed
  stay as in the matched set.
  - C3, try k ≥ 1: V's whole motion shifted by dt = +0.6, −0.6, +1.2, −1.2 s (cycling).
  - C4, time-shift templates (junctions, T2, P1): try 1, 3, … V arrives earlier by the layout's C4 shift d4;
    try 2, 4, … later by d4 × (1 + 0.6 k/2).
  - C4, lane-change templates (L1, L2): the cut-in gap ahead of the ego is the layout's shift × (1 + 0.5 k).
  - The shift used is stored in `scenario_meta.yaml` (`params.retry_shift`). Acceptance checks are unchanged, so a
    shifted C3 must still have V visible and interacting (C3 run ≥ 10 frames, C1 run < 5).
- **Retries for the full split:** `--variant_tries 5`.
- **Accepted-with-shift scenes** are kept and analysed with the rest. Their share per cell is reported. A sensitivity
  check repeats the main RQ1 tables without them.

### 10b. Revision of the retry shifts (2026-12-19, before any full-split scene)

- **First test** (pilot sets X1, M1, T1, X3 set 1; HPC job 194580): C3 rescued in 2 of 3 cells, both with dt = -1.2 s.
  C4 rescued in 0 of 2. Its shifts (about 4 s and more) moved V out of the approach window.
- **Revised shifts, replacing the list above:**
  - C3: dt = -1.2, -1.6, -0.6, +1.2 s.
  - C4, junction templates: V reaches the conflict point +2.4, -2.4, +2.8, -2.8 s relative to the ego (just beyond
    the 2 s PET bound).
  - C4, P1: try 0's delay x 1.3, 1.6, 1.9, 2.2.
  - C4, L1/L2: the cut-in gap is 2.4, 2.8, 3.2, 4.8 s of ego travel.
- Acceptance checks are unchanged. The shifts are chosen on pilot sets in Town03/04/05 only; the retest leaves out
  Town10HD sets. (The pilot suite itself contains Town10HD scenes; the held-out claim covers full-split scenes.)

## 12. Turned-heading oracle (written 2026-12-19, before its first result)

- **Question:** does a wrong heading alone cause crashes? This is the "oracle-full with rotated headings" reference of
  the brief (section 3).
- **Systems,** all built from `oracle_full_trk` (true boxes, tracker velocity):
  - `oracle_full_trk_rot` (**primary**): every car hidden from the ego and seen by exactly one peer is turned by
    -(peer yaw - ego yaw). Sign checked on the pilot dumps: F-Cooper and AttFuse boxes follow it.
  - `oracle_full_trk_rotv`: the same, but only the conflict car is turned. Other turned cars could make the ego brake and
    hide the effect.
  - `oracle_full_trk_rotfc`: those cars get F-Cooper's own heading error in that frame; where F-Cooper missed the car,
    the rule above.
- **Runs:** the 47 pilot C1 scenes, PDM planner, variants `track` and `heading`. Positions, sizes and speeds stay true.
- **Outcomes** (section 7): share of unsafe C1 scenes (primary) and share of avoidable event-window frames at fault.
- **Test:** turned minus unturned, per variant, paired scene bootstrap (5,000 resamples, seed 303). An effect is claimed
  if the 95 % CI excludes 0.
- **Reading:** effect in `track`: heading errors are a safety problem for any planner of this kind. Effect in `heading`
  only: a risk for systems that predict along the box heading. Neither: heading becomes a diagnostic note.
- Exploratory split: scenes by the witness's angle (0-20, 20-70, 70-110, 110-180 deg). No heading is turned near 0, so
  no effect is expected there.

### Result (2026-12-19; `results/idc_v4/turned/summary.txt`, 47 scenes, 834 event frames)

Share of unsafe C1 scenes; difference from unturned with 95 % CI. The unturned rows equal the earlier run in all frames.

| System | `track` | `heading` |
|---|---|---|
| unturned | 0.106 | 0.000 |
| `_rot` (primary) | 0.170, +0.064 (0.000, +0.149) | 0.447, +0.447 (+0.298, +0.596) |
| `_rotv` | 0.170, +0.064 (0.000, +0.149) | 0.404, +0.404 (+0.277, +0.553) |
| `_rotfc` | 0.255, +0.149 (+0.063, +0.255) | 0.447, +0.447 (+0.298, +0.596) |

- `heading`: clear effect. `track`: not claimed on the primary system (CI touches 0); the `_rotfc` version is above 0.
- Limit: in `heading` the planner takes its predicted direction straight from the turned box, so this is an upper bound for
  stacks that fully trust box headings. Pilot scenes, open loop.
