# Implementation Plan v4: Which Metric Predicts Safe Cooperative Driving, and Why Some Models Get the Heading Wrong

Status: next step after v3 (gates P0, G1, G2 passed; see `research/reports/REPORT_V3_*.md`).
Branch: create `idc-v4` from `idc-v3` (commit `53db3e4`).
Target paper: ICCV 2027 (deadline projected March 8, 2027 AoE, abstract around March 1; verify when the call is out).
Backup: IROS 2027 (March 2, 2027).

This file is the brief for Claude Code. It contains **no code**. It says what to build, where it goes, what to reuse,
the order of work, the decision gates, and the resources. When the code or data shows something different from what
is written here, follow the evidence, record it in `DECISIONS.md`, and continue. Stop and ask the user only at gates
marked **STOP**.

---

## 0. The paper in one paragraph

Cooperative perception (CP) models are ranked by AP. On purpose-built scenes where a car is hidden from the ego, seen
by exactly one connected peer, and about to interact with the ego (an **IDC car**), v3 showed that AP barely moves
while detection of that car collapses, and that IDC metrics rank models differently from AP. But v3 also showed that
the choice of IDC metric matters: F-Cooper is first by "centre within 2 m" and third by IoU 0.5, because three
published models (F-Cooper, AttFuse, DiscoNet) **rotate the box of a single-peer car by the angle between that peer and
the ego**. This paper answers two questions:

- **RQ1: Which perception metric predicts whether the car actually drives safely?** Measure real driving outcomes
  (collisions, near misses, unnecessary hard braking) for many systems, open-loop and closed-loop, and test which
  metric predicts them.
- **RQ2: Why do some intermediate-fusion models decode the heading of single-peer objects in the peer's frame, and how
  is it fixed?** Isolate the cause with a controlled experiment, confirm it on real-world data, and propose a
  model-agnostic fix.

**RQ4 (IDC-aware training) is deferred** to a later paper. Section 11 records what it needs, so nothing built here
blocks it.

---

## 1. What already exists (reuse, do not rewrite)

| Asset | Location | Notes |
|---|---|---|
| v3 pilot suite | 176 scenes, 43 GB, 10 templates, conditions C1–C5, 52 IDC events | `REPORT_V3_G1.md` |
| Constructive generator | `opencood/tools/idc_v3/construct/` (`build.py`, `plan.py`, `accept.py`, `env.py`), templates in `idc_v3/templates/` | Builds scenes backwards from a conflict, accept/reject loop |
| Planner-free IDC labeler | `idc_v3/label_v3.py` | Hidden (< 3 ego LiDAR points), exactly one peer sees it, interacts within 4 s |
| Metrics | `idc_v3/metrics_v3.py` | AP, IDC-AP, criticality-weighted AP, IDC / peer-only / per-condition recall at IoU 0.5, 0.7 and centre 2 m, earliness, bootstrap, Kendall τ |
| Heading check | `research/results/idc_v3/P3/boxcheck/{boxcheck,peeryaw,opv2v_yaw}.py` | Found the heading failure on v3 and OPV2V test |
| Model runners | CoAlign via `idc_bench/run_bench.py`; HEAL models via **HEAL's own pipeline** `idc_bench/run_bench_heal.py` | Never use MDrive's runner (transposed pairwise transform) |
| Impairments | `idc_bench/impairments.py` | Pose noise, latency, packet loss, dropout; wired into `run_bench.py` only |
| PDM-Closed re-implementation | `opencood/tools/idc/planner_pdm.py` | Rule-based planner; IDM-only mode as a second planner |
| Detection-driven planning (open-loop) | v2 "E7" procedure in `idc_bench` | Plans from detections, scored against logged futures |
| Log-replay closed loop | `idc_bench/closed_loop.py` | Ego replans; other actors replay their logs |
| MDrive / CoDriving bridge | `idc_bench/to_mdrive.py` | Feasibility shown in v2 M1 |

Known caveats to carry forward:
- CoAlign AP@0.7 is 0.786 on plain v3 scenes vs 0.915 on OPV2V test (G1). Objects per frame are lower (median 9 vs 14)
  and objects are farther (median 54 m vs 37 m). Comparisons inside the suite are valid; absolute AP is not
  comparable to OPV2V.
- Pilot cells are small (3–9 C1 scenes per template).

---

## 2. Hypotheses (pre-register in `DECISIONS.md` before any result in Phases B–E)

| ID | Hypothesis | Supported if |
|---|---|---|
| H1 | Across systems, IDC-focused metrics predict IDC-scene safety better than AP | Rank correlation between the metric and the C1 collision rate is higher for IDC recall @ IoU 0.5 (and heading-aware IDC recall) than for AP@0.7, with the bootstrap CI of the difference excluding 0 |
| H2 | Centre-distance-only IDC recall overrates models with heading errors | Frame-dependent models (F-Cooper, AttFuse, DiscoNet) have worse driving outcomes than their 2 m recall predicts (positive residual in a metric → outcome fit) |
| H3 | False positives cost driving efficiency, not safety | Systems with lower IDC-AP / precision produce more unnecessary hard braking in C4/C5 scenes |
| H4 | The heading error of a single-peer car is a function of the witness peer's yaw relative to the ego, for F-Cooper, AttFuse and DiscoNet only | In the controlled peer-yaw sweep (Section 6.2), the median heading error tracks the injected yaw for those three models and stays under 5° for CoAlign and CoBEVT |
| H5 | The failure also occurs on real-world data | Same pattern on V2V4Real and/or DAIR-V2X with checkpoints trained on those datasets |
| H6 | A model-agnostic fix removes it | Per-agent yaw augmentation during training (Section 6.4) brings the turned-peer heading error under 10° with an AP@0.7 change within ±1 point on OPV2V test |

Pre-register also the primary outcome (C1 at-fault collision rate in closed loop), the primary metric comparison
(AP@0.7 vs IDC recall @ IoU 0.5 vs heading-aware IDC recall), all thresholds, and the statistical tests.

---

## 3. Systems to evaluate

A "system" is one perception model under one communication condition. RQ1's correlation analysis needs many systems,
so vary both.

**Models (OPV2V-trained, as in v3):**
CoAlign w/o box alignment; HEAL AttFuse, F-Cooper, DiscoNet, CoBEVT; their ego-only versions. Add V2X-ViT and V2VNet
if OPV2V checkpoints load and reproduce their published OPV2V AP (within about 1 point). Add CoAlign with box
alignment only if the stage-1 model is found.

**Conditions:** clean; pose noise σ 0.2 and 0.4 m; latency 1 and 2 frames; drop the witness peer; drop one random
peer. First wire the impairments into HEAL's pipeline (v3 ran them on CoAlign only); validate that clean HEAL results
are unchanged after wiring.

**Reference systems (no model):**
- **Oracle-full:** ground-truth boxes of everything any connected car sees.
- **Oracle-ego:** ground-truth boxes of what the ego alone sees.
- **Oracle-full with rotated headings:** oracle-full, but single-peer cars get the heading error pattern measured for
  F-Cooper (rotate by the witness's relative yaw). This isolates the driving cost of the heading failure itself.

Open-loop target: about 8 models × 7 conditions ≈ 56 systems plus references. Closed-loop: a subset (Section 5.3).

---

## 4. Phase A: setup, scale and housekeeping (weeks 1–3)

**A1. HPC environment.**
- Build an Apptainer image with CARLA 0.9.12 (from the `carlasim/carla:0.9.12` Docker image) and confirm headless
  rendering (`-RenderOffScreen`) on the GPU nodes. Ask SJSU HPC admins if Vulkan off-screen rendering fails.
- Build the `coalign` and HEAL Python environments (`research/briefs/SETUP_NOTES.md` lists exact versions).
- Write restartable job scripts: every generation or evaluation job processes a list of scenes and resumes from the
  last finished one. Check the time limit with `sinfo`.
- Smoke test: regenerate 3 existing v3 scenes from their seeds on HPC and check they are identical to the laptop
  versions (same actor trajectories; point counts within noise).

**A2. Scale the test suite.**
- Generate the v3 **test split** at full size from brief v3 §5: about 800 scenes, about 400 C1 (about 40 per
  template), with the C2–C5 shares from v3.
- Fill the thin cells found in G1 (M1 C3, T1 C2 and C4, X3, L2) by raising retry limits and widening parameter
  ranges; record changes.
- Hold out at least one town for test-only use (record which), so a later training paper (RQ4) has a clean split.
- Storage: about 270 MB per scene → about 215 GB for the test split. Keep it on HPC storage.

**A3. Diagnose the G1 AP gap (0.786 vs 0.915).**
- Test the two leading causes one at a time on 20 plain scenes: background traffic density (raise to OPV2V's 14
  objects per frame), and object distance distribution (more vehicles within 40 m).
- If the gap closes to about 5 points, regenerate with the fix before A2. If not, record it as a stated limitation.

**A4. Housekeeping.**
- Merge `idc-v3` reports into `research/`; start `opencood/tools/idc_v4/DECISIONS.md` with the pre-registration
  (Section 2).

---

## 5. RQ1: which metric predicts safe driving

### 5.1 Perception metrics to compute for every system

Reuse `metrics_v3.py` and add the following (each defined in `DECISIONS.md` before results):

| Metric | Definition |
|---|---|
| AP@0.5, AP@0.7 | Standard |
| Peer-only recall | Existing |
| IDC recall @ IoU 0.5, @ IoU 0.7, @ centre 2 m | Existing |
| **Heading-aware IDC recall** | Centre within 2 m **and** heading error ≤ 30° (heading as the long axis, error in 0–90°) |
| **IDC heading error** | Median and 90th percentile heading error of IDC hits |
| IDC-AP | Existing (don't-care protocol) |
| Criticality-weighted AP | Existing; weights pre-registered |
| Risk-AP (SRA-CP style) | AP on ground truth whose heuristic risk (distance, relative speed, intersection proximity) exceeds a threshold; reimplemented from the SRA-CP paper |
| Ego-centric IoU AP (EC-IoU style) | AP using EC-IoU, from the Safety-Aligned 3D detection paper |
| RTL-weighted recall | Recall weighted by the RTL kinematic risk, from the occlusion-risk paper |
| Earliness | Median lead time of the first stable IDC detection |
| False positives per frame | Unmatched detections at score ≥ 0.2 within 50 m of the ego path |

### 5.2 Outcome tier 1: open-loop detection-driven planning (all systems, all scenes)

For every frame: build the planner's scene from the system's detections, plan, and score the plan against the logged
futures of all actors (v2 E7 procedure, extended):
- **Tracking:** add a simple multi-object tracker over detections (constant-velocity Kalman filter, AB3DMOT-style) so
  velocities come from the track, not from ground truth. Previous E7 runs gave matched detections the true velocity;
  that is no longer allowed.
- **Prediction:** two variants, both reported:
  - velocity from the track;
  - velocity direction from the box heading × track speed (what many heading-based stacks do). This is where the
    heading failure should matter.
- **Planners:** PDM-Closed re-implementation (primary) and IDM-only (second), so outcomes are not tied to one planner.
- **Outcomes per scene:** at-fault collision with the conflict car; minimum TTC; first-brake time relative to the
  conflict; peak deceleration; unnecessary hard brake (deceleration < −4 m/s² when the oracle-full plan does not
  brake) in C4 and C5.

### 5.3 Outcome tier 2: closed-loop driving in CARLA (the decisive evidence)

The ego is driven live by a modular stack: **CP model on live LiDAR from the ego and its peers → tracker → planner →
controller**, at 10 Hz, in the same scenario as the recorded scene.

- **Scenario replay:** rebuild each scene from its template, seed and matched-set id with the constructive generator.
  The conflict car and peers follow their scripted routes and timing (non-reactive, so the hazard is the same for
  every system); background traffic runs the OPV2V traffic-manager settings. If the ego slows and the conflict
  disappears, that counts as safe.
- **Sensors:** identical to recording (64-channel LiDAR, 1.3M points/s, 120 m, OPV2V mounting) on the ego and every
  connected peer.
- **Controller:** a PID path-follower on the planned trajectory (lateral path fixed to the route; the planner chooses
  speed, as in the PDM re-implementation).
- **Systems in closed loop:** oracle-full, oracle-ego, oracle-full with rotated headings, and the 5 core models (CoAlign,
  CoBEVT, AttFuse, DiscoNet, F-Cooper) clean; plus CoAlign and F-Cooper with latency 2 frames and with the witness
  dropped. About 12 systems.
- **Scenes:** all C1 scenes of the test split, plus an equal number drawn from C4 and C5 for false-alarm and progress
  outcomes. Each run is repeated 3 times with different traffic-manager seeds.
- **Outcomes:** collision (at fault, with the conflict car or anything else), minimum TTC, route completion, time to
  pass the junction, number of hard brakes.
- **Validation of the loop:** oracle-full must have near-zero collisions on C1; oracle-ego must have clearly more. If
  not, fix the scenario timing or the stack before running any model.

### 5.4 Analysis

- **System level:** for each metric, Spearman and Kendall correlation with each outcome across systems (open-loop: about
  56 systems; closed-loop: about 12). Bootstrap the CI of the difference in correlation between each metric and AP@0.7.
- **Event level:** logistic regression of "collision in this C1 scene" on per-scene detection features (IDC hit at
  IoU 0.5, at 2 m, heading error, lead time, false positives), with system as a random effect. This shows which
  property of a detection prevents the crash.
- **Residual check for H2:** fit outcome vs 2 m recall; report residuals for frame-dependent vs other models.
- **Agreement between tiers:** do open-loop outcomes rank systems like closed-loop? If yes, the cheaper tier is a
  validated proxy, which is itself a useful result.
- **Answer to "which model is best":** report outcomes per model; let the outcome decide, not any single metric.

---

## 6. RQ2: the heading-frame failure

### 6.1 Rule out a pipeline bug first

- Read HEAL's post-processing and box decoding for AttFuse, F-Cooper, DiscoNet and CoBEVT: anchor yaw settings,
  direction classifier, any per-agent rotation applied to predictions. Diff their configs. CoBEVT runs through the same
  pipeline correctly, so look for config or architecture differences, not a shared post-processing step.
- Run the same checkpoints through HEAL's **original** inference script (unmodified) on OPV2V test and reproduce the
  turned-peer heading error there. If it disappears, the problem is in our runner; fix it and record the result.

### 6.2 Controlled peer-yaw sweep (the core RQ2 experiment)

Make the world identical and change only how the witness peer is turned:
- Take frames that contain a single-peer car (v3 C1 frames and OPV2V test frames with a single-peer car).
- For the witness peer, rotate its point cloud by −θ about its own vertical axis and add θ to its reported pose yaw.
  The world points are unchanged; only the peer's own coordinate frame turns.
- Sweep θ from 0° to 180° in 15° steps.
- Watch for a confound: each agent's point cloud is cropped to a rectangle in its own frame, so rotating changes what
  survives the crop. Use a circular crop (radius = the shorter side of the rectangle) for this experiment, or check
  that the single-peer car stays inside the crop at every θ.
- Measure the predicted heading error of the single-peer car, its centre error and its score vs θ, for every model.
- Expected under H4: error ≈ θ (folded to 0–90°) for F-Cooper, AttFuse, DiscoNet; near 0 for CoAlign and CoBEVT.

### 6.3 Why CoAlign and CoBEVT are immune

Test these candidate causes, one at a time:
- **Training augmentation:** read each model's training config. Is rotation augmentation applied to the whole scene
  (all agents together) or per agent? Per-agent rotation would teach frame-independent features.
- **Fusion operator:** max/average fusion (F-Cooper), attention (AttFuse), distillation (DiscoNet), vs CoBEVT's
  attention design and CoAlign's multi-scale fusion. Feature maps are warped spatially into the ego frame, but their
  channels may still encode direction relative to the peer's frame.
- **Training noise:** CoAlign is trained with pose noise, including rotation noise.
- **Data:** count how many single-peer cars in OPV2V train have a witness turned more than 45° (OPV2V test has only
  11–17 above 70°). Few examples would explain why training never fixed it.

### 6.4 The fix (model-agnostic)

- **Primary:** per-agent yaw augmentation during training (rotate each peer's frame by a random θ while keeping the world
  fixed, exactly as in the sweep). Retrain or fine-tune AttFuse, F-Cooper and DiscoNet on OPV2V train with it.
- **Control:** the same fine-tuning schedule without the augmentation (to separate the effect of extra training).
- **Optional:** a light orientation-alignment step that rotates peer feature channels' directional encoding, or a
  rotation-equivariant BEV encoder. Only if the primary fix fails.
- **Report:** turned-peer heading error (sweep, v3, OPV2V test, real data), AP on OPV2V test, IDC recall at IoU 0.5 on
  v3, and closed-loop outcomes of the fixed models (rerun the Section 5.3 subset).
- **Compute:** fine-tuning on HPC; OPV2V train and validate must be downloaded (Section 9).

### 6.5 Real-world confirmation (H5)

Our CARLA scenes and OPV2V are simulated. Reviewers will ask whether the failure appears on real data, recorded with
real cars. Two public real-world cooperative datasets fit:

| Dataset | What it is | Checkpoints | Why it helps |
|---|---|---|---|
| **V2V4Real** | Two real vehicles driving together; released in OPV2V format | Released for No/Late/Early fusion, F-Cooper, AttFuse, V2VNet, V2X-ViT, CoBEVT | Same format and same models; but the two cars often drive in the same direction, so turned-witness cases may be few; count them first |
| **DAIR-V2X-C** | A real vehicle plus a roadside LiDAR at intersections | CoAlign checkpoint; HEAL lists DAIR-V2X-C support (check which models are on its Hugging Face hub) | The roadside unit is fixed and usually turned relative to the vehicle, so turned-witness cases should be common |

Steps:
1. Download both (registration may be required, especially for DAIR-V2X; the user must request access).
2. Compute per-object visibility (points in box per agent, as in `compute_visibility.py`; the DeepAccident adapter in
   `idc_bench/adapters/` is the template for a new adapter).
3. Select objects seen by the other agent and not the ego; bin by relative yaw between the two agents.
4. Run each model's checkpoint **trained on that dataset**; measure heading error by bin.
5. Real data has no IDC interaction labels needed here: RQ2 only needs single-peer objects with a turned witness.

---

## 7. Phases, gates and timeline

Today: November 26, 2026. About 14 weeks to the ICCV deadline.

| Weeks | Work | Gate |
|---|---|---|
| 1 | A1 HPC setup and smoke test; A4 pre-registration; **6.1 pipeline-bug check**; **6.2 peer-yaw sweep on existing frames** | **GA STOP:** Is the heading failure a model property (sweep error tracks θ) and not our runner? If it is a runner bug, RQ2 is dropped and the paper becomes RQ1 only |
| 1–2 | 5.2 open-loop outcomes on the existing 176 scenes, all models, clean; add tracker and heading-based prediction; new metrics (5.1) | **GB STOP:** Do metrics disagree in outcome terms (e.g. does F-Cooper's 2 m lead turn into fewer collisions or not)? |
| 2–4 | A3 AP-gap diagnosis; A2 full test-split generation (unattended); wire impairments into HEAL's pipeline | |
| 3–6 | 5.3 closed-loop stack and validation on oracle systems; then pilot on 20 C1 scenes | **GC STOP:** oracle-full near-zero collisions, oracle-ego clearly more, runtime acceptable |
| 5–7 | 6.5 real-data download, adapters, heading test | **GD STOP:** failure confirmed or not on real data |
| 6–9 | 6.3 cause analysis; 6.4 fix and control fine-tuning | |
| 7–10 | Full open-loop (all systems, full test split); full closed-loop subset; rerun with fixed models | |
| 10–11 | 5.4 analysis, figures, tables | |
| 11–14 | Writing support: figures, supplementary, reproduction README, release preparation | |

If GB fails (all metrics predict outcomes equally), the paper narrows to RQ2 plus the audit. If GD fails (no failure on
real data), RQ2 is reported as a simulation finding and the real-data result as a limitation.

---

## 8. Pitfalls (keep from earlier studies)

| Pitfall | Rule |
|---|---|
| Ego and connected-car bodies in ground truth | Exclude them from labels, recall and planner obstacles where they are the ego itself |
| Ground-truth id misalignment in `generate_gt_bbx` | Use the id-carrying GT (`visrecall_utils.py`) |
| IoU 0.7 artifacts under latency | Always report IoU 0.5 and centre 2 m next to IoU 0.7 |
| MDrive runner's transposed transform | HEAL models only through HEAL's pipeline |
| Ground-truth velocities given to the planner | Not allowed in RQ1; velocities come from the tracker |
| Heading as long axis | Error folded to 0–90°; state this in every table |
| Too few independent events | Count and report scenes/events; bootstrap by scene |
| Thermal stalls | HPC only for generation and closed loop |
| Library edits | None; use wrappers and subclasses, as in all earlier studies |

---

## 9. Data and downloads

| Item | Needed for | Source |
|---|---|---|
| OPV2V test | Existing | Already on the laptop; copy to HPC |
| OPV2V train and validate | 6.4 fine-tuning; 6.3 counting turned witnesses | UCLA Box (browser) or Hugging Face mirror `gqk/opv2v` (v1 found the train split incomplete there; check) |
| HEAL checkpoints | All HEAL models | Hugging Face hub `yifanlu/HEAL` |
| CoAlign OPV2V and DAIR-V2X checkpoints | CoAlign; real-data test | CoAlign README links |
| V2V4Real data and checkpoints | 6.5 | V2V4Real website and GitHub |
| DAIR-V2X-C | 6.5 | DAIR-V2X GitHub (registration on the dataset site) |

---

## 10. Files to create (suggested; record final names in `DECISIONS.md`)

| Path | Role |
|---|---|
| `opencood/tools/idc_v4/README.md` | Reproduction commands, written last |
| `opencood/tools/idc_v4/DECISIONS.md` | Pre-registration and every judgement call |
| `opencood/tools/idc_v4/v4_config.yaml` | Thresholds, systems, conditions, seeds |
| `opencood/tools/idc_v4/metrics_ext` (module) | New metrics in 5.1, on top of `metrics_v3.py` |
| `opencood/tools/idc_v4/tracker` (module) | Constant-velocity tracker for detections |
| `opencood/tools/idc_v4/outcome_openloop` (module) | Tier 1 outcomes |
| `opencood/tools/idc_v4/closedloop` (module) | Tier 2 stack: live sensing, model, tracker, planner, controller, outcome logging |
| `opencood/tools/idc_v4/heading` (module) | 6.1 checks, 6.2 sweep, 6.3 config and data counts |
| `opencood/tools/idc_v4/finetune` (module) | 6.4 per-agent yaw augmentation as a dataset wrapper, and the control |
| `opencood/tools/idc_v4/adapters/` | V2V4Real and DAIR-V2X visibility adapters |
| `opencood/tools/idc_v4/analysis` (module) | 5.4 statistics and figures |
| `opencood/tools/idc_v4/tests/` | Section 12 tests |
| `research/reports/REPORT_V4_*.md` | One report per gate |

---

## 11. Deferred: RQ4 (IDC-aware training), notes for later

Not in scope for this paper. Keep these so nothing built now blocks it:
- **Data:** the train and validation splits from brief v3 §5 (about 1,500 + 200 scenes), with the held-out town and a
  held-out template; mixed with OPV2V train.
- **Method:** a loss wrapper that up-weights IDC objects, ideally **orientation-aware** (penalising heading error on
  single-peer objects), which links it to RQ2's fix.
- **Required baselines:** unweighted fine-tuning on the same data (key control), focal loss, EC-IoU loss
  (Safety-Aligned 3D detection paper), SRA-CP-style risk weighting, peer-only weighting.
- **Evaluation:** RQ1's validated metrics and the closed-loop outcomes from this paper.

---

## 12. Tests (write before large runs)

1. Peer-yaw sweep at θ = 0 reproduces the unmodified predictions exactly.
2. Rotating a peer's frame leaves world-frame points unchanged (max difference < 1 mm).
3. Heading-aware recall equals 2 m recall when every prediction has the true heading.
4. With ground-truth detections, the tracker's velocities match logged velocities within tolerance.
5. Open-loop outcomes with oracle-full detections match the v2/v3 oracle results on the same scenes.
6. Closed-loop: oracle-full on 5 C1 scenes gives no collision; oracle-ego collides in at least one.
7. Impairments wired into HEAL's pipeline give identical clean results to the unwired runner.
8. Per-agent yaw augmentation keeps every ground-truth box in the ego frame unchanged.
9. All v1–v3 tests still pass.

---

## 13. Resources

Verify each link before citing it.

| Resource | Use | Link |
|---|---|---|
| Safety-Aligned 3D Object Detection (NDS-USC, EC-IoU) | Competing metric and loss | https://arxiv.org/abs/2604.03325 |
| SRA-CP (Risk-Aware AP) | Competing cooperative metric | https://arxiv.org/abs/2511.17461 |
| RTL occlusion-risk analysis | Competing kinematic risk weighting | https://arxiv.org/abs/2602.23051 |
| When AV Meets V2X Cooperative Perception: How Far Are We? | Closest closed-loop study of CP models (HEAL, V2Xverse) | https://arxiv.org/abs/2509.24927 |
| Critical AP (Ceccarelli & Montecchi, IEEE Access 2023) | Criticality-weighted detection metric | https://doi.org/10.1109/ACCESS.2023.3272979 |
| Planner-centric metrics (PKL) | Planning-aware evaluation | https://github.com/nv-tlabs/planning-centric-metrics |
| Rethink 3D Object Detection from Physical World (P-AP, L-AP) | Planning-aware AP | https://arxiv.org/abs/2507.00190 |
| EMPERROR | Perception error models and planner sensitivity | https://arxiv.org/abs/2411.07719 |
| MDrive | Perception gains vs planning | https://arxiv.org/abs/2605.10904 |
| V2XBench | Safety-critical closed-loop V2X scenarios (end-to-end) | https://arxiv.org/abs/2608.21032 |
| Ma et al., cooperative perception necessity (TR Part C, 2026) | Related necessity notion | Transportation Research Part C, vol. 185, 105547 |
| PDM-Closed (tuplan_garage) | Planner reference | https://github.com/autonomousvision/tuplan_garage |
| AB3DMOT | Simple 3D tracker reference | https://github.com/xinshuoweng/AB3DMOT |
| HEAL | Models, checkpoints, pipeline | https://github.com/yifanlu0227/HEAL · https://huggingface.co/yifanlu/HEAL |
| CoAlign | Model and checkpoints (OPV2V, DAIR-V2X) | https://github.com/yifanlu0227/CoAlign |
| V2V4Real | Real data and checkpoints | https://github.com/ucla-mobility/V2V4Real · https://research.seas.ucla.edu/mobility-lab/v2v4real/ |
| DAIR-V2X | Real vehicle–infrastructure data | https://github.com/AIR-THU/DAIR-V2X |
| OPV2V | Data and environment | https://mobility-lab.seas.ucla.edu/opv2v/ |
| CARLA 0.9.12 | Simulator | https://carla.readthedocs.io/en/0.9.12/ |
| Apptainer | CARLA on HPC | https://apptainer.org/docs/ |
| SJSU CoE HPC | Compute | https://sjsu.edu/cmpe/resources/hpc.php |
| Earlier work in this repo | Reused code and results | `research/README.md`, `research/reports/`, `opencood/tools/{visrecall,idc,idc_bench,idc_v3}/` |
