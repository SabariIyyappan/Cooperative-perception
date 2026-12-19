# Plan: from v3 to an ICCV 2027 paper (implements brief v4, with the v3 leftovers folded in)

## Context
- **Where we are.**
  - v3 Phases 0–3 are done and G2 passed (branch `idc-v3`, commit `53db3e4`, pushed to `mine`).
  - The heading failure was found: F-Cooper, AttFuse and DiscoNet turn the box of a car that only one peer sees by
    the angle between that peer and the ego.
- **The new brief.** `implementation_v4.md` (repo root) sets the paper as RQ1 (which metric predicts safe driving)
  plus RQ2 (the cause and fix of the heading failure). Training (RQ4) is deferred.
- **Time.** Today is 2026-12-13. The ICCV deadline is about 2027-03-08 (abstract about 03-01), so **12 weeks**. The
  brief assumed 14.
- **Hardware.** The laptop has an RTX 2070 8 GB and 140 GB free disk, and runs hot. SJSU HPC (A100/H100) is set up
  for ssh, but CARLA has never run there.

### What exploration established (changes the plan)
- **No runner bug is visible in the code.**
  - `run_bench_heal.py detect_native` uses HEAL's own dataset, model and inference unchanged. It only changes the
    modality, `test_dir` and `comm_range`, and never touches yaw.
  - All four HEAL models warp peer features with the same `warp_affine_simple` (`tools/HEAL`, commit `96812ed`).
- **A concrete mechanism to test.** In the four HEAL checkpoints:
  - `proj_first: false`: each peer encodes its points in its own frame, and its feature map is then warped spatially.
    Nothing rotates the direction information inside the features.
  - The config lists `random_world_rotation`, but HEAL's intermediate dataset **never calls the augmentor**. Training
    therefore saw no rotation augmentation.
  - Per-pixel fusion (max, attention, disco) copies the peer's feature where the ego is blind. CoBEVT's windowed
    attention over space and agents (stride 4) apparently corrects this.
  - OPV2V peers are mostly at 0° or 180° to the ego, and a 180° flip keeps the box corners in place. **AP and our
    long-axis heading check (folded to 0–90°) both hide 180° flips.** That needs checking with the signed heading.
- **Reusable for RQ1:**
  - `idc/planner_pdm.py` (`Planner`, `evaluate_gt`, `gt_observation`, IDM mode);
  - the E7 open-loop code (`idc/audit_from_visrecall.py:det_scene`, `idc_bench/analyze_bench.py:drive_scene`);
  - `idc_bench/closed_loop.py` (log replay; the ego replans and others replay);
  - `bench_scene.BenchScenario` with each scene's `gt_actors.yaml` for logged futures.
- **Missing for RQ1:**
  - a tracker (E7 copies true velocities from ground truth; MDrive's `sort.py` can be adapted);
  - a v3 role adapter (`hazard` → `conflict`);
  - live closed loop on v3 scenes (`build.py` has no external-controller mode);
  - impairments in the HEAL runner (`impairments.apply` wraps `retrieve_base_data`; HEAL's dataset has one).
- **Small fidelity items:**
  - DiscoNet loads epoch 23, because the best-val file has a trailing `_`.
  - CoBEVT loads epoch 39.
  - Check both against published AP.

## The paper (target contributions)
1. **Benchmark:** a constructive IDC scenario suite with matched conditions C1–C5 and planner-free labels, plus an
   audit showing AP is blind to IDC failures. This is v3, scaled to the full test split.
2. **RQ1:** which detection metric predicts driving safety. Measured with a tracker and a planner, open-loop on all
   systems and closed-loop on a subset, against AP, our IDC metrics and recent competing metrics.
3. **RQ2:**
   - the discovery that intermediate fusion without per-agent rotation decodes peer-only headings in the peer's
     frame;
   - a controlled proof (rotation sweep) and the mechanism;
   - confirmation on real data;
   - a model-agnostic fix (per-agent yaw augmentation) at no AP cost.

## Work plan (weeks from 2026-12-14; gates are STOP points for the user)

### Week 1: settle RQ2's foundation and start the slow external items
- **Branch.** Create `idc-v4` from `idc-v3`. Start `opencood/tools/idc_v4/DECISIONS.md` with the v4 §2
  pre-registration:
  - H1–H6;
  - primary outcome: C1 at-fault collision rate;
  - thresholds;
  - tests.
- **6.1 bug check** (laptop):
  - run HEAL's unmodified `tools/HEAL/opencood/tools/inference.py --fusion_method intermediate` on OPV2V test with a
    small save hook, and repeat the heading-by-peer-angle table;
  - add the **signed** heading (0–180°) from corner order to catch 180° flips;
  - confirm published AP for DiscoNet and CoBEVT with the chosen epochs.
- **6.2 rotation sweep** (laptop GPU, about 1–2 days of compute):
  - new `idc_v4/heading/sweep.py`;
  - on v3 C1 frames and OPV2V single-peer frames, rotate the witness peer's points by −θ and add θ to its pose yaw,
    for θ = 0–180° in 15° steps;
  - use a circular crop to avoid the crop confound;
  - all 5 models, through a dataset wrapper in the style of `impairments.apply`, with no library edits.
- **Literature check** (web-fetch agent): novelty of the heading-frame failure. Read
  - "When AV Meets V2X CP" (2509.24927), V2XBench and SRA-CP;
  - HEAL, V2X-ViT and CoBEVT issues;
  - any rotation-augmentation note in OPV2V and V2V4Real.

  Record it in `DECISIONS.md`.
- **External items the user starts** (only you can do these):
  - DAIR-V2X-C registration;
  - V2V4Real download;
  - OPV2V train and validation (Hugging Face `gqk/opv2v`; check it is complete), onto HPC storage.
- **HPC smoke test:**
  - an Apptainer image from `carlasim/carla:0.9.12`, with headless rendering on a GPU node;
  - the `coalign` and HEAL environments;
  - regenerate 3 v3 scenes from their seeds and check they match the laptop versions.
- **Gate GA:**
  - **pass:** the sweep error follows θ for F-Cooper, AttFuse and DiscoNet, and stays under 5° for CoAlign and
    CoBEVT; the unmodified HEAL script shows the same.
  - **fail:** if it's a runner bug, fix it, rerun the v3 HEAL dumps, and drop RQ2. The paper becomes benchmark +
    RQ1.

### Weeks 2–3: metrics, open-loop outcomes, and generation starts
- **New metrics** (`idc_v4/metrics_ext.py`, on top of `metrics_v3.py`). These close the v3 leftovers.
  - heading-aware IDC recall (2 m and heading ≤ 30°);
  - IDC heading error (median and 90th percentile, signed and folded);
  - lead time at 2 m and at heading-aware;
  - false positives per frame near the ego path.
  - Competing metrics, each reimplemented with a citation:
    - Risk-AP (SRA-CP);
    - EC-IoU AP;
    - RTL-weighted recall.
- **Tracker** (`idc_v4/tracker.py`): constant-velocity Kalman, adapted from MDrive `utils/tracking/sort.py`.
  Velocities come only from tracks (no ground-truth velocity), which fixes the E7 flaw.
- **Open-loop outcomes** (`idc_v4/outcome_openloop.py`): reuse `det_scene` / `drive_scene` + `Planner` +
  `evaluate_gt` on `BenchScenario`.
  - **Two prediction variants:**
    - track velocity;
    - box heading × track speed.
  - **Two planners:** PDM (primary) and IDM.
  - **Reference systems:** oracle-full, oracle-ego, and oracle-full with rotated headings (only if GA passes).
  - **Data:** the 176 pilot scenes, 8 models, clean.
- **Wire impairments into the HEAL runner:**
  - pose noise, latency 1 and 2, witness drop, random drop;
  - test that clean results don't change.

  That gives about 56 open-loop systems.
- **HPC generation** (unattended, weeks 2–5):
  - first the A3 AP-gap test on 20 plain scenes (denser near-ego traffic). Adopt the fix only if it closes the gap to
    about 5 points;
  - then the **full test split**, about 800 scenes / about 400 C1, with:
    - a held-out town;
    - thin cells filled (M1 C3, T1 C2 and C4, X3, L2);
    - **varied C3/C4 retries** (occluder shift and V timing), which closes the v3 leftover.
- **Gate GB:**
  - **pass:** do metrics disagree in outcome terms on the pilot? For example, does F-Cooper's 2 m lead become fewer
    collisions or not, and does AP correlate worse than IDC recall at IoU 0.5 / heading-aware?
  - **fail:** the paper narrows to the benchmark + RQ2.

### Weeks 3–6: RQ2 mechanism and fix; closed-loop build
- **6.3 cause analysis.** Already known from the code:
  - no augmentation in intermediate training;
  - `proj_first: false`.

  Remaining tests:
  - count OPV2V-train single-peer cars by witness angle (90° vs 0°/180°);
  - a **feature-level probe**: train a small heading probe on fused features, ego-visible vs peer-only;
  - an ablation on the fusion operator if cheap.
- **6.4 fix** (HPC, needs OPV2V train):
  - per-agent yaw augmentation as a dataset wrapper (`idc_v4/finetune/`): rotate each peer's frame and keep the world
    fixed (test 8);
  - fine-tune AttFuse, F-Cooper and DiscoNet, each with and without the augmentation (same schedule);
  - report:
    - turned-peer heading error (sweep, v3, OPV2V);
    - OPV2V test AP within ±1 point;
    - v3 IDC recall at IoU 0.5.
- **6.5 real data (gate GD):**
  - V2V4Real first: OPV2V format, released checkpoints for the same models. Count turned-witness objects first.
  - Then DAIR-V2X-C: the roadside unit is usually turned, and it has CoAlign/HEAL checkpoints.
  - The adapter follows `idc_bench/adapters/` (DeepAccident).
- **Closed loop** (`idc_v4/closedloop/`, HPC):
  - add an external-controller mode to the v3 builder that spawns the scene from `scenario_meta.yaml` without the
    Recorder;
  - each tick: ego and peer LiDAR → model (in memory) → tracker → `Planner` → kinematic ego step along the route (the
    same as `closed_loop.py`, no PID needed);
  - the conflict car and peers follow their scripts; background traffic uses the traffic manager.
- **Gate GC** (by the end of week 6):
  - oracle-full has about 0 C1 collisions, oracle-ego clearly more, and the runtime is acceptable on HPC.
  - **fallback:** if GC fails, run detection-driven log replay. Port `closed_loop.py` to v3 (`hazard` → `conflict`),
    fed by `det_scene`, using logged-frame detections while the ego's drift stays small. Report it as a limitation.

### Weeks 6–9: full runs (experiment freeze 2027-02-14)
- Full open-loop: all systems on the full test split.
- Closed-loop: about 12 systems:
  - the 3 oracles;
  - 5 models clean;
  - CoAlign and F-Cooper with latency 2 and with the witness dropped;
  - plus the fixed models.

  All C1 scenes, plus an equal number of C4/C5 scenes, × 3 seeds.
- Refresh the v3 audit numbers on the full split: the benchmark tables.

### Weeks 9–12: analysis and writing
- `idc_v4/analysis/`:
  - system-level Spearman and Kendall correlation of each metric with each outcome, with a bootstrap CI of the
    difference against AP@0.7;
  - an event-level logistic model (collision on detection features, with system as a random effect);
  - H2 residuals;
  - open-loop vs closed-loop agreement.
- Figures, supplementary material, a reproduction README, and a release of the suite and code. Abstract by about
  03-01, submission by 03-08 (IROS backup on 03-02).

## Cut order if late (keeps the paper intact)
1. Closed loop: full → pilot plus log-replay fallback.
2. DAIR-V2X → V2V4Real only.
3. Extra models (V2X-ViT, V2VNet) → skip.
4. Competing metrics: keep EC-IoU and Risk-AP, drop RTL.
5. Full-split size → about 25 C1 per template.

## Critical files
- **New:**
  - `CoAlign/opencood/tools/idc_v4/{DECISIONS.md, v4_config.yaml, metrics_ext.py, tracker.py, outcome_openloop.py, heading/, finetune/, closedloop/, adapters/, analysis/, tests/}`;
  - `research/reports/REPORT_V4_{GA,GB,GC,GD}.md`.
- **Reuse:**
  - `idc_v3/metrics_v3.py`, `label_v3.py`, `construct/build.py` (new controller mode via a subclass or flag);
  - `idc/planner_pdm.py`, `idc/audit_from_visrecall.py`;
  - `idc_bench/{analyze_bench.py, bench_scene.py, closed_loop.py, impairments.py, run_bench.py, run_bench_heal.py}`;
  - `research/results/idc_v3/P3/boxcheck/*.py`.
- **No edits** to OpenCOOD or HEAL library code: wrappers only.

## Verification
- v4 §12 tests in `idc_v4/tests/`:
  - sweep at θ = 0 gives the original predictions exactly;
  - world points are unchanged under the peer rotation;
  - heading-aware recall equals 2 m recall when headings are true;
  - tracker velocities match the logged ones;
  - the oracle open loop matches the v2/v3 oracle;
  - closed-loop oracle sanity;
  - HEAL impairments give clean results identical to the unwired runner;
  - the augmentation keeps ground-truth boxes fixed.
- All v1–v3 test suites still pass.
- Each gate gets a short report with tables and bootstrap CIs, and a stop for the user's decision.
- Commits at each milestone, with **no co-author line**; push only to `mine` after you approve.
