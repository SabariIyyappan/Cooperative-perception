# Plan: v3 Phases 1–3 — build the scenario suite, run the CP models on it, measure the IDC metrics

## Context
The v3 brief (`CoAlign/research/briefs/implementation_v3.md`, revised 2026-11-10) is approved. Phase 0 is done:
- labeler `label_v3.py`
- metrics `metrics_v3.py`
- environment check `env_match.py`
- tests
- census (OPV2V test 0 IDC; DeepAccident val 0.0025 %)

None of it is committed yet; it is on branch `idc-v3`. No v3 scenario exists yet.

The user wants everything before new model training (Phase 6) done without waiting. That means: build the
scenario generator, generate the suite, run the cooperative perception (CP) models on it, and measure our
metrics.

### The goal, stated plainly
Show, on scenes built on purpose to contain IDC situations (a car hidden from the ego, seen by exactly one
connected peer, about to interact with the ego), that:
1. today's CP models detect these IDC cars much worse than their AP suggests;
2. AP hides this, because IDC cars are about 1 % of all objects, while the IDC metrics (IDC-AP, IDC recall,
   earliness, criticality-weighted AP) expose it and can rank models differently from AP.

The matched conditions C2–C5 show that the failure comes from the hidden, single-source, interacting situation and
not from something else. The training fix (Phase 6) is out of scope for this run.

### User decisions (2026-11-10)
- **What runs on the scenes:** the CP detectors plus our metrics. Six cooperative models (CoAlign w/o BA, HEAL
  AttFuse, F-Cooper, DiscoNet, CoBEVT, late fusion) plus ego-only versions. No planner or MDrive closed loop.
- **Gates G1 and G2:** write the report, then continue. Stop only on a hard failure: the environment match fails
  after the calibration attempts, or C1 acceptance stays below 10 % after template fixes.
- **Suite size:** the pilot suite only. 10 core templates × 5 matched sets × C1–C5 ≈ 250 scenes (≈ 50–75 GB on the
  laptop; v2 measured about 0.2 GB per binary-PCD scene). Full splits (Phase 4) wait for HPC or an external drive.
- **Models:** only the 6 available locally; nothing is downloaded.
- **Commits:** commit Phase 0 now, then at each milestone below. No Co-Authored-By line (memory rule), and nothing
  is pushed.

## Step 0 — Commit Phase 0
`git add opencood/tools/idc_v3 research/briefs/implementation_v3.md`, then copy `results/idc_v3/REPORT_V3_P0.md`
and the census/agreement CSVs into `research/` with `research/sync_results.sh` (extend it for `idc_v3`). Commit
message: "idc_v3: brief v3, planner-free labeler, metrics, env match, Phase 0 census". No co-author line.

## Step 1 — Environment calibration (fixes the two gaps found in Phase 0)
Runs in the `opencda` env against `carlasim/carla:0.9.12` in Docker (start command from
`results/idc_bench/run_next.sh`), with `results/idc_bench/thermal_guard.sh` on.
1. **Towns:** find which towns OPV2V test and train use (look for town or map fields in the OPV2V yaml and
   additional files and in OpenCDA scenario names). Generate only in those towns among Town01–05 and Town10HD.
   Templates that need Town06/07 are extended-tier anyway. Record the result in DECISIONS.
2. **LiDAR points (v2 has 45k per frame, OPV2V 58k):** sweep `dropoff_general_rate` (0.3 / 0.2 / 0.1 / 0.0) and
   check the intensity-dropoff settings on 2–3 short plain scenes per setting. Compare points per frame and the
   per-ring return profile with OPV2V (reuse the DECISIONS §3 ring measurement). Pick the closest setting. Make
   `recorder.LIDAR_ATTRS` overridable from `v3_config.yaml` with a subclass or wrapper, not an edit to the v2
   file.
3. **Traffic density (S2 has 3 objects per frame, OPV2V 14):** v2 spawns all background traffic more than 50 m
   from the conflict. v3 adds scripted near-ego background cars: lane followers in the ego's road, oncoming lanes
   and queues, each checked against the ego and V paths so it cannot cause a second conflict. Traffic-manager
   traffic stays outside 40 m. The target is the OPV2V objects-per-frame distribution.
4. **Check:** about 8 plain scenes, run through `env_match.py`. Then run CoAlign w/o BA (`idc_bench/run_bench.py`)
   and the HEAL models (`run_bench_heal.py`), and compute AP and peer-only recall with `metrics_v3`. The target is
   CoAlign AP@0.7 within 5 points of 0.915, and HEAL peer-only recall close to 0.61–0.69 at IoU 0.5.

## Step 2 — Constructive generator (`opencood/tools/idc_v3/construct/`)
Reuse: `idc_bench/scenarios.py` (`Route`, `walk`, `make_route`, `junction_pairs`, `highway_pairs`, `Kinematic`,
`polyline_crossing`), `idc_bench/generate.py` (`connect`, `check_agent_order`, `configure_tm`, `CAV_BP`,
`OPV2V_CAR_BPS`, the synchronous `before_tick` batch), `idc_bench/recorder.py` (`Recorder`, `gt_actors.yaml`,
`speed_override`), `idc/geometry.py` (`segment_hits_box2d`, `obb_overlap`), `idc_v3/geom.py`.

| File | Content |
|---|---|
| `templates/<code>.yaml` (X1, X2, X3, T1, T2, M1, L1, L2, R1, P1) | Family, NHTSA type, ego and V manoeuvres, occluder kind(s), road-feature requirement, towns, parameter ranges (speeds, time gap, occluder offsets), peer roles |
| `construct/sites.py` | Site search per template, building on `junction_pairs` and `highway_pairs`. New searches: right-turn-into (M1); multi-lane same-direction straights (L1, L2, R1); curb, shoulder or parking lanes (X1, P1); oncoming left-turn lanes (T1, T2); blind corners (X2, using a map-occlusion check) |
| `construct/motion.py` | A `Kinematic` subclass with a piecewise speed profile (cruise, brake, stop, wait, go) and a lateral profile (lane change, pull-out), so moving occluders, hidden followers, cut-ins and pull-outs share one actor type. Backward solve: all roles reach their key points at the planned conflict time |
| `occluders.py` | Sight-line test over the critical window (4 s → 1.5 s before the conflict): rays from the ego's planned LiDAR position to sample points on V's planned box. The blocked share comes from the occluder footprint, via the box test. Map geometry is checked with `World.cast_ray` (verify it exists in 0.9.12; otherwise run a short semantic-LiDAR pre-pass). It searches occluder parameters (position along the lane, lateral offset, speed, timing) until the blocked share is at least `occluder_block_share` (0.8) |
| `construct/peers.py` | Role-based peer placement. The sole peer has a clear sight line to V for most of the window. The C2 second peer is a second clear-sight peer. Other peers sit in normal traffic positions without a sight line to V. The connected-occluder variant makes the occluder a connected car (tagged). All peers stay within comm range (70 m), and agent folder order keeps the ego first |
| `construct/variants.py` | From one layout and seed: C1; C2 (+ second peer); C3 (occluder removed or shifted); C4 (V's timing shifted by more than `pet_s` + 1 s); C5 (V abandons the manoeuvre: stops, does not turn, or does not cut in) |
| `construct/run.py` | CLI `--template --matched_set --conditions --out_root`. Records through `Recorder` (calibrated LiDAR), writes brief §4.6 metadata (`scenario_meta.yaml` with template, NHTSA, target condition, matched-set id, all parameters, role ids and roles, versions). Then validates (`idc_bench/validate_scenes.check_scene`), computes visibility (`visrecall/compute_visibility`) and labels (`label_v3`). The scene is accepted only if the conflict vehicle's labelled condition equals the target. C1 also needs at least 15 consecutive C1 frames; C5 needs 0 IDC frames for V. Rejected scenes are deleted and resampled, up to 6 tries. Every attempt goes to `attempts.csv` |
| `run_suite.sh` | Restartable, chunked driver: skips accepted scenes, restarts CARLA if it dies, never pauses a running client (only between scenes), and checks disk before each chunk |

Tests (`tests/test_construct.py`, no CARLA needed for the geometry; CARLA-backed tests are skipped when no server
is running): brief §12 tests 1, 2, 2a, 2b and 8. Test 8 is "loads through every model's test config", run on the
pilot scenes.

**Commit** after Step 2 plus the first accepted scenes.

## Step 3 — X1 pilot → G1 report (then continue)
- 10 matched sets × C1–C5 = 50 scenes of X1.
- G1 report `research/reports/REPORT_V3_G1.md` covers:
  - acceptance per condition;
  - C1 window lengths;
  - environment match (histograms against OPV2V);
  - CoAlign AP on C5 and plain scenes;
  - wall time and disk per scene.
- Continue unless it is a hard failure.

## Step 4 — Other 9 core templates → pilot suite
- 5 matched sets × C1–C5 for each of X2, X3, T1, T2, M1, L1, L2, R1 and P1.
- Each template gets a 2-set smoke test first, and its spec is fixed if acceptance fails.
- The suite totals about 275 scenes, under `data/idc_v3/pilot_suite/`.
- Hold-out rules:
  - town hold-out and seed separation are recorded now, so the later train and test splits stay leak-free;
  - matched sets stay together.
- Per-template acceptance table. **Commit.**

## Step 5 — Audit: run the CP models
- **Inference on the clean suite:**
  - CoAlign w/o BA (fusion and ego-only) through `idc_bench/run_bench.py`;
  - HEAL AttFuse, F-Cooper, DiscoNet, CoBEVT and late fusion (fusion and ego-only where supported) through HEAL's
    native pipeline `idc_bench/run_bench_heal.py`;
  - dumps go to `results/idc_v3/P3/dumps/`.
- Before ranking, confirm that each model's OPV2V-test AP@0.7 matches its published value (v2 already has this
  for CoAlign and AttFuse; check the rest).
- **Impairments** (`idc_bench/impairments.py`, through the existing `--impair/--level` flags):
  - pose noise σ 0.1–0.8, latency 1/2/3/5 frames, packet loss 10/30/50 %;
  - random and targeted dropout, on scenes with at least 2 peers;
  - order: CoAlign first, then the HEAL models;
  - GPU jobs run one at a time with the thermal guard on.

## Step 6 — Metrics → G2 report
- `metrics_v3.py`, grouped by model × condition × template × impairment. It produces AP, IDC-AP, criticality-weighted
  AP (w 10/50/100), IDC recall at IoU 0.5, IoU 0.7 and centre distance 2 m, peer-only recall, per-condition
  recall, earliness, and the IDC share of objects.
- 2,000 bootstrap resamples by scene; Kendall τ between AP and each IDC metric.
- Add a `--group_by` that can split by several metadata keys (template, condition, occluder kind,
  connected_occluder).
- G2 report `research/reports/REPORT_V3_G2.md`:
  - Is IDC recall clearly below overall recall and AP for most models?
  - Do AP and the IDC metrics rank at least one model pair differently?
  - The C1-vs-C2/C3/C4/C5 contrasts.
  - Robustness curves.
  - Measured IDC share.
- Update `opencood/tools/idc_v3/README.md` (reproduction commands) and `DECISIONS.md`, then `sync_results.sh`.
- **Final commit.**

## Risks and how they are handled
- **CARLA crashes or thermal pauses:** chunks are restartable, the guard only pauses between scenes, and CARLA is
  restarted automatically.
- **Generation time:** v2 measured about 10–20 minutes per scene, so roughly 2–4 days of laptop time for the suite.
  The G1 report gives the real number.
- **Disk:** the driver stops if less than 40 GB would remain free. The v2 data is not touched (deleting
  `s2_scale_incomplete` was not approved).
- **A template cannot reach acceptance** after spec fixes: it is reported as failed, with its attempts log, and the
  remaining templates continue.
- **`World.cast_ray` missing in 0.9.12:** fall back to the semantic-LiDAR pre-pass (slower, but it works).

## Verification
- All unit tests pass: `python -m unittest opencood.tools.idc_v3.tests.test_label_v3 ...test_metrics_v3
  ...test_construct` and the v1/v2 suites.
- Every accepted scene passes `validate_scenes`, loads through each model's test config, and its labelled condition
  equals its target.
- The env-match table against OPV2V is in the G1 report.
- `metrics_v3` standard AP equals the library AP for every dump; this was already verified on v2.
- The G1 and G2 reports exist, with tables and figures, and the milestone commits contain no co-author line.
