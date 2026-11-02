# IDC benchmark (v2): decisions log

Brief: `research/briefs/implementation_v2.md`. v1 code in `opencood/tools/idc/` is imported, not copied.
Library code under `opencood/` is unchanged.

## 0. Carried over from v1 (unchanged unless noted)

Primary label setting = v1 pre-registration (`opencood/tools/idc/DECISIONS.md` §0): LiDAR points in box τ = 3,
horizon 3 s, TTC 1.5 s, inflation 0.5 m, constant-velocity prediction, PDM-Closed re-implementation, peer CAV states
known over V2X, virtual stop lines on. Agent bodies are excluded from labelled objects and recall
(`exclude_agent_bodies`), and stay as planner obstacles.

## 1. Environment (E2), verified 2026-10-24

- **CARLA 0.9.12** runs headless in Docker (`carlasim/carla:0.9.12`, `--gpus all --net=host`, `-RenderOffScreen`).
  It listens on 2000/2001. The image ships Town01–05 and Town10HD, but not Town06/07 (AdditionalMaps); none are
  needed for S1/S2/S5.
- **Client:** conda env `opencda` (py3.7.10 per OpenCDA `environment.yml`), with the CARLA 0.9.12 cp37 wheel copied
  from the image (`tools/carla_0.9.12_PythonAPI`).
- **OpenCDA:** cloned at `tools/OpenCDA`, commit `72b17e7`.
- **OPV2V sensor setup, measured from OPV2V test point clouds:**
  - max range 119.9 m;
  - elevation +2° to −25°;
  - about 57k points per frame;
  - 4 columns (xyz + intensity);
  - LiDAR mounted 1.90 m above `true_ego_pos`.
  This matches OpenCDA's `default.yaml` LiDAR exactly: 32 channels, range 120, 1M points/s, rotation 20 Hz, fov
  +2/−25, dropoff 0.3/0.7/0.4, noise 0.02. OpenCDA's `DataDumper` saves every 2nd simulation step after skipping the
  first 60, which matches OPV2V's timestamp keys (step 2, dt 0.1 s). **Generated scenes use OpenCDA's default LiDAR
  unchanged.**
- **CoAlign box alignment on new data** needs a stage-1 uncertainty model. Its checkpoint is not in the authors'
  `coalign_precalc` release, which holds only `stage1_boxes.json` for OPV2V train/val/test and DAIR-V2X. Until it is
  obtained, generated scenes are evaluated with CoAlign without box alignment and with ego-only.

## 2. DeepAccident adapter (E1/E7), verified on val

- **Layout and fields:** documented in `adapters/deepaccident.py`.
- **Time:** 10 Hz (finite-difference / labelled speed median 0.98). Speeds in m/s. Scenarios are 51 frames (5 s), so
  with a 3 s horizon 21 frames per scenario are labelled.
- **Agents:** 4 vehicles + 1 infrastructure unit, LiDAR 32 channels, 70 m range. That is shorter than OPV2V's 120 m,
  and it affects sole-source distance distributions. Report it next to the census.
- **Agent ids:** the meta file's `agents id` order is [ego_vehicle, ego_vehicle_behind, other_vehicle,
  other_vehicle_behind], verified by matching each agent's own (−100) box with the others' labels. The
  infrastructure unit gets id −1 and is a sensing agent with no body.
- **Visibility:** points in the labelled 3D box from each agent's own LiDAR (ground margin 0.2 m, as
  compute_visibility). At τ = 3 it agrees 100 % with DeepAccident's own per-agent `n_pts` (315 pairs, correlation
  0.999). No ray-cast label.
- **Egos:** every vehicle agent is used as ego in turn. The census reports the default ego (`ego_vehicle`), the two
  colliding vehicles, and accident vs normal scenarios separately. Bootstrap clusters are scenarios (all egos of one
  scenario together).
- **All labelled classes are objects.** Pedestrians and cyclists, if present, are included in the census and
  reported. This differs from OPV2V's vehicles-only GT.
- **Calibration pickles** are untrusted downloads, loaded with a numpy-only unpickler.

## 3. E2 toolchain pilot results (2026-10-24)

- **The OPV2V LiDAR is 64-channel, not OpenCDA's current default.** Measured from OPV2V test point clouds:
  - 64 elevation rings, +2° to −25°, spacing 0.45°;
  - 0.354° azimuth step, i.e. 1,016 samples per ring per rotation, so 64 × 1,016 × 20 Hz ≈ 1.3M points/s;
  - ground-ring return fraction 0.70, matching dropoff_general_rate 0.3.

  OpenCDA's current `default.yaml` (32 channels, 1M points/s) gave 34.7k points per frame and CoAlign AP@0.7 0.60.
  With 64 channels / 1.3M it gives about 45k points per frame and AP 0.85–0.90. `recorder.LIDAR_ATTRS` uses
  64 / 1.3M; everything else is OpenCDA's default.
- **Vehicle set:** background traffic uses OpenCDA's `car_blueprint_filter` list for CARLA 0.9.11 (the OPV2V era),
  translated to 0.9.12 names. 2020 models, trucks, vans and emergency vehicles are excluded. The new 0.9.12
  ambulance had recall 0 zero-shot. Scenario roles that need a truck or bus (occluders) are allowed but reported
  separately.
- **Traffic manager:** OpenCDA's OPV2V settings (speed −10 %, traffic lights ignored 100 %, auto lane change on).
  Respecting lights caused frequent harsh stops.
- **Connected cars** in plain scenes are placed on the ego's road (same CARLA road id, 8–60 m apart). Peers on
  other streets behind buildings lowered LiDAR-vs-ray-cast agreement to 0.54.
- **OPV2V `vehicles` lists are hit-filtered:** within 120 m and hit by that agent's semantic LiDAR (OpenCDA
  `filter_vehicle_out_sensor`). Generated yamls follow the same rule. `gt_actors.yaml` keeps every vehicle
  unfiltered for the labeler, so hidden hazards are never missing from safety evaluation.
- **Pilot (3 scenes, Town05/03/10HD, 2–3 connected cars, 243 frames):** CoAlign without box alignment AP@0.7
  0.873 (OPV2V test 0.915); ego-only 0.714 (0.743). Inside the 5–10 point domain-gap band.
  - First run with 32-channel LiDAR and unrestricted traffic: 0.60. After the LiDAR fix: 0.901 / 0.728, on scenes
    whose peers were not yet road-constrained.
- **Validation:** all pass on format, dt and units (finite-difference / yaml speed 0.999), gt consistency, no
  teleports, no spawn overlaps. Two realism differences are reported, not failed:
  - harsh braking (|dv/dt| > 15 m/s²) on 0.3–0.7 % of object-steps vs 0.009 % in OPV2V (CARLA 0.9.12 TM);
  - LiDAR-vs-ray-cast agreement 0.74–0.84 vs 0.90 on OPV2V (building occlusion in these towns).
- **Cost:** about 8 s of simulated driving in 90–170 s wall time with 2–3 connected cars, about 130 MB per agent
  per 8 s (ASCII PCD, as OPV2V).

## 4. Labels on generated scenes (E3), pre-registered 2026-10-24 before any G1 label was inspected

- **Labeler:** v1 `FrameLabeler` on `BenchScenario`.
  - Tracks come from `gt_actors.yaml` (every vehicle, hit-filter not applied).
  - The ego path is the planned route from `scenario_meta.yaml`.
  - Visibility comes from `compute_visibility.py` on the OPV2V-format yamls. A hazard that no agent's semantic
    LiDAR hits is not in any list, so it is classed `unavailable`, which is correct.
- **Decision deadband:** `decision_slow = -0.5` m/s² (v1: 0). Near-constant speed counts as "proceed", not
  "slow". This changes plan-changing only; safety-critical and IDC are unaffected. The v1 default is unchanged.
- **Time to conflict** per frame = (conflict tick − frame tick) × 0.05 s. With a 2 s window after the conflict
  and a 3 s label horizon, frames up to 1 s before the conflict are labelled.
- **Roles** (hazard, occluder, peer mode, background) are attached to every labelled object, so G1 can check
  whether IDC objects are the staged hazards.

## 5. DeepAccident census: clips end at the crash (found 2026-10-24, after the first census run)

- **Clip length:** in every accident clip checked (28), the colliding pair's closest approach is the clip's last
  frame (clips are 3.6–9.4 s, median 5.35 s).
- **Effect on the first run:** that run required a full 3 s of future, so every labelled frame was ≥ 3 s before the
  crash and the 0–3 s before impact were never labelled. Its result (2–3 IDC instances, a 0.6–1.0 point at-fault
  reduction) measures this clip structure, not the dataset's content. It is kept as `labels_deepaccident_val.pkl`
  and reported as such.
- **Second run:** `min_future_s: 1.0` labels frames with ≥ 1 s of future and evaluates on the steps that exist, up
  to the crash (`labels_deepaccident_val_minfut1.pkl`). This is the DeepAccident primary for the census. The
  settings are otherwise identical.

## 6. First E3 pilot invalid: generator bugs (2026-10-25)

The first 120-scene pilot (archived in `data/idc_bench/pilot_s_v1_buggy`, `results/idc_bench/E3_v1_buggy`) failed
validation in 112 of 120 scenes, so it is not used for the gate. Three bugs, all fixed:

1. **Pose jitter.** `set_transform` is asynchronous and sometimes landed one tick late (1.5× steps,
   "teleports"). Kinematic poses are now applied with `apply_batch_sync` before each tick. A test scene shows
   0 teleports.
2. **Queue peers misplaced.** They were filtered on junction-internal road ids, which excluded nothing, so they
   were sometimes placed on the ego's own lane. Approaches are now compared by incoming road, and positions within
   4 m of the ego or hazard route are rejected. These peers caused every benign-twin at-fault plan.
3. **Spawn overlaps.** Followers whose start was clipped to the route start overlapped other roles. Such
   followers are now dropped, as is any peer starting within 6 m of an already placed role (recorded in
   `skipped_roles`).

Preliminary signal from the invalid run, for the record only: S2 had IDC in 4/20 hazard scenes (all IDC = the
staged hazard); S1 and S5 had 0. The re-run uses the bug-fixed generator with **no tuning** (user decision); any
tuning is decided from the clean G1 result.

## 7. Clean E3 pilot: two findings in the detection stage (2026-10-25)

- **Ego self-detection.** The library GT includes the ego's own body (peers list it), and fusion detects it
  (1,725 of 1,821 S2 benign frames). `audit_from_visrecall.det_scene` turned that detection into a static obstacle on
  the ego, which corrupted detection-driven plans (decision agreement 8–20 % for fusion vs 72–82 % ego-only).
  Fixed: detections matched to the ego id, or unmatched ones centred inside the ego, are dropped. This also fixes
  v1 E7 on OPV2V, which is re-run.
- **Occluder trucks are undetected zero-shot.** Recall in S2 benign twins: carlacola truck 0.06, sprinter 0.29,
  vs cars 0.7–0.98. OPV2V has no trucks, so AP on scenario scenes (fusion w/o BA 0.74–0.76) is below the plain
  pilot (0.87) because of the occluders, not the sensor or format. Report it as a finding: the occluding truck is
  itself invisible to OPV2V-trained models.
- **Frames with no GT objects** (no agent's LiDAR hits any vehicle; 80 frames) are skipped in `run_bench.py`,
  because the library's `generate_gt_bbx` fails on empty GT.

## 8. Closed-loop log replay (plan Phase A), pre-registered 2026-10-29 before any closed-loop result was run or viewed

Plan: `research/plans/PLAN_S2_RQ1_RQ4.md`. Code: `closed_loop.py`.

- **Why:** G1 scored plans open-loop per frame, so early braking never changed the ego's later position. The
  replay lets the ego act on its plans.
- **Ego:** starts at the first recorded frame (8 s before the conflict) at its logged speed, at its logged position
  projected onto the planned route. Every 0.1 s (each frame) it replans with the labeler's planner and moves to the
  plan's next state (progress and speed along the route). Lateral motion is not simulated: the ego stays on its
  route.
- **Other actors** replay `gt_actors.yaml`, including the hazard and every peer. They do not react to the ego.
- **What the ego knows** at each frame, from the logged visibility labels (τ = 3, as the labels):
  - *ego_only*: objects the ego's LiDAR sees;
  - *full*: objects any connected car in comm range sees, plus peer cars' own states (as the labels);
  - *oracle*: every present actor.

  Visibility comes from the logged ego pose. The distance between the simulated and the logged ego position is
  recorded per frame (max and share of frames > 2 m).
- **Virtual stop lines are off:** they are derived from the logged ego stopping, which is meaningless once the ego
  is simulated. The staged junctions have no signals.
- **Outcomes per scene and mode:**
  - **primary:** crash = an at-fault collision under the labeler's nuPlan typing (no box inflation) during the
    replay. Being hit from behind, or hit while stopped, is not at fault. This matters here because the replayed
    followers do not react: if the ego brakes harder than in the log, a follower drives into it, which is a replay
    artefact;
  - secondary: any overlap with any actor, overlaps from behind (the replay artefact), minimum TTC to the hazard,
    distance travelled, first frame with a braking command (planned acceleration < −1 m/s²), first frame the
    hazard is known.
  (Revised before anything was run: the first draft used "any overlap" as primary.)
- **Braking settings:**
  - *primary:* the labeler's planner unchanged (IDM decel cap 3 m/s²; emergency brake 4.05 m/s² only at ego
    speed ≤ 5 m/s);
  - *eb6* and *eb8:* emergency brake at 6 or 8 m/s² **at any ego speed** (`max_ego_speed` = ∞).

  The 5 m/s condition is the main reason to test these: at normal speeds the primary planner cannot brake harder
  than 3 m/s².
- **Decision rule A2 (S2 crossing, hazard scenes, all 19 incl. the ones failing validation; valid-only reported
  next to it):**
  - *benefit is real* if (ego_only crashes − full crashes) ≥ 3 scenes and the paired bootstrap 95 % CI (1,000
    resamples of scenes, seed 303) excludes 0, under the primary or the eb6 setting;
  - otherwise the tuning round also shifts timing toward hazards that are avoidable when seen early.
- **Sanity conditions** (a failure is a bug, not a result):
  - oracle mode on benign twins gives 0 crashes in the primary setting;
  - one replay step equals the first step of the open-loop plan for the same scene.

## 9. Models, impairments and the MDrive port (plan Tracks R3, R4, M), 2026-10-29

**Released checkpoints (R3 step 1).**
- **OpenCOOD model zoo:** PointPillar late, early, AttFuse, F-Cooper, V2VNet and CoBEVT, plus FPV-RCNN. These are on
  UCLA Box, which refuses command-line downloads (HTTP 403), so they need a browser download by the user.
- **HEAL** (`yifanlu/HEAL` on Hugging Face) is downloadable directly. It has OPV2V LiDAR-only checkpoints for AttFuse,
  F-Cooper, DiscoNet and CoBEVT (`HeterBaseline_opv2v_lidar_*`) and `Late_Fusion`. They are stored in
  `tools/heal_ckpt/` and loaded as tensors only.
- **These are the same checkpoints MDrive's perception-swap agents use** (`MDrive/tools/perception_runner.py`), so
  the offline audit and the live runs share one detector set.
- **No training is needed for ≥ 5 models:** CoAlign w/o BA, plus HEAL AttFuse, F-Cooper, DiscoNet and CoBEVT.
- **Code paths.** HEAL needs its own `opencood` package, which clashes with this fork's, so `run_bench_heal.py`
  runs in two processes:
  - `detect`: HEAL first on `sys.path`;
  - `merge`: this fork.

  Fixes to the tools copies, outside this repo:
  - MDrive's copy of HEAL lacks `heter_model_baseline.py`, so HEAL is cloned at `tools/HEAL` (commit of
    2026-10-29), with its `box_overlaps` extension built in place;
  - `disco_fuse.py` is copied from MDrive into `tools/HEAL`.
- **Same ground truth for every model.** HEAL predictions are scored against the CoAlign dump's ground truth for the
  same frames and agents (its `cav_id_list`). Predictions are cut to CoAlign's evaluation range
  ([−140.8, 140.8] × [−40, 40] m) and scored with the same matcher, so AP and IDC-Recall are comparable across
  models.

**Impairments (R4).**
- **Wrapper only:** `impairments.py` wraps `retrieve_base_data`.
- **Ground truth does not change:** the library builds GT from every agent's `vehicles` list, so a dropped peer's
  list is merged into the ego's first.
- **Latency** moves only the peer's LiDAR and LiDAR pose to the earlier frame (clipped to the scene's first frame);
  its `vehicles` list stays current.
- **Packet loss** drops random LiDAR points of peers. This is a stated proxy for feature loss, because a
  feature-level hook would need library edits.

**MDrive port (M2), `to_mdrive.py`.**
- **Peers become MDrive egos:** cooperators must be system-driven egos to carry sensors, so peers drive their logged
  paths under the system's planner instead of replaying.
- **The rest replay:** hazard, occluder and background become replay NPCs (timed waypoints every 0.1 s).
- **No position trigger exists for replay NPCs**, so the ego's arrival is matched by a time shift. `--ego_speed`
  shifts all replayed actors so the hazard reaches the conflict point when an ego at that speed would. Its value
  is set from a measured stock run of the system (M1), and it is reported per scene.
- **MDrive's `precrash` set** (12 scenarios A–L, 2 connected cars and static trucks, Town05) matches OpenCDA-∞'s
  OPV2V-Safety layout. There the "threat" is the second connected car, not an unconnected hidden car. It can be
  labelled with our pipeline as an external comparison (E7).

## 10. The one tuning round (plan Phase C), fixed 2026-10-29 before any tuned scene was generated

Allowed once by the brief (G1 pivot). The changes are the four from the G1 report, nothing else:

1. **S5 geometry** (`geometry: adjacent_truck`):
   - at the conflict time the truck drives in the adjacent lane slightly ahead of the ego (0–8 m);
   - the hazard is 2–8 m ahead of the truck in that lane and cuts into the ego's lane;
   - truck and hazard move at the hazard's speed, and the faster ego approaches from behind;
   - the pilot's lead truck in the ego lane, and its keys `truck_gap_m` and `hazard_offset_m`, are no longer used
     for S5.
2. **Peer mode `cross_far`** (S1 and S2), sampled uniformly with the existing modes: a moving car on the hazard's
   road coming from the far side of the junction (the opposite lane of the hazard's exit road), stopping 2 m
   before the line. Peers are still not placed by visibility.
3. **S1 offset** [−1.0, 2.0] s (pilot: [−1.5, 1.5]). S2 timing is unchanged.
4. **Variant `s2_crossing_occ_opv2v`:** S2 with occluders from the OPV2V vehicle set (nissan.patrol,
   jeep.wrangler_rubicon) instead of trucks and vans. It separates occlusion from out-of-distribution occluder
   classes, and is reported next to S2, not pooled with it.

- **Gate G2** (plan): go if at least 2 of the 3 types (S1, S2, S5) have IDC in ≥ 30 % of hazard scenes and the A2
  rule passes on the pooled IDC types; otherwise fall back to the census + S2 paper.
- **Seeds:** 101–120 per type, so the tuned scenes never share a seed with the pilot (1–20).
- **Output:** `data/idc_bench/tuned/`.

**Addendum (2026-10-29), after the Phase A result and before any tuned scene was generated.**
- **A2 failed.** In S2 hazard scenes the closed-loop ego has 0 at-fault crashes in every mode and setting
  (ego_only, full and oracle; primary, eb6 and eb8). Ego-only, it first sees the hazard a median of 4.2 s before
  the conflict (full sharing 5.1 s), early enough to stop at 3 m/s².
- **Secondary outcome (not part of the rule):** non-rear overlaps in S2 hazard scenes number 6 ego_only, 3 full and
  2 oracle.
- **As pre-registered, the tuning round also shifts timing toward hazards avoidable only when seen early:** S2
  speeds become ego [9, 14] and hazard [9, 14] m/s (pilot: [6, 11] and [6, 12]); offsets are unchanged.
  - Rationale: the reveal distance is set by the occluder geometry, so at about 1.5× the speed the ego-only
    warning shrinks to about 2.8 s, while peers still see the hazard earlier.
  - Speeds stay within urban limits (≤ 50 km/h).
  - The `s2_crossing_occ_opv2v` variant gets the same speeds. S1 and S5 are changed only as in items 1–3.

## 11. HEAL detectors: MDrive's runner replaced by HEAL's own pipeline (Track R3), 2026-10-29
- **Symptom.** Through MDrive's `tools/perception_runner.py`, HEAL AttFuse (OPV2V LiDAR checkpoint) scored AP@0.7
  0.48 on our scenes and 0.48 on OPV2V test. The authors' eval file for the same checkpoint (140.8 × 40 range)
  reports 0.794.
- **Cause 1, found and fixed.** HEAL's `pairwise_t_matrix[i, j]` is the transform i → j
  (`get_pairwise_transformation`). The runner fills it with `x1_to_x2(pose_j, pose_i)`, i.e. j → i, so peer features
  are warped the wrong way. Swapping it gives AP@0.7 0.58 on 300 OPV2V test frames (AP30 0.72 → 0.87).
  - The fix is a local patch of `tools/MDrive/tools/perception_runner.py`; the original is kept as `.orig`, and
    `MDRIVE_PAIRWISE_SHIPPED=1` restores the shipped line.
  - MDrive's live `perception_swap_agent` uses the same call, so its cooperative perception-swap runs as shipped
    are affected too. Worth reporting to the MDrive authors after we confirm it in a live run.
- **Remaining gap, not traced.** Even with the fix, the runner gives boxes about 8 % shorter than ground truth and
  AP@0.7 0.58 against 0.79. Centre error (about 0.2 m) and yaw error (about 3°) are small at every range.
- **Decision.** HEAL detectors run through HEAL's own dataset, model loader and inference code
  (`run_bench_heal.py detect_native`); predictions are scored against our CoAlign ground truth with the RQ1 matcher
  as before.
  - HEAL's `inference.py` reproduces the authors' 0.794 exactly on this machine.
  - `detect_native` with our scoring gives 0.82 on 300 OPV2V test frames, and AttFuse on 400 frames of our scenes
    gives 0.80 (CoAlign w/o BA: 0.77–0.83).
  - The plan's validity rule (OPV2V test AP within 3 points of the published value) is checked per detector on the
    full test set (`results/idc_bench/E5/native/opv2v`).
  - The runner-based outputs are kept in `results/idc_bench/E5/buggy_pairwise/` and not used.
- **Track M consequence.** Live perception swaps use the patched runner; the remaining runner gap is a stated
  limitation until traced.

## 12. Post-G2 S2 scale-up at two speeds, pre-registered 2026-10-30 before any of these scenes was generated
G2 failed (`results/idc_bench/C_tuned`): IDC in 3 of 19 hazard scenes for both S2 variants, 95 % CI [0, 0.32]
against the 30 % bar; A2 difference 1 of 19, CI [0, 3]. Both checks are underpowered, and the tuning round changed
speeds and peer modes at once while the IDC share fell from 37 % (pilot) to 16 %. Agreed with the user: before deciding
the paper's scope, scale S2 up in a way every branch needs, and separate the speed effect. This is a deviation from
the plan's single tuning round, approved by the user on 2026-10-30.
- **Scenes.** Seeds 201–220 for each of four specs, hazard plus benign twin: `s2_crossing`, `s2_crossing_occ_opv2v`
  (tuned speeds, ego and hazard [9, 14] m/s) and `s2_crossing_slow`, `s2_crossing_occ_opv2v_slow` (pilot speeds, ego
  [6, 11], hazard [6, 12]; otherwise the tuned spec, including `cross_far`). 80 hazard scenes and 80 twins.
  Seeds 201+ do not overlap any earlier scene. Nothing else changes.
- **Primary analysis** (valid scenes only; scene bootstrap, 2000 resamples, seed 303):
  1. Share of hazard scenes with IDC, pooled over all S2 scenes generated with the tuned spec or its slow copy
     (C_tuned plus this round), and per speed range.
  2. Speed effect: slow minus tuned share of IDC scenes, with its CI.
  3. A2 on pooled S2 hazard scenes: ego-only minus full-sharing at-fault crashes; "benefit real" if the difference
     is at least 3/19 of the scenes and the CI lower bound is above 0 (the pre-registered rule, scaled to size).
- **How it feeds the scope decision** (no automatic verdict; reported to the user):
  - pooled IDC share ≥ 30 % with A2 passing → the original benchmark framing stays possible;
  - IDC share around 15 % → audit framing (RQ3/RQ4 lead);
  - lower → census and negative-result framing.
- **Storage.** All scene LiDAR is rewritten as binary PCD (`pcd_to_binary.py`): float32 bits verified per file, and
  CoAlign's open3d reader gives identical arrays (max difference 0.0 on a check set).

## 13. Post-G2 execution notes and outcomes, 2026-10-30 to 2026-11-02 (recorded after the results, not pre-registered)
- **Scale-up shortfall.** The thermal guard's `docker pause` of CARLA broke the 60 s client timeout, so 53
  generation attempts failed (most after seed 212). Pass 2 retried; the slow specs end with 14 and 15 valid hazard
  scenes instead of 20. The guard was then changed so that it never freezes a running MDrive/CARLA client.
- **§12 outcome.** Pooled valid S2 hazard scenes: 97; with IDC: 14 (14.4 %, CI 7–22 %). Slow minus tuned speed:
  +4 points (CI −11 to +21). A2 pooled: ego-only 11 vs full 6 crashes, difference 5 (CI 1–10), below the scaled
  threshold of 15.3; 0 crashes in every mode at 6 and 8 m/s² braking. Per the §12 mapping (≈15 %), the
  **audit framing** (RQ3/RQ4 lead) applies.
- **HEAL on our scenes (R3) is not a pipeline bug.** HEAL's pairwise transform equals the pose-derived transform
  (≈1e-14) on our scenes; peer and ego scans align to 0.05–0.14 m when the peer is within 30 m; on OPV2V test the same
  pipeline gives peer-only recall 0.61–0.69 (IoU 0.5). On our scenes it falls to 0.19–0.44 (S0 measure) and to
  0.03–0.06 for idc_bench's sole-source class on S2 hazards, while CoAlign keeps 0.49–0.67. Treated as a real
  generalization gap; the two peer-only definitions are not yet reconciled object by object.
- **Targeted vs random dropout (E6) is uninformative by design here:** 20 of the 31 IDC frames have a single peer,
  so the count-matched random draw removes the same peer. A valid control needs scenes with ≥ 2 peers in range.
- **M1 (MDrive) gate passes.** CoDriving completed MDrive's precrash scenario A (2 egos, score 100, no collisions;
  24 s of game time in 400 s) and started our ported S2 scene (5 egos, peak GPU 7.8 GB). The remaining M1 runs were
  not completed: CARLA plus CoDriving holds the CPU at its 100 °C limit. Fixes needed locally (outside this repo):
  unset `CONDA_DEFAULT_ENV` and `--no-auto-workers-per-gpu` (else multi-planner ports), `LD_LIBRARY_PATH` to the env's
  own CUDA libs (system CUDA 11.8 cublasLt broke torch cu113), MDrive's RPC crash shim preloaded into the Docker CARLA
  (rebuilt for glibc 2.27), and a lazy `pypcd` import. MDrive drives every connected car of our scene with the
  planner; whether peers should be sensing-only is open for M2.
