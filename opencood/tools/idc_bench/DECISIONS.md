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
