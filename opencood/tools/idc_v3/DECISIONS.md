# IDC v3: decisions log

Brief: `research/briefs/implementation_v3.md` (revised 2026-11-10). Branch `idc-v3` from `idc-bench` (`403c4b9`).
Every judgement call is recorded here with its date. Pre-registrations are dated before any v3 result is seen.

## 0. Brief revision (2026-11-10, user)
- Occluders are no longer only parked cars. Brief §4.2 step 3 defines seven occluder kinds, including moving
  vehicles and the hidden-follower case (O-HF). Every scripted role has a planned trajectory solved backwards from
  the conflict time.
- §4.4 is a catalogue of 7 families and 18 templates. The 10 core templates are required; the extended templates
  follow if they pass pilot acceptance.
- A connected occluder (the occluder is a connected car, often the sole peer) is allowed, tagged, and reported
  separately.
- The audit gate on existing v2 data was removed: the suite is generated first, and the first audit gate (G2) runs
  on the pilot suite. Phase 0 still runs the natural-prevalence census and agreement with the v2 PDM labels; neither
  gates anything.
- Gates are now G1 (generator pilot and env match), G2 (pilot audit) and G3 (training).

## 1. Planner-free interaction check (2026-11-10, `label_v3.interaction`)
The brief's "ray filter + timing check" is implemented as follows. All choices were fixed before any label was
inspected; parameters are in `v3_config.yaml`.
- **Path conflict (ray filter):** the object's footprint over [t, t + route_horizon_s = 8 s] overlaps the ego's
  footprint over the same future at some pair of times. This uses footprints rather than a heading ray, so it covers
  crossings, merges, cut-ins, stopped vehicles on the route and head-on encroachment with one rule. When the future
  is short, the part that exists is used.
- **Follower rule:** an object behind the ego (in the ego frame, x < 0), within 2.5 m laterally (the same lane) and
  travelling in the same direction (heading difference < 45°) never interacts. Without this rule, car-following
  traffic behind the ego passes PET. The lateral bound was added on 2026-11-10 after the first S2 run. Without it,
  a crossing vehicle 60 m to the side of an ego on a curve (ego heading 149°, crosser 180°, S2 seed0102) was called
  a follower. That was 46 of the 68 v2-IDC object-frames v3 rejected. It is a bug fix with a regression test, not a
  threshold tuned to agreement.
- **Footprint approach:** the minimum footprint distance at equal times within T is at most d_m.
- **PET:** over footprint-overlapping pairs (ego at time i, object at time j), |i − j|·dt ≤ pet_s, with both i and
  j within T. Same-direction pairs are excluded when the object arrives after the ego (car following) or was already
  on the ego's route at t (lead traffic). Lead traffic interacts only through the approach test. This keeps steady
  lead cars out while keeping cut-ins (the object enters the route ahead of the ego) and stopped vehicles (approach).
- **t_int:** the ego's arrival time at the best PET pair, or the time of closest approach. It is the continuous
  criticality used for training weights and the interaction time used for earliness.
- Known limit: a car in the adjacent lane that later moves onto the ego's route can pass the approach test while it
  is still alongside. It is expected to be rare; it will be checked in the census.
- Unit tests: `tests/test_label_v3.py`, which covers the stop-line waiter, follower, steady lead, adjacent lane,
  oncoming lane, stopped vehicle ahead, cut-in, left turn across an oncoming car and the horizon limit.

## 2. Metric definitions (pre-registered 2026-11-10, before any v3 result)
- IoU matching reuses the greedy matches stored in each dump, which are identical to OpenCOOD. Centre-distance
  matching is greedy by descending score, against the nearest unmatched GT centre within 2.0 m.
- **IDC-AP:** follows the KITTI don't-care protocol. Predictions matched to non-IDC GT are removed; unmatched
  predictions are false positives. The GT count is the number of IDC objects.
- **Criticality-weighted AP:** recall is weighted (IDC GT weight w, others 1) and precision counts predictions.
  Predictions matched to connected-car bodies are don't-care, and connected cars are not in the GT weight. Weights
  are w ∈ {10, 50, 100}.
- **Earliness:** for an IDC event (scene, object id), the interaction time is the median over the event's IDC frames
  of (frame time + t_int). Lead = interaction time − first frame of 3 consecutive detections (IoU 0.5 by default),
  or −inf if never detected. "Early" means a lead of at least 2 s.
- **Bootstrap:** resampled by scene, 2,000 reps, seed 303. Kendall τ is computed between the ranking by AP@0.7 and
  each IDC metric, re-ranked on every resample.

## 3. IDC-AP restricted to IDC frames (2026-11-10, before any v3-suite result)
The first implementation counted every unmatched prediction in the whole dataset against the IDC GT. On the v2
`subset_s2` dump (CoAlign w/o BA), that gave IDC-AP 0.003 next to IDC recall 0.88. That version measures only the
global false-positive rate, so IDC-AP is now computed over the frames that contain at least one IDC object, and
the unmatched predictions in those frames are the false positives. The check was a code sanity test on v2 data,
not a v3 result.
Dump frames without labels (the last `min_future_s` of each clip) still count in standard AP. With them, the
v3 AP equals the library AP to 1e-7 on that dump (0.8127 / 0.7622 at IoU 0.5 / 0.7).

## 4. Environment calibration (2026-11-10)
- **Towns:** OPV2V yamls carry no town, so each OPV2V test scenario was matched to the CARLA maps by the share of
  logged CAV positions within 2.5 m of a lane: Town04 ×5, Town05 ×4, Town10HD ×3, and 4 unmatched (Town06/07 or
  Culver City, not in the 0.9.12 image). v3 generates in Town03, Town04, Town05 and Town10HD.
- **LiDAR dropoff:** points per elevation ring show that OPV2V returns about 914 of the 1,016 beams per ring on
  every ring (90 %), while v2 recordings return 70 % (`dropoff_general_rate` 0.3). v2 DECISIONS §3 reported a
  ground-ring return of 0.70 for OPV2V; this measurement does not reproduce it. With `dropoff_general_rate` 0.1
  in Town05, ring counts are 7,307–7,316 per 8 rings (OPV2V Town05 7,300–7,332) and points per frame are 57.6k
  (OPV2V 58.0k), so v3 uses 0.1 (`v3_config.lidar_overrides`). Rate 0.0 gives 64.0k.
- Wall time: 21 frames of 4-agent plain traffic take 31 s (including warm-up), much faster than v2 feared.

## 5. Constructive generator (2026-11-10, Phase 1)
- **Code:** `construct/plan.py` (planning geometry), `construct/build.py` (one scene per call, `opencda` env),
  `construct/accept.py` (accept/reject loop, `coalign` env), `construct/env.py` (v3 LiDAR, background traffic,
  plain scenes), and `templates/<code>.yaml`. The v2 modules (recorder, generate, scenarios) are reused unchanged
  through `env.setup()`.
- **Timing:** as idc_bench. Conflict at T_CONF = 11 s (3 s warm-up + 8 s); recording until 13 s. All scripted
  roles are physics-off planned trajectories (piecewise-linear speed plus smoothstep lateral moves), so timing is
  exact and the ego never reacts.
- **Sight-line test (planning only):** rays from the ego's LiDAR (1.9 m, 0.5 m behind the centre) to 5 points × 2
  heights on V. The test is 2.5-D against planned vehicle boxes (the ray height where it crosses the footprint is
  compared with the box height), plus `World.cast_ray` against static geometry (it exists in 0.9.12).
  Ground-type, vehicle and unlabelled hits do not block.
- **Occluder rule:** a single parked car blocked only 25–38 % of the ego→V rays (Town03, 40 sites). During the
  window both cars move about 25 m, so the sight line sweeps along the street. So:
  - occluders are rows of 1–3 parked (O-PK) or queued (O-ST) cars;
  - scoring uses the window 3.5 → 1.5 s before the conflict, because C1 needs ≥ 1.5 s;
  - the planned blocked share must be ≥ 0.95. At 0.8, V was still seen with ≥ 3 points, and both first test
    scenes were rejected as C3;
  - vehicles must block ≥ 0.4 of the rays, and the map alone ≤ 0.6, so that removing the occluders (C3) makes V
    visible.
- **Peers:**
  - Candidates sit in traffic positions: behind V on its road, following the ego, waiting at the far side of V's
    road or at the ego's opposite approach, and (on straights) ahead in the far lane or ahead in the ego lane.
  - The sole peer needs ≥ 70 % clear rays to V. Other peers need ≤ 15 % clear rays.
  - All peers must be within 68 m of the ego from 3 s to 1 s before the conflict.
  - The same peers are used for every condition of a matched set. C2 adds the next clear-sight candidate.
  - A connected occluder (probability 0.25 per matched set) replaces the separate sole peer.
- **Conditions not applicable:** C3 for X2 (the map is the occluder) and C4 for R1 (a stopped car in the ego's
  lane always interacts). Their matched sets have four conditions.
- **Acceptance** (`accept.py`):
  - Validation must pass (the points-per-frame check is informational).
  - No traffic-manager car may overlap a scripted role.
  - The conflict vehicle's longest run of the target condition within T_CONF − 6 s … T_CONF − 0.5 s must be
    ≥ 15 frames (C3: 10) and must be the longest run. C1 only needs ≥ 15 consecutive frames anywhere.
  - C5 is accepted when V never interacts.
  - The first accepted C1 layout seed (up to 6 tried) is reused for C2–C5, with up to 3 peer draws each.
- **Storage:** recorded scenes are converted to binary PCD (`idc_bench/pcd_to_binary.py`, verified value by
  value) before evaluation. As ASCII they measured 0.56–0.81 GB per scene.
- **Cooling:** CARLA is paused only between scenes, when no client is connected (CPU mean ≥ 97 °C, resume at
  ≤ 88 °C, at most 5 min).
  - The laptop's idle CPU sits at about 96 °C even with CARLA paused, because the system printer daemon
    `cups-browsed` uses about 2 cores (9 h of CPU time on 2026-11-10). This was reported to the user; stopping it
    needs sudo.
- **Late fusion dropped:** HEAL's Late_Fusion checkpoint is a heterogeneous LiDAR/camera model with no published
  LiDAR-only OPV2V AP, so its validity cannot be checked (brief §6). The audit uses 5 cooperative models (CoAlign
  w/o BA, AttFuse, F-Cooper, DiscoNet, CoBEVT) plus ego-only versions.
- **Run counting (2026-11-10):** condition runs bridge interruptions of at most one frame, and the bridged frame is
  not counted. Example (X1 seed 10100): 12 C1 frames, one frame where the ego got ≥ 3 points, then 4 more C1
  frames. Brief §4.2 asks that the IDC condition "holds for at least 1.5 s"; a one-frame LiDAR flicker does not
  end it.

## 6. Template geometry fixes found in planning and test scenes (2026-11-10)
The X1 pilot runs on `construct/`. Template development continues in `construct_dev/` and is merged between
pilot runs, so that a matched set is never built by two code versions.
- **Junction site search:** junction connection lanes each have their own road id, so lanes are matched by the
  waypoint 3 m before the junction (approach) or after it (exit). Before this fix T2 and M1 found no sites.
- **Scoring window 4.0 → 2.25 s before the conflict.** C1 needs ≥ 1.5 s hidden once V is within the 4 s
  interaction horizon. The later window (3.5 → 1.5 s) penalised exactly the moment when V leaves the shadow (T2
  peaked at 0.67).
- **Car shape in the sight test:** cabin over 55 % of the length at full height plus a body at 55 % of the
  height; boxy SUVs (Patrol, Wrangler) use 85 % / 80 %. The plain box test said "fully blocked" while the real
  LiDAR got 5–21 points over hoods and trunks.
- **Map occluders (O-GE)** are planned at ≥ 0.85, because building geometry is exact and has no gaps.
- **In-lane positions:** a car directly in front of or behind an equally wide occluder shows its near flank, so
  the real LiDAR sees it: T2 at a planned 0.8 still gave C3. The fix uses normal in-lane positions:
  - T2: V rides 0.5–0.7 m towards the outer edge of its lane and O 0.3 m towards the centre line, both back to the
    lane centre ≥ 1 s before the junction. V is a small car (Mini, Micra, A2, C3, Leon, Prius) tailgating 4–8 m
    behind the SUV.
  - L2: V rides 0.4–0.6 m towards the far edge and O 0.3 m towards the ego.
  - P1: V is parked 0.3–0.5 m tighter to the curb and the row 0.2 m out.
- **Cut-ins:** an SUV next to the ego cannot hide a car right in front of it (planned share ≤ 0.5), so the
  occluder rides on the ego→V sight line.
  - L1: O's lead over the ego is V's lead × (O's lane offset / V's lane offset), and its speed keeps that ratio
    while the ego closes in.
  - L2: O tails V by 1.5–3 m in V's lane.
  - V cuts in 14–22 m ahead at 4–6 m/s below the ego speed. That keeps the PET within the bound and the ego still
    closes in afterwards.
- **Peers:**
  - Added candidates: a car behind V in the neighbouring lane, a car moving towards the junction on the far side
    of V's road, and cars waiting at the junction's other approaches.
  - Far-side lanes flow towards the junction, so a peer waiting there is placed with `previous()`. The X1 pilot
    code used `next()`, which can put that peer a few metres inside the junction. Affected X1 scenes are listed
    in the G1 report and regenerated after the merge.
  - A C2 layout with no second clear-sight peer position is final (n/a for that matched set) instead of being
    retried.
  - The comm-range check starts 4.5 s before the conflict, because C0 stretches (no peer in range) cut C1 runs
    short.
- **Background yielding:** every 0.25 s, a traffic-manager car whose straight-line extrapolation over the next
  2 s comes within 7 m of a scripted car's planned path brakes to a stop and stays. Scripted cars cannot react,
  and X1 seed 10203 had a clean 22-frame C1 run but was rejected because a TM car hit a scripted car after the
  conflict. The yielded ids are in the metadata.
- **Acceptance per condition (2026-11-10, replaces "the target is the longest run"):**
  - C1, C2 and C4: the target condition holds for ≥ 15 frames. For C2 and C4, V never has a C1 stretch of ≥ 5
    frames. The ego seeing V after the occluded stretch is expected and does not count against the scene.
  - C3: C3 is the longest condition run, ≥ 10 frames, with no C1 stretch of ≥ 5 frames.
  - C5: V never interacts.
  - Trigger: X1 set 2's C2 had 16 C2 frames but was rejected because the later C3 run was longer.
- **X1 v0 archived:** the first X1 pilot (sets 1–2, 5 accepted scenes) was built before the fixes above. It is
  kept in `data/idc_v3/archive_x1_v0` with its log (`results/idc_v3/P1/gen_x1_v0`) as G1 acceptance evidence
  and is not part of the suite. All templates, X1 included, are regenerated with one merged code version.
- **Cut-in / pull-out timing (2026-11-10):** for L1, L2 and P1 the conflict time T_CONF is when the ego reaches V's
  entry point, so V enters the ego lane at T_CONF − gap / ego speed. Centring the lane change on T_CONF put the
  ego's arrival after the end of the recording (L1 test: all C4, no interaction).
- **Roof rays (2026-11-10):** the sight test also samples V at 95 % of its height. In a T1 test the LiDAR (1.9 m)
  put 3–5 points on V's roof over a queue of 1.85 m SUVs (planned 0.97 blocked with targets ≤ 1.2 m). Under τ = 3
  that already means "the ego sees V".

## 7. Earliness counts from the start of the IDC event (2026-11-10, before any suite result)
The audit dry run on the 9 template test scenes found that the first definition counted stable detections from any
earlier frame. Ego-only CoAlign had IDC recall 0.04 but 89 % "early" events, because V was often detected while
still visible far away and then lost behind the occluder. Earliness now searches for the first stable detection
at or after the event's first IDC frame. This is a definition fix found in testing; no suite result has been
seen. The test scenes are not part of the suite.

## 8. Pilot generation and audit run (2026-11-11 to 2026-11-15)
- **Resume skips logged attempts:** an attempt (template, set, condition, layout seed, variant try) that is already
  in `attempts.csv` as reject, nolayout, n/a or nopeer is not rerun. Building is deterministic given the seed and
  draw, so a rerun reproduces the same rejection (seen on restart: X1 set 1 C3 and M1 set 1 C3 rejected again with
  identical runs). Accepted scenes were already skipped.
- **Deterministic retries limit C3 and C4:** the variant tries of one matched set reuse the C1 layout, so a map
  geometry that leaks a C1 stretch into C3, or a timing shift that keeps the PET hit in C4, fails all three tries.
  Gaps in the suite: M1 C3 0/5, T1 C2 0/3 and C4 0/3, T2 C4 1/5, L2 C3 1/3, X3 C3 and C4 1/3. Fix for the full
  splits: let C3 and C4 tries also vary the occluder shift and the V timing offset.
- **Suite size:** 176 accepted scenes (47 C1) instead of about 250. Five templates hit the layout-try limit on some
  matched sets (no accepted C1 in 6 layouts), so those sets are missing as a whole.
- **Laptop sleep:** the system suspended during the DiscoNet run (2026-11-12 16:49), and the CUDA process never
  resumed. The audit is run under `systemd-inhibit --what=sleep:idle:handle-lid-switch`.
- **Bootstrap speed (no change to values):** a resample is a vector of scene multiplicities; AP inputs are sorted
  once per model and metric, and each resample is a weighted cumulative sum. On the dry run it matched the old
  resample-and-concatenate code to 4e-7 (`voc_ap`'s precision envelope is now `np.maximum.accumulate`). The old
  code needed more than 3 h for the 8-model table without finishing.
- **Model-side environment check:** CoAlign w/o BA has AP@0.7 0.786 on the 8 plain v3 scenes, against 0.915 on
  OPV2V test. That misses the brief's 5-point target. The traffic statistics match (G1 report), so the gap is in
  the scenes themselves (CARLA 0.9.12, towns, hidden-car share). All conditions share this environment, so
  within-suite contrasts are unaffected. Absolute AP values are not comparable to published OPV2V numbers.
