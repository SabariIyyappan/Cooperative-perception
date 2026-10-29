# IDC gate: decisions log

Judgement calls made while implementing `implementation.md` (Phases 1 and 2). Newest at the bottom of each section.

## 0. Pre-registration (written 2026-10-24, before any IDC result was inspected)

**Primary setting.** Every headline number uses this setting. Every other setting is a robustness check and cannot
replace it after the fact.

| Key | Value |
|---|---|
| visibility label | LiDAR points in box, tau = 3 |
| horizon (GT evaluation) | 3.0 s |
| TTC threshold (safety-critical) | 1.5 s |
| box inflation (GT checks) | 0.5 m |
| prediction given to the planner | constant velocity |
| planner | PDM-Closed re-implementation (`planner_pdm.py`, `planner: pdm`) |
| CAVs | peer CAV states known over V2X, so CAV objects are never IDC (`cav_states_known: true`) |
| virtual stop lines | on |
| detection score threshold / IoU | 0.2 / 0.5 and 0.7 (as S0 / visrecall) |
| CIs | 95 % bootstrap, resampling the 16 test scenarios, 2000 reps |

**Gate thresholds.** Copied from implementation.md Section 9, with these operational definitions fixed in advance:

- **H1 existence.** Count both (frame, object) instances and **events**: maximal runs of consecutive frames with the
  same (scenario, object id) labelled IDC. Go needs at least a few hundred instances **and** at least 30 events on
  test, with IDC under 15 % of sole_source instances. Below 100 instances = pivot; near zero after relaxing thresholds
  = kill.
- **H2.** AUROC of the best heuristic for IDC among sole_source objects. Below 0.95 (CI upper bound) = go; 0.95 or
  above = pivot (redundancy/fragility framing).
- **H3.** Share of the total positive CNS held by the top 5 % of shared objects (sole + multi) ranked by CNS. Over
  50 % = go. **Null check:** the same curve for ego_visible objects. H3 is only claimed if the shared-object
  concentration clearly exceeds the ego-visible one.
- **H4.** Slope = (metric at sigma 0 − metric at sigma 0.8) / 0.8, fusion_BA and fusion_noBA. Go if
  IDC-Recall slope ≥ 2 × AP slope **and** ≥ 2 × all-object-recall slope at IoU 0.7. The slope ratio gets a
  scenario bootstrap CI. If the CI crosses 2, report it as "direction and size", not as a pass.
- **E5 stability.** Jaccard of the IDC instance sets between the primary setting and each single-knob variant
  (horizon 2/4 s, TTC 1.0/2.0 s, inflation 0.3/0.8 m, oracle prediction). Above 0.6 = go, 0.4–0.6 = stable core only,
  below 0.4 = kill.
- **Planner sanity.** Full-scene GT at-fault collision rate is low (under 2 % of frames), and the ego-only rate is
  higher, with the scenario-bootstrap CI of the difference excluding 0.

## 1. Data

- Only `OPV2V/test` is on disk. Train/validate are not on the gqk/opv2v HF mirror (it holds only train parts
  05–13, no validate). Both OPV2V Google Drive folders (OpenCOOD docs and the OPV2V site) return 404. The only
  remaining official source is the UCLA Box share, which needs a browser. **Phase 1 runs on test only until the user
  provides train/validate.** The planner uses published PDM-Closed parameters with **no tuning on our data**, so the
  doc's "tune on 20 train frames" step is not needed. The remaining value of train/validate is more IDC events for
  E1–E5.
- dt = 0.1 s per timestamp key (keys step by 2), verified: finite-difference speed / yaml speed has median 0.998
  (p5–p95 0.976–1.012) over 33k object samples, and 0.996 for the ego. **yaml speeds are km/h.**
- Some yaml files hold numpy-scalar tags, so the scene builder uses the full YAML loader (C version), as the library
  does.
- `ego_speed` can be slightly negative (about −0.1) when stopped. It is clipped at 0.
- The object universe is the union of all CAVs' `vehicles` lists (first CAV wins, as `compute_visibility.py`), plus
  each CAV's own body from `true_ego_pos` when no peer lists it. The ego's own body is excluded.
- Agents per frame = CAVs within `comm_range` 70 m of the ego by clean `lidar_pose`, which is the dataset rule at
  noise 0. Checked against S0 (visrecall) `cav_id_list` in tests.
- Frames with less than `horizon_s` of future in the scenario are dropped and counted in `meta`.

## 2. Planner (PDM-Closed re-implementation)

Source of the parameters: `tuplan_garage/planning/script/config/simulation/planner/pdm_closed_planner.yaml` and
`pdm_scorer.py`, `batch_idm_policy.py`, `pdm_generator.py`, `pdm_emergency_brake.py`, `pdm_comfort_metrics.py`
(read 2026-10-24). Kept as published: IDM fractions 0.2–1.0 of the speed limit, min gap 1.0 m, headway 1.5 s,
accel 1.5, decel 3.0, exponent 10, 4 s proposals at 0.1 s, score = no-at-fault-collision × (5 progress + 5 TTC +
2 comfort) / 12, TTC projections at 0/0.3/0.6/0.9 s, nuPlan collision typing (stopped ego / stopped track / rear /
front bumper / lateral), comfort bounds, progress normalised by the best proposal, emergency brake (≤ 2 s to
collision, ego ≤ 5 m/s).

Deviations forced by having no map or nuPlan devkit:

1. **Centerline** = the ego's logged box-centre path (geometry only; speed is chosen by the planner). It is
   extended straight along the last heading when shorter than max speed × 4 s + 10 m. `beyond_logged_path` flags
   plans that reach the extension.
2. **No lateral offsets** (PDM uses ±1 m). With no drivable-area map they could not be rejected when off-road.
3. **No drivable-area or driving-direction metrics.** These multipliers are 1. The lateral-collision at-fault rule
   (which needs "ego in multiple lanes") therefore never fires; lateral collisions are not at fault.
4. **Speed limit** = max logged ego speed in the scenario (the CARLA autopilot drives at the posted limit), floored
   at 8.33 m/s. PDM uses the lane's limit, or 15 m/s as fallback.
5. **TTC agent rule.** nuPlan counts agents *ahead* (< 30°), or *not behind* (≤ 150°) when the ego is in an
   intersection. Without a map we cannot tell intersections, so **every frame is treated as an intersection**
   (`ttc_rule: not_behind`). This keeps crossing traffic, which is where occluded peer-only objects matter.
   `ttc_rule: ahead` is the ablation.
6. **Traffic control.** OPV2V has no signal states. If the logged ego stops (< 0.5 m/s) within 4 s and no actor is
   within 12 m ahead (< 30°) at that moment, a **virtual stop line** is placed at the logged front bumper and used
   like PDM's red-light token (leading agent only, never a collision). This is conservative: it can also absorb a
   yield to an unseen crossing car, which hides IDC rather than creating it. The count of affected frames is
   reported, and `virtual_stop_lines: false` is the ablation.
7. **Leading-agent gap** is measured along the path (closest box corner's arc length − ego front), not as a polygon
   distance.
8. **Emergency brake** decelerates at −4.05 m/s² to a stop along the path. PDM's P-controller trajectory only makes
   sense through nuPlan's LQR tracker.
9. Plans are executed exactly (no tracker or bicycle model), with comfort from finite differences instead of
   Savitzky–Golay filtering. Speed is clipped at ≥ 0.
10. **IDM-only cross-check** = same generator with the 1.0 fraction only and no scoring (`planner: idm`), so it lives
    in `planner_pdm.py` rather than a separate file.

## 3. Labels

- **GT evaluation** uses ground-truth futures of every actor seen in t..t+K, including objects nobody saw at t.
  Boxes are inflated by `box_inflation_m` for both collision and TTC.
- **GT TTC** (for safety-critical): the ego is projected along its heading at its current speed by 0..3 s, against the
  object's **logged** position at the same future time (nuPlan's TTC construction, with ground truth as the
  observation), using the same at-fault filters (ego moving, object not behind, not already in a non-at-fault
  collision). Stored per object, capped at 3 s, so the TTC sweep needs no relabelling.
- **GT cost** = 1 − PDM score on ground truth, with progress normalised by a free-road IDM run (fraction 1.0) over the
  same horizon. Used for CNS, value of cooperation and Shapley.
- **Plan-changing:** decision class flips (mean acceleration over the first 1 s: below −2 brake, below 0 slow, else
  proceed) or mean L2 over the horizon above 1.0 m.
- **Removal** for CNS and plan change is done for every known non-BSM object (ego-visible ones too, for the H3 null).
  A peer CAV's own body is known via V2X, so it is not removed.
- **Multi-source objects:** removing one source never removes the object in Level A, so CNS per single source is 0.
  `cns` stores removal of the object entirely (all sources), which is what redundant-critical uses.
- **Shapley** is computed over peers only (≤ 4), with v(C) = −GT cost(plan with ego + C). Per-object Shapley is not
  computed; per-object attribution is the single-removal CNS.
- **Failed frames** (full-scene plan has an at-fault GT collision) are excluded from IDC and redundant-critical,
  and counted.

## 4. Heuristics (E2)

- `dist`, `inv_ttc` (ego constant velocity along its yaw), `inv_ttc_path` (ego at constant speed along its reference
  path, the strongest kinematic baseline), and `rtl` = |v_rel| / d². The RTL formula follows the description in
  implementation.md and has **not** been checked against the RTL paper. Verify before citing.

## 5. Changes after the gate (v2 brief, 2026-10-24)

- **Agent bodies** (`exclude_agent_bodies: true`). Connected cars' own bodies are never labelled objects and never
  count in recall classes (E1 counts, E6 "all"). They stay in the planner scene as obstacles whose state arrives over
  V2X. The ego's body was already excluded from the scene. IDC labels are unchanged by this flag; only counts and
  recall denominators change. `analyze_visrecall.py` received the matching fix for the ego body (commit de07ffc).
