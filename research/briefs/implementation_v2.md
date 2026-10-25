# Implementation Plan v2: Who Needs Whom? A Decision-Critical Benchmark for Cooperative Perception

Status: supersedes v1 (the OPV2V-only IDC gate). v1 stays in git history; its code in `opencood/tools/idc/` is reused.
Proposal doc: https://claude.ai/artifact/BszWTJfAvyNdyEA3dmJBxY
RQ1 dashboard (needs the ego-body correction, Section 0): https://claude.ai/artifact/TTp7AdnT8yeVwFS5USHof8
Repo: this one (CoAlign fork of OpenCOOD). Branch: continue on `idc-gate`, then branch `idc-bench` from it.

This file is the brief for Claude Code. It contains no code. It says what to build, where it goes, what to reuse,
which experiments to run in which order, and which result decides go, pivot or stop.

---

## 0. Where we are and why the plan changed

The v1 gate (`../results/idc/GATE_REPORT.md`) found, on OPV2V test:

- Only 2 decision-critical objects that a single peer alone could see, among 2,165 sole-source objects in 1,690
  frames. All 13 threshold variants gave 0 to 4.
- The cause is structural: sole-source objects sit at a median of 77 m from the ego (10th percentile 48 m), so they
  almost never matter for a 2 to 4 s plan.
- Plans from the ego's own view and from the full cooperative scene had the same ground-truth at-fault rate
  (3.7% vs 3.7%). Cooperation lowered the ground-truth cost in 4 of 1,627 frames.
- Robust result kept: sole-source recall falls 3.3 to 6.7 times faster than AP under pose noise (CI lower bound 2.6 or
  more).
- Correction kept: about 40% of RQ1's "peer-only" objects were the ego's own body. Fix the RQ1 tables and dashboard
  (Section 13, task T0).

Conclusion: the hypothesis is untested, not refuted. OPV2V does not contain the situations cooperation exists for.
New plan: **build a benchmark of those situations, label automatically which shared information is necessary and from
whom, and score existing cooperative perception (CP) models on decision-level metrics alongside AP.**

---

## 1. The proposal in short

**Problem.** CP models are ranked by AP over every object in a large area. AP counts a parked car 120 m away the same
as a hidden car cutting in 10 m ahead. Existing datasets (OPV2V, V2XSet, DAIR-V2X) contain almost no moments where a
peer's information changes the ego's safe decision, so no current benchmark measures the thing cooperation is for.

**Contribution (what is new).**
1. **A scenario benchmark** of occlusion-driven conflicts, generated in CARLA from NHTSA pre-crash typologies, saved in
   **OPV2V format with OPV2V's sensor setup**, so any OpenCOOD-family model runs on it zero-shot.
2. **Automatic necessity labels per object and per agent**, produced by a counterfactual planner test (v1 labeler),
   not hand-picked. Each object gets: who sees it, whether it is irreplaceable, whether losing it makes the plan
   unsafe, and each agent's Shapley share of safety value.
3. **Decision-level metrics**: IDC-Recall, detection earliness, decision agreement, detection-driven safety,
   false-alarm rate on benign twins, and robustness slopes under V2X impairments.
4. **A census of existing datasets** with the same labeler, showing how little decision-critical cooperative content
   they contain.
5. **An audit** of existing CP architectures showing whether AP ranking and decision-level ranking agree.

**How it differs from neighbours.**

| Work | What it has | What it lacks that we add |
|---|---|---|
| DeepAccident (AAAI 2024) | CARLA, 4 vehicles + 1 infrastructure, 12 NHTSA intersection accident types, vehicles and pedestrians, accident prediction metric | No per-object/per-agent necessity labels; not OPV2V format; no audit of CP fusion under impairments |
| MDrive (2026) | 225 closed-loop pre-crash scenarios, shows perception gains do not always improve planning | Closed-loop systems only; no per-object necessity; a plain CP model cannot be scored |
| CarlaNCAP (Dec 2025) | 3 EuroNCAP occluded-VRU scenarios, 12 roadside units, collision-avoidance rate | 3 scenarios, camera-focused, no necessity labels, no CP architecture audit |
| SimBEV2X (2026) | Large randomized CARLA V2X generator, extra detection metrics | Randomized edge cases, not staged occlusion conflicts; no necessity labels |
| What's Hidden Matters (2026) | Planning-critical occluded agents via PKL, single vehicle | No collaborators, no source attribution |
| RTL occlusion-risk paper (2026) | Kinematic occlusion-risk metric vs V2X penetration | Hand-tuned formula, no planner counterfactual, no learned CP models |

---

## 2. Research questions

| RQ | Question | Hypothesis | Experiment |
|---|---|---|---|
| RQ0 Census | How much decision-critical cooperative content do existing V2X datasets contain? | Very little: under 1% of sole-source objects are decision-critical in OPV2V, V2XSet, DAIR-V2X | E1 |
| RQ1 Concentration | In conflict scenes, how much of cooperation's safety value sits in irreplaceable decision-critical (IDC) evidence, and does a kinematic heuristic find the same objects? | Most value sits in a few IDC objects; TTC or distance rules miss a meaningful share | E4 |
| RQ2 Attribution | Which agents supply IDC evidence, and how much does redundancy protect it? | Value concentrates on few agents (often cross-traffic vehicles or an RSU); extra agents give fast diminishing returns | E4 |
| RQ3 Metric alignment | Do AP and decision-level metrics rank CP models the same way? | No: at least one ranking swap, low Kendall tau | E5 |
| RQ4 Fragility | Under pose noise, latency, packet loss and agent dropout, do decision-level metrics fall faster than AP? | Yes, and losing the sole source is catastrophic while random dropout is not | E6 |
| RQ5 Preservation (later paper) | Can a model learn to protect IDC evidence under a bandwidth budget? | Oracle IDC-first transmission recovers most lost safety; a learned predictor recovers part | E8 |

RQ0, RQ1, RQ3 and RQ4 make the benchmark paper. RQ5 is the follow-up method paper.

---

## 3. System architecture

Four subsystems. Everything new lives under `opencood/tools/idc_bench/`. The v1 tool folder `opencood/tools/idc/`
stays and is imported, not copied. Library code under `opencood/` stays unchanged, as in RQ1 and v1.

| Subsystem | Job | Runs on | Reuses |
|---|---|---|---|
| A. Scenario generator | Stage conflict scenes in CARLA with several connected agents and record them in OPV2V format plus a scenario metadata file | CARLA + GPU | OpenCDA data dumping (the tool that produced OPV2V), CARLA Python API; optionally CARLA ScenarioRunner behaviours |
| B. Labeler | Visibility, source sets, counterfactual planner test, Shapley, heuristics | CPU | v1: `compute_visibility.py`, `scene_builder`, planner, `label_idc.py`, heuristics |
| C. Evaluation harness | Run any OpenCOOD model on the benchmark (with impairments) and compute every metric | GPU for inference, CPU for metrics | `run_rq1_sweep.py` dump format, `rq1_utils.match_with_ids`, v1 `audit_from_rq1.py` |
| D. Dataset adapters | Convert other datasets' frames to the labeler's scene format for the census | CPU | existing OpenCOOD base datasets for V2XSet and DAIR-V2X in this repo |

Data flow: generator writes scenes → labeler writes labels → harness runs models and writes dumps → analysis joins
dumps and labels → tables and figures.

**Planned files** (names are suggestions; record final names in `DECISIONS.md`):

| Path | Role |
|---|---|
| `opencood/tools/idc_bench/README.md` | reproduce instructions, written last |
| `opencood/tools/idc_bench/DECISIONS.md` | every judgement call |
| `opencood/tools/idc_bench/bench_config.yaml` | all thresholds and generator ranges (Section 10) |
| `opencood/tools/idc_bench/scenarios/` | one scenario definition per type (parameters, roles, triggers) as data files |
| `opencood/tools/idc_bench/generate.py` | drives CARLA/OpenCDA, writes OPV2V-format scenes |
| `opencood/tools/idc_bench/validate_scenes.py` | format, physics and realism checks (Section 6) |
| `opencood/tools/idc_bench/census.py` | RQ0 over existing datasets |
| `opencood/tools/idc_bench/adapters/` | V2XSet, DAIR-V2X, DeepAccident scene adapters |
| `opencood/tools/idc_bench/run_bench.py` | model inference over the benchmark with impairments; same dump format as RQ1 |
| `opencood/tools/idc_bench/impairments.py` | dataset wrappers for latency, packet loss, dropout, targeted dropout |
| `opencood/tools/idc_bench/metrics.py` | Section 7 metrics |
| `opencood/tools/idc_bench/analyze_bench.py`, `plot_bench.py` | tables and figures |
| `opencood/tools/idc_bench/tests/` | Section 11 |
| `../data/idc_bench/` | generated scenes (outside the repo) |
| `../results/idc_bench/` | labels, dumps, tables, figures |

---

## 4. Scenario design (subsystem A)

### 4.1 Scenario types (version 1: vehicles only)

Pretrained OPV2V models detect vehicles only, and OpenCOOD's loaders read only the `vehicles` key. So version 1 stages
**vehicle hazards only**. That lets every existing checkpoint run zero-shot. Pedestrians and cyclists are version 2
(Section 4.6).

Map each type to the NHTSA pre-crash scenario typology (verify the category names against the report in Section 15).

| ID | Scenario | Occluder | Typology family | Who can see the hazard |
|---|---|---|---|---|
| S1 | Unprotected left turn: ego turns left, an oncoming car is hidden behind an oncoming truck or bus | Large oncoming vehicle | Left turn across path, opposite direction | A peer behind the truck or on the cross street |
| S2 | Straight crossing path at an unsignalized intersection: a car approaches from a side street hidden by a building or parked truck | Building corner, parked truck | Straight crossing paths | A peer on the side street or on the far approach |
| S3 | Red-light runner: ego enters on green, a cross-traffic car runs the red behind stopped queue vehicles | Queue of stopped vehicles | Running red light | A peer in the cross-street queue |
| S4 | Pull-out from a driveway or parking row hidden by parked vehicles | Parked vehicles | Backing or pulling out into traffic | A peer driving in the opposite direction |
| S5 | Cut-in from a hidden lane: ego follows a truck, a car in the next lane hidden by the truck changes lanes into the gap | Lead truck | Changing lanes, same direction | A peer behind in the adjacent lane |
| S6 | Stopped vehicle around a bend or behind a lead truck that swerves away ("reveal") | Lead truck, curve | Lead vehicle stopped | A peer ahead or in the oncoming lane |
| S7 | Merge at an on-ramp with the ramp hidden by a barrier or vegetation | Static geometry | Merging | A peer on the ramp |

Aim for 5 to 7 types in version 1. Implement S1, S2 and S5 first. They are the easiest to stage with CARLA's built-in maps
and cover intersection, crossing and highway cases.

### 4.2 Roles in each scene

- **Ego**: a connected car following a fixed route through the conflict zone.
- **Hazard actor**: the vehicle that creates the conflict.
- **Occluder**: a vehicle or static geometry that hides the hazard from the ego.
- **Peers**: 1 to 4 other connected cars placed by **sampling realistic traffic positions** (following traffic,
  oncoming traffic, cross-street queues), not by hand-placing them where they see the hazard. Whether a peer sees the
  hazard is decided later by the labeler. Optionally one roadside unit (RSU) as a separate condition (Section 4.6).
- **Background traffic**: CARLA traffic manager, density sampled per scene.

### 4.3 Randomised parameters (per scene)

Every scene draws, seeded, from ranges in `bench_config.yaml`: map and junction, ego speed, hazard speed, hazard start
time offset (sets how critical the conflict is), occluder type and gap, number of peers (1 to 4), peer placement mode,
background density, weather or time of day only if LiDAR is unaffected (keep fixed in version 1).

Because timing is sampled, a share of scenes end up **non-critical** (the hazard passes safely, or the ego would have
stopped anyway). The labeler, not the generator, decides which scenes contain IDC objects. Report the share.

### 4.4 Benign twins and normal traffic

- **Benign twin**: same seed and layout with the hazard actor removed or made harmless (stops at the line, stays
  parked). Used to measure false alarms and over-braking.
- **Normal traffic control**: OPV2V test frames, already labelled in v1.

### 4.5 Recording

- **Sensor setup identical to OPV2V** for every connected agent: same LiDAR model, channels, range, rotation rate,
  mount height, and the same camera set if cameras are kept. Read the exact values from OpenCDA's data-dumping
  configuration and the OPV2V release, never from memory.
- **Format identical to OPV2V**: scenario folder → one folder per agent → per timestamp a yaml (poses, `vehicles` with
  location, angle, extent, speed, ids) and a pcd. The first agent folder is the ego, as OPV2V's loader assumes.
- **Extra metadata** in a per-scenario file the OpenCOOD loader ignores: scenario type, all sampled parameters, role
  ids (ego, hazard, occluders, peers), conflict time (first time the hazard would enter the ego's path at constant
  speed), seed, CARLA and OpenCDA versions.
- **Window**: from about 8 s before the conflict time to 2 s after, at OPV2V's frame rate (verify; v1 measured it).
- **Disk**: drop cameras in version 1 unless a camera model is audited. Estimate size from a pilot before scaling.

### 4.6 Version 2 extensions (after the benchmark paper's core is done)

- Pedestrians and cyclists (S8 child behind a parked truck, S9 cyclist hidden at a right turn): needs a loader key for
  pedestrians and multi-class models, which means training on this hardware. Plan only if time allows.
- RSU condition: the same scenes with one roadside LiDAR at the junction, to answer "vehicle peers or infrastructure:
  who is irreplaceable?" V2XSet's loader already supports infrastructure agents; reuse its conventions.

### 4.7 Anti-bias protocol (answers "you built the result in")

1. Scenario types come from the NHTSA typology, with the mapping table in the paper.
2. Peers are placed by sampling traffic positions, not to see the hazard.
3. Criticality comes from sampled timing; the labeler decides which objects are IDC.
4. Benign twins are reported for every type.
5. Results are always shown next to OPV2V normal traffic and the census (RQ0).
6. The paper states plainly that this is a targeted stress test, like a crash test, and reports how rare these events
   are in the census datasets.
7. External check: DeepAccident scenes go through the same labeler (E7) to show the pattern holds on data we did not
   generate.

---

## 5. Labeler (subsystem B): reuse v1, with four changes

Reuse v1 definitions (visibility at tau = 3 LiDAR points, source sets, classes, counterfactual removal, plan-changing,
safety-critical, CNS, Shapley, heuristics). Changes:

1. **Ego-body fix**: exclude the ego's own body and every connected agent's body from ground truth before labelling
   and before any recall computation. This is the RQ1 bug.
2. **Planner path through junctions**: the v1 planner controls speed along the logged path. In generated scenes the
   ego's route is known from the metadata, so use the planned route (including the turn in S1) as the path. Keep
   speed-only control; it is enough for these conflicts and keeps labels explainable.
3. **Conflict-time anchoring**: label every frame in the window and also report results per "time to conflict" bin
   (for example 4 to 3 s, 3 to 2 s, 2 to 1 s before), which earliness needs.
4. **Two planners before publication**: the v1 rule-based planner (PDM-Closed style) plus one independent planner
   (a simpler IDM-only variant already exists from v1; a learned planner is better if one runs on this hardware).
   Report label agreement and make claims on agreed labels.

---

## 6. Scene validation (run before labelling anything at scale)

| Check | Pass condition |
|---|---|
| Loader | Every scene loads through this repo's OPV2V dataset class with the CoAlign test config, no errors |
| Geometry | Visibility labels from LiDAR counts and from ray casting agree about as well as on OPV2V (v1 measured about 90%) |
| Domain gap | CoAlign zero-shot AP on benign twins is within about 5 to 10 points of its OPV2V test AP. A much bigger drop means the sensor setup or format is wrong; fix before going on |
| Conflict happens | In hazard scenes, the hazard actually reaches the ego's path within the window, verified from logged trajectories |
| Physics | No spawn overlaps, no vehicles through each other, no teleports (speed jumps) |
| Criticality spread | Hazard scenes produce a spread of minimum TTC values, not all near zero |

---

## 7. Metrics (subsystem C)

All metrics are computed per model, per scenario type, per impairment level, with 95% bootstrap intervals resampled
by scene.

| Metric | Definition |
|---|---|
| AP@0.5, AP@0.7 | standard OpenCOOD evaluation, same range as OPV2V |
| Recall by class | ego-visible, sole-source, multi-source, as in v1 |
| IDC-Recall@IoU | share of IDC object-frames matched by a detection (greedy matcher from RQ1) |
| Earliness | per IDC object: seconds between first stable detection (matched in 3 consecutive frames) and the conflict time; report median and the share detected at least 2 s before |
| Decision agreement | share of frames where a planner fed the model's detections picks the same decision class as one fed oracle perception |
| Detection-driven safety | ground-truth at-fault collision rate and minimum-TTC violations of plans built from the model's detections (v1 E7 procedure) |
| False-alarm rate | share of benign-twin frames where detection-driven plans brake hard (below -4 m/s squared) but the oracle plan does not |
| Robustness slope | change in each metric per unit of impairment, and its ratio to the AP slope |
| Ranking agreement | Kendall tau between model rankings by AP and by each decision-level metric |

The **benchmark score** for a leaderboard is a short, fixed list: AP@0.7, IDC-Recall@0.7, earliness at 2 s,
detection-driven safety, false-alarm rate. Do not merge them into one number in version 1.

---

## 8. Experiments in order, with gates

Each experiment writes CSVs and figures to `../results/idc_bench/E<n>/` and a short entry in `PROGRESS.md`.

**T0. Housekeeping (half a day).** Re-run RQ1 analysis with the ego-body fix; write corrected tables to
`../results/rq1_fixed/`. Commit the v1 gate code and report on `idc-gate`.

**E1. Census of existing datasets (RQ0), CPU only, about 3 days.**
Run the v1 labeler on OPV2V test (done; reuse), V2XSet test, DAIR-V2X cooperative validation, and, if access works,
DeepAccident (adapter needed). Per dataset report: frames, sole-source objects, their distance distribution, IDC count,
oracle value of cooperation (ego-only vs full-scene ground-truth at-fault rate and cost). This table is the paper's
motivation figure. Note: V2XSet adds an infrastructure agent; DAIR-V2X is real data with one vehicle and one roadside
unit, so check how its loader orders agents.

**E2. Toolchain pilot, about 1 week (includes setup).**
Install CARLA and OpenCDA versions that OpenCDA supports (its docs list CARLA 0.9.11 and 0.9.12; verify, and expect to
need an older Python in a separate conda env or a Docker image on Ubuntu 24.04). Record 3 plain-traffic scenes with
OpenCDA's data dumping and run every Section 6 check, especially loader and domain gap. If the domain-gap check fails,
fix the sensor setup before any scenario work.

**E3. Pilot scenarios and first gate, about 1 week.**
Implement S1, S2, S5. Generate about 20 hazard scenes plus 20 benign twins per type. Validate, label, and run CoAlign
zero-shot.

Gate G1 (all must hold to scale up):

| Check | Go | Pivot | Stop |
|---|---|---|---|
| IDC exists | At least 30% of hazard scenes contain at least one IDC object | 10 to 30%: tune timing ranges and peer placement once | Under 10% after tuning |
| Oracle value of cooperation | Full-scene plans have a clearly lower ground-truth at-fault rate than ego-only plans in hazard scenes | Small gap: check planner on these scenes | No gap |
| Domain gap | Section 6 passes | Fix sensors or format | Cannot match OPV2V setup |
| Signal | CoAlign IDC-Recall clearly differs from its AP or from its sole-source recall | Similar: lean on earliness and safety metrics | All metrics move together |

**E4. Full generation and labels (RQ1, RQ2), 2 to 3 weeks of mostly unattended runs.**
Scale to 5 to 7 types, about 60 to 100 hazard scenes per type plus benign twins. Hold out at least one scenario type
and one map entirely for a later training split. Report concentration (Lorenz curve of safety value over objects),
heuristic overlap (AUROC and precision at k of TTC, distance, RTL-style scores against IDC), and Shapley attribution
by agent type and placement.

**E5. Audit of CP models (RQ3), about 2 weeks.**
Run every available model zero-shot (Section 9) with `run_bench.py`. Compute all Section 7 metrics and the
rank-correlation table. Headline figure: a bump chart of model rankings by AP versus by IDC-Recall, earliness and
detection-driven safety.

**E6. Impairments (RQ4), about 1 week of GPU time.**
For the 3 to 4 most interesting models: pose noise (σ = 0, 0.1, 0.2, 0.4, 0.8, as RQ1), latency (peer data from 1, 2,
3, 5 frames earlier), packet loss (10, 30, 50% of a peer's voxels or features, whichever can be hooked without editing
the library), random agent dropout (p = 0.1, 0.3, 0.5), and targeted dropout of each IDC object's sole source,
matched in count to random dropout. Report slopes and slope ratios against AP.

**E7. External check on data we did not generate.**
If DeepAccident is accessible, run the labeler on it (from E1) and evaluate any model that can read it through the
adapter. Even label-level agreement (IDC exists there, concentration looks similar) answers the bias critique.

**E8. Preservation baselines (RQ5, optional for the benchmark paper).**
Two cheap variants only: oracle IDC-first transmission under a bandwidth cap (upper bound), and detection loss
reweighted by IDC labels on the held-out training split. A learned necessity predictor is the follow-up paper.

---

## 9. Models to audit

Configs already exist under `opencood/hypes_yaml/opv2v/lidar_only_with_noise/`: late fusion (single model),
early fusion, F-Cooper, Self-Att (AttFuse), V2VNet, V2VNet robust, V2X-ViT, DiscoNet, CoAlign, plus the existing
CoAlign checkpoint (`opv2v_coalign_woba_withnoise_*`). Also consider Where2comm from its own repo if its OPV2V weights
load.

1. First look for released OPV2V checkpoints (CoAlign, HEAL, OpenCOOD, V2X-ViT releases). Use those.
2. Train only what is missing, smallest first, on the RTX 2070 Super: batch size 1 to 2, mixed precision if the code
   allows, about 1 to 3 days per model. Record training time and final OPV2V AP; a model whose OPV2V AP is far below
   the published value is excluded from the ranking.
3. At least 5 models are needed for a meaningful rank correlation; 7 to 9 is better.

---

## 10. Configuration (`bench_config.yaml`)

| Key | Default | Notes |
|---|---|---|
| seed | 303 | as RQ1 and v1 |
| vis_tau | 3 | report 1 and 10 |
| horizon_s | 3.0 | report 2 and 4 |
| ttc_threshold_s | 1.5 | report 1.0 and 2.0 |
| box_inflation_m | 0.5 | report 0.3 and 0.8 |
| hard_brake_mps2 | -4.0 | false-alarm rule |
| earliness_persist_frames | 3 | stable detection rule |
| window_before_conflict_s | 8 | recording window |
| window_after_conflict_s | 2 | recording window |
| peers_range | 1 to 4 | per scene |
| ego_speed_range, hazard_speed_range, start_offset_range | per scenario type | in `scenarios/` |
| background_density_range | per map | traffic manager |
| exclude_agent_bodies | true | ego-body fix |
| comm_range | from model config | must match the loader |

---

## 11. Tests

1. Generated scene loads through the OPV2V dataset class and yields the same ground-truth ids as its yaml.
2. Benign twin and hazard scene share every actor and pose except the hazard actor's behaviour.
3. Conflict time in the metadata matches the first frame where the hazard's box enters the ego's route corridor.
4. Ego-body fix: no agent body appears in ground truth used for recall or labels.
5. Earliness: a synthetic detection sequence with a one-frame flicker is not counted as stable.
6. Decision agreement equals 1 when the model's detections are the ground truth.
7. Targeted dropout removes exactly the sole source of each IDC object and nothing else.
8. Keep all v1 tests passing.

---

## 12. Compute, disk and time budget

Hardware: RTX 2070 Super (8 GB), 32 GB RAM, 1 TB disk, i7-10875H.

| Job | Estimate (verify with the pilot) |
|---|---|
| CARLA recording with 3 to 5 LiDAR agents | slow but workable; run synchronous mode overnight. Measure frames per minute in E2 |
| Disk | measure per-scene size in E2; with cameras dropped, several hundred scenes should fit, but check before E4 |
| Labelling with Shapley | CPU, hours |
| Zero-shot inference per model | similar to one RQ1 sweep per model and impairment level |
| Training a missing model | 1 to 3 days each |

Calendar anchor (verify deadlines): ICCV 2027 submission is typically early March; NeurIPS 2027 Datasets and
Benchmarks is typically around May and suits this paper well; IEEE IV 2027 is typically around early February for a
shorter census-plus-pilot version.

| Milestone | Target |
|---|---|
| T0, E1 census | early November 2026 |
| E2 toolchain, E3 pilot, gate G1 | late November 2026 |
| E4 full generation | December 2026 |
| E5 audit, E6 impairments | January 2027 |
| Writing, E7, E8 | February 2027 |

---

## 13. Risks and fallbacks

| Risk | Fallback |
|---|---|
| CARLA/OpenCDA versions do not run on Ubuntu 24.04 | Docker image with the supported CARLA version; or record with plain CARLA plus a small OPV2V-format writer |
| Domain gap: OPV2V models fail on generated scenes | Match sensor and format exactly; if still large, also report results after brief fine-tuning on the held-out training split |
| Too few IDC objects even in staged scenes | Tighten timing ranges, add peer placement modes on cross streets; if still rare, that itself is a finding about where cooperation helps |
| Fewer than 5 auditable models | Train the cheapest missing ones first (late fusion, F-Cooper, AttFuse) |
| A competing benchmark appears | Check arXiv weekly; our differentiator is per-object, per-agent necessity labels in OPV2V format plus the census |
| Labels depend on the planner | Two planners, agreement reported, claims on agreed labels only |

---

## 14. Deliverables checklist

- [ ] T0: corrected RQ1 tables; v1 code and gate report committed
- [ ] E1: census table across OPV2V, V2XSet, DAIR-V2X (and DeepAccident if accessible)
- [ ] E2: working generation toolchain with Section 6 checks passing
- [ ] E3: pilot scenes for S1, S2, S5 and the G1 gate report (`../results/idc_bench/GATE_G1.md`); stop here for the user's sign-off
- [ ] E4: full benchmark, labels, RQ1/RQ2 tables and figures
- [ ] E5: model audit and ranking figure
- [ ] E6: impairment curves
- [ ] E7, E8 as time allows
- [ ] README with reproduce commands; `DECISIONS.md` complete

---

## 15. Resources

Verify each link before citing it.

| Resource | Use | Link |
|---|---|---|
| OPV2V | format and sensor setup to match | https://mobility-lab.seas.ucla.edu/opv2v/ ; https://arxiv.org/abs/2109.07644 |
| OpenCDA | the generator OPV2V used; supported CARLA versions; data dumping | https://github.com/ucla-mobility/OpenCDA ; docs https://opencda-documentation.readthedocs.io |
| CARLA | simulator | https://carla.org ; https://github.com/carla-simulator/carla |
| CARLA ScenarioRunner | reusable conflict behaviours and triggers | https://github.com/carla-simulator/scenario_runner |
| OpenCOOD data format | loader expectations | https://opencood.readthedocs.io/en/latest/md_files/data_intro.html |
| NHTSA pre-crash scenario typology | grounding the scenario types | search "Pre-Crash Scenario Typology for Crash Avoidance Research", NHTSA report DOT HS 810 767 (verify) |
| DeepAccident | closest dataset; census and external check | https://ojs.aaai.org/index.php/AAAI/article/view/28370 |
| MDrive | closed-loop neighbour, motivation | https://arxiv.org/abs/2605.10904 |
| CarlaNCAP | occluded-VRU infrastructure neighbour | https://arxiv.org/abs/2512.11551 |
| SimBEV2X | randomized V2X generator neighbour | https://www.alphaxiv.org/abs/2607.23910 |
| What's Hidden Matters | single-agent planning-critical occlusion | https://arxiv.org/abs/2607.00283 |
| RTL occlusion-risk paper | kinematic baseline | https://arxiv.org/abs/2602.23051 |
| PKL planner-centric metrics | planning-aware metric background | https://github.com/nv-tlabs/planning-centric-metrics |
| PDM-Closed | planner reference used in v1 | https://github.com/autonomousvision/tuplan_garage |
| CoAlign, HEAL, OpenCOOD, V2X-ViT, Where2comm | models and checkpoints | https://github.com/yifanlu0227/CoAlign ; https://github.com/yifanlu0227/HEAL ; https://github.com/DerrickXuNu/OpenCOOD ; https://github.com/DerrickXuNu/v2x-vit ; https://github.com/MediaBrain-SJTU/Where2comm |
| V1 gate report | what was already learned | `../results/idc/GATE_REPORT.md` |
