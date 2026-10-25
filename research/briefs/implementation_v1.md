# Implementation Plan: Irreplaceable Decision-Critical (IDC) Evidence in Cooperative Perception

Working title: **Who Needs Whom? Irreplaceable Decision-Critical Evidence in Cooperative Driving**
Proposal doc: https://claude.ai/artifact/BszWTJfAvyNdyEA3dmJBxY
Previous result (RQ1 dashboard): https://claude.ai/artifact/TTp7AdnT8yeVwFS5USHof8
Repo: this one (CoAlign fork of OpenCOOD). Base branch: `rq1-visibility-eval`. Work on a new branch `idc-gate`.

This file is the brief for Claude Code. It contains no code. It says what to build, where it goes in this repo,
which existing pieces to reuse, which experiments to run in which order, and what result decides go or no-go.

---

## 0. Read this first (rules for the implementer)

1. **Do not modify library code** under `opencood/` outside the new tool folder. RQ1 kept the library untouched so
   the CoAlign baseline reproduction still holds; keep it that way. Change behaviour with wrappers and subclasses,
   the way `rq1_utils.seed_dataset_per_index` already does.
2. **Reuse RQ1 artefacts**. `compute_visibility.py` output (`visibility_opv2v_test.pkl`) and the per-frame match
   dumps from `run_rq1_sweep.py` (`<results>/<mode>/noise_<std>/frames.pkl`) are inputs to this project.
   Check they exist under `../results/rq1/` before recomputing anything.
3. **The gate comes before everything.** Phases 1 and 2 (Sections 6 and 7) need no GPU and no new model. Do not start
   later phases until the gate report (Section 9) is written and the user has read it.
4. **Hardware budget**: one NVIDIA RTX 2070 Super (8 GB VRAM), 32 GB RAM, 1 TB disk, i7-10875H (16 threads),
   Ubuntu 24.04. Inference with existing PointPillar checkpoints at batch size 1 is fine. Training new fusion models is
   possible but slow (plan on 1 to 3 days per model at reduced batch size); do it only in Phase 4 and only if the gate
   passes.
5. **Determinism**: every random choice (pose noise, dropout, point shuffling, bootstrap) is seeded, using the RQ1
   per-index seeding scheme (base seed 303).
6. **Verify every path and field name before relying on it.** Names below come from reading the code on
   `rq1-visibility-eval`; if something differs, follow the code and note the difference in the report.
7. When a design choice here is ambiguous, pick the simpler option, record it in `DECISIONS.md` in the tool folder,
   and keep going. Stop and ask the user only for choices that would invalidate the gate.

---

## 1. Hypotheses being tested

The core claim: a small set of evidence that **only one collaborator can see**, and that **changes the ego's plan
safely**, carries most of cooperation's safety value. Aggregate AP neither measures nor protects it.

| ID | Hypothesis | Tested in | Supported if |
|---|---|---|---|
| H1 Existence | IDC objects exist in OPV2V in usable numbers | Phase 1 | Several hundred IDC (object, frame) instances across splits; roughly 1 to 15% of peer-only objects |
| H2 Not a heuristic | IDC is not just "close and fast" (TTC / distance / RTL) | Phase 1 | TTC-style ranking misses a meaningful share of IDC objects (precision at k clearly below 1, AUROC well below 0.95) |
| H3 Concentration | IDC carries a disproportionate share of cooperation's safety value | Phase 1 | Under 5% of shared objects account for over 50% of safety-critical plan changes |
| H4 Hidden by AP | IDC-Recall degrades faster than AP under pose noise | Phase 2 | IDC-Recall slope at least 2x the AP slope between noise 0 and 0.8 |
| H5 Ranking flip | AP and IDC-Recall rank CP methods differently | Phase 4 | Kendall tau between rankings well below 1, at least one swap |
| H6 Fragility | Losing the sole source is catastrophic; random dropout is not | Phase 3 | Targeted sole-source dropout costs far more IDC-Recall than random dropout at the same rate |

RQ1 already gives a hint for H4: CoAlign peer-only recall fell 0.761 to 0.583 (minus 23%) while AP70 fell 0.913 to 0.841
(minus 8%). IDC is a subset of peer-only, so the open question is whether the subset that matters for driving is even
more fragile.

---

## 2. Definitions the code must implement exactly

All quantities are per frame, with the ego as OPV2V defines it (first CAV in the scenario, as in RQ1).

**Agents in a frame.** The ego plus peers within the communication range from the config (`comm_range`, usually
70 m). Match the dataset's own filtering in `intermediate_fusion_dataset.py` so the agent set is identical to what
the model sees. RQ1 stores the actual list as `cav_id_list` in the dumps; for label-only phases, recompute it with the
same distance rule from the clean lidar poses.

**Visibility.** Reuse RQ1: agent k sees object o if k's own LiDAR has at least tau points inside o's box (tau = 3
default; also report tau = 1 and 10). Ray-cast labels from `compute_visibility.py` are the robustness check.

**Source set** S(o) = peers (not the ego) that see o. Ego-visible flag E(o).

**Object classes.**

| Class | Rule |
|---|---|
| ego_visible | E(o) true |
| unavailable | E(o) false and S(o) empty |
| sole_source | E(o) false and size of S(o) is 1 |
| multi_source | E(o) false and size of S(o) is 2 or more |

Connected vehicles (`is_cav` true in the visibility pickle) are excluded from IDC by default, because their state
arrives over V2X anyway. Keep a flag to include them, and report both.

**Planner scene.** A set of objects with current pose, extent, velocity, and a predicted trajectory over horizon H.
The "full cooperative scene" includes every object that is ego_visible, sole_source or multi_source.

**Counterfactual removal (Level A, oracle perception).** Removing source s's evidence of o deletes o from the scene
if and only if S(o) is exactly {s} and E(o) is false. Removing a whole source s deletes every object whose only
source is s.

**Counterfactual removal (Level B, detector in the loop).** Delete o's points from s's LiDAR before fusion, run the
CP model, and use its detections as the scene. Section 8 describes the masking.

**Decision impact for object o.** Run the planner twice: with the full cooperative scene and with o removed.
- Plan-changing: the chosen decision class differs, or the trajectory differs beyond a threshold
  (L2 on positions over the horizon above 1.0 m, tune and report).
- Safety-critical: the plan made **without** o, evaluated against **ground-truth future motion of all objects**, has a
  collision or a minimum TTC below 1.5 s with o, while the plan made **with** o does not.

**IDC instance** = (frame, o) where o is sole_source and safety-critical.
Also record "redundant-critical" (multi_source and safety-critical under removal of all its sources) and
"cooperative-irrelevant" (sole_source or multi_source, no plan change).

**Cooperative Necessity Score.** CNS(o, s) = planner cost of the plan made without s's evidence of o, evaluated
on ground truth, minus the cost of the plan made with it. Cost and evaluation on ground truth are defined in Section 5.

**Source Shapley.** For each frame, the value of a coalition of peers C is the negative ground-truth cost of the plan
made with ego plus C. The exact Shapley value over at most 4 peers needs at most 16 planner runs per frame. Report it
per peer and per object.

**IDC-Recall** of a CP model = fraction of IDC instances matched by a prediction at IoU 0.5 and 0.7, using the
existing greedy matcher `rq1_utils.match_with_ids` and the same score threshold as RQ1.

---

## 3. System architecture

The pipeline has two levels. Level A runs entirely on ground truth plus visibility and produces the labels. Level B
puts real CP models in the loop and produces the audit.

| Stage | Input | Output | GPU | Reuses |
|---|---|---|---|---|
| 1. Visibility | OPV2V yaml + pcd per agent | per (frame, object, agent) point count and ray-free fraction | No | `compute_visibility.py` unchanged |
| 2. Scene builder | OPV2V yaml for frames t-1, t, t+1..t+H | per frame: ego state, ego reference path, objects with ids, extents, poses, velocities, GT future trajectories | No | yaml loading and pose helpers in `opencood/utils/transformation_utils.py` |
| 3. Classes and source sets | stages 1 and 2, agent set per frame | per object class, S(o), E(o) | No | `classify` and `visible_set` logic from `analyze_rq1.py` |
| 4. Planner | scene | chosen decision, trajectory, cost, GT safety evaluation | No | new |
| 5. Counterfactual labeler (Level A) | stages 3 and 4 | per (frame, object): plan-changing, safety-critical, CNS; per frame: Shapley over peers | No | new |
| 6. Heuristic baselines | stage 2 | TTC, distance, RTL-style score per object | No | new |
| 7. IDC audit from RQ1 dumps | stage 5 labels + RQ1 `frames.pkl` | IDC-Recall vs noise per mode | No | RQ1 dumps |
| 8. Point-mask wrapper (Level B) | dataset + (agent, object box) list | dataset whose `retrieve_base_data` drops chosen points | Yes (inference) | wrapper pattern of `seed_dataset_per_index` |
| 9. Impairment wrappers | dataset | latency, packet loss, agent dropout, targeted sole-source dropout | Yes | `add_noise_data_dict` for pose noise already exists |
| 10. Analysis and figures | all of the above | CSVs, figures, gate report | No | bootstrap code in `analyze_rq1.py` |

**Where things go.** One new folder, next to RQ1:

| Path | Role |
|---|---|
| `opencood/tools/idc/README.md` | how to reproduce, written last |
| `opencood/tools/idc/DECISIONS.md` | every judgement call made while implementing |
| `opencood/tools/idc/idc_config.yaml` | all thresholds in one place (Section 10) |
| `opencood/tools/idc/scene_builder.py` | stage 2 |
| `opencood/tools/idc/planner_rule.py` | stage 4 |
| `opencood/tools/idc/label_idc.py` | stages 3 and 5, writes the label pickle |
| `opencood/tools/idc/heuristics.py` | stage 6 |
| `opencood/tools/idc/audit_from_rq1.py` | stage 7 |
| `opencood/tools/idc/idc_dataset_wrappers.py` | stages 8 and 9 |
| `opencood/tools/idc/run_idc_sweep.py` | Level B inference sweeps, same dump format as `run_rq1_sweep.py` |
| `opencood/tools/idc/analyze_idc.py` | stage 10 tables |
| `opencood/tools/idc/plot_idc.py` | stage 10 figures |
| `opencood/tools/idc/tests/` | unit tests listed in Section 11 |
| `../results/idc/` | all outputs, outside the repo like RQ1 |

**Label file format.** One pickle per split with a `meta` block (config hash, git commit, thresholds, planner version)
and a `frames` dict keyed by (scenario, timestamp) like the RQ1 visibility pickle. Each frame stores the agent list,
ego state, planner outcome for the full scene and the ego-only scene, and per object: class, S(o), E(o), is_cav,
plan_changing, safety_critical, CNS per source, heuristic scores, and Shapley values. Also write a flat CSV with one row
per (frame, object) for quick analysis.

---

## 4. Scene builder details

1. **Time step.** OPV2V stores one frame per timestamp key; consecutive keys step by 2 and the logging rate is
   commonly given as 10 Hz. Verify dt from the data (ego displacement and speed field) before fixing it in the config.
2. **Object state at t.** Pose and extent from the yaml `vehicles` entry, transformed to the ego frame as RQ1 does.
   Velocity: finite difference of positions between t-1 and t for the same object id; fall back to the yaml `speed`
   field with heading if t-1 is missing. Record which source was used.
3. **Ground-truth futures.** Positions of the same object id at t+1..t+H. If an object leaves the logged set before H,
   keep the partial future and mark it; evaluation uses only available steps.
4. **Prediction given to the planner.** Constant velocity from the state at t (realistic). Ground-truth futures are
   used only to evaluate safety, never as planner input, except in an "oracle prediction" ablation.
5. **Ego reference path.** The ego's own logged positions from t to t+H' (H' longer than H, for example 6 s) give the
   path geometry. Only the geometry is used. The planner chooses the speed along it, because the logged speed came
   from CARLA's autopilot, which already reacted to every object.
6. **Horizon.** H = 3.0 s default (report 2.0 and 4.0). Drop frames without enough future for H' and say how many.
7. **Splits.** Level A needs no model, so label train, validate and test (more scenarios, tighter statistics). The audit
   against models uses test only, because RQ1 dumps exist for test.
8. **Optional multiplier.** For label statistics only, each CAV in turn can be treated as ego. Keep it off by default
   and report it separately, since models are evaluated with the default ego.

---

## 5. Rule-based planner (planner v1)

Goal: simple, deterministic, fast enough for thousands of frames times 16 Shapley coalitions on a CPU, and easy to
defend. Longitudinal decisions along a fixed path, in the style of IDM and the PDM-Closed family.

1. **Candidate speed profiles** along the reference path: a small fixed set, for example constant acceleration of
   +1, 0, -1, -2, -4 and -6 m/s squared from the ego's current speed, clipped at 0 and at a speed limit. Store the set in
   the config.
2. **Decision classes** for "decision flip": proceed (acceleration at least 0), slow (between 0 and -2), brake
   (below -2). Report flips at this level and at the profile level.
3. **Collision check** of each candidate against every object's constant-velocity prediction, using oriented
   bounding boxes inflated by 0.5 m, at each step of H. Also compute minimum TTC.
4. **Cost** = weighted sum of collision (very large), TTC margin violation, distance progressed (reward), and
   comfort (deceleration magnitude). Choose the minimum-cost profile. Weights live in the config; tune once on 20
   hand-inspected frames from the train split, then freeze for every experiment.
5. **Ground-truth evaluation** of a chosen plan: roll it out against ground-truth futures of all objects (not the
   predictions). Record collision (yes or no, with which object), minimum TTC, and the ground-truth cost.
6. **Sanity metrics** to report before any label is trusted:
   - Collision rate of full-scene plans evaluated on ground truth. It should be low; frames where even the full scene
     plan collides are planner failures, flagged and excluded from IDC (count them).
   - Collision rate of ego-only-scene plans. The gap between the two is the oracle "value of cooperation".
   - Fraction of frames where the decision class is brake, to check the planner is not trivially always braking or
     never braking.
7. **Planner v2 (later)**: a learned planner. Not needed for the gate. When added, report label agreement between
   planners (Cohen's kappa) and restrict claims to labels both planners agree on.

---

## 6. Phase 1: label-only gate (no GPU). Target: first 3 to 4 days

Run in this order. Each experiment writes a CSV and one figure to `../results/idc/phase1/`.

**E0. Environment and reproduction check (half a day).**
Activate the existing conda environment, run the RQ1 analysis on the existing dumps, and confirm the RQ1 README
numbers (for example CoAlign AP70 0.913 at noise 0). If the RQ1 results folder is missing, run
`compute_visibility.py` on train, validate and test, which needs no GPU, and the CoAlign sweep on test only.

**E1. IDC existence (H1).**
Build scenes, run Level A labeling on all splits. Report per split and per scenario: number of frames, objects per
class, sole_source count, plan-changing count, safety-critical count, IDC count, redundant-critical count, and the
planner sanity metrics. Report at tau = 1, 3, 10 and with ray-cast labels.

**E2. Heuristic overlap (H2).**
Score every sole_source object with: inverse TTC to the ego path, BEV distance to the ego, and an RTL-style kinematic
weight (relative speed over distance squared, following the RTL paper). For each score, compute AUROC and precision
at k (k equal to the number of IDC instances) for predicting IDC. Also report how many IDC objects each heuristic
ranks outside its top k. A heuristic with AUROC near 1 means IDC adds little beyond kinematics.

**E3. Concentration (H3).**
For each frame, compute the ground-truth cost gap between the ego-only-scene plan and the full-scene plan (the oracle
value of cooperation). Attribute it to objects by single removal and to peers by Shapley. Plot a Lorenz-style curve:
share of shared objects (sorted by CNS) against share of total safety value. Report the share of value held by the top
1%, 5% and 10% of objects, and by IDC objects.

**E4. Source attribution (preview of RQ2).**
Shapley mass per peer type and per distance band; IDC count against number of agents in the frame. Descriptive only
at this stage.

**E5. Label stability.**
Recompute IDC under: horizon 2, 3 and 4 s; TTC threshold 1.0, 1.5 and 2.0 s; box inflation 0.3, 0.5 and 0.8 m;
constant-velocity versus oracle prediction. Report the Jaccard overlap of the IDC sets. Unstable labels are a kill
signal (Section 9).

---

## 7. Phase 2: audit using existing RQ1 dumps (no new inference). Target: days 4 to 6

**E6. IDC-Recall versus pose noise (H4).**
Join the Phase 1 test-split labels with the RQ1 dumps for `ego_only`, `fusion_noBA` and `fusion_BA` at noise
0, 0.1, 0.2, 0.4 and 0.8. For each mode and noise level, report at IoU 0.5 and 0.7: AP, overall recall, peer-only
recall (as in RQ1), sole_source recall, IDC-Recall, redundant-critical recall. Use 95% bootstrap intervals resampled by
scenario (16 test scenarios), like RQ1. The headline figure overlays AP and IDC-Recall against noise for each mode.

Watch-out: RQ1 dumps contain only objects inside the GT range mask and the agents actually used. Join on
(scenario, timestamp, object id) and drop IDC instances absent from the dump's `gt_ids`, reporting how many.

**E7. Closed-loop-free safety proxy.**
For each RQ1 dump, rebuild the planner scene from the model's detections (matched detections take the ground-truth
id and velocity of their match; unmatched detections are static obstacles), plan, and evaluate on ground truth. Report
the ground-truth collision rate of detection-driven plans per mode and noise. This links detection loss on IDC objects
to driving outcome without a simulator, and is the first evidence for the ranking-flip story.

---

## 8. Phase 3: Level B counterfactuals and impairments (GPU). Only after the gate passes

**Point-mask wrapper.** Subclass the dataset the same way `seed_dataset_per_index` does and override
`retrieve_base_data` (in `opv2v_basedataset.py`). After the library loads each agent's `lidar_np` (in that agent's lidar
frame), delete the points inside the chosen object's box, inflated by 0.2 m, for the chosen agents only. Convert the
box from world to the agent's lidar frame using clean poses, exactly as `compute_visibility.py` does. The rest of the
pipeline, including pose noise, runs unchanged.

**E8. Mask validation.**
(a) Masking o in its sole source should drop the model's recall on o to about the ego-only level. (b) An
equal-volume mask on an empty region elsewhere in the same agent's cloud should leave all other detections
essentially unchanged; report the change in AP. (c) Masking o in the ego cloud for an ego-visible object should
behave like a classic occlusion.

**E9. Level B labels.**
On test frames that contain at least one sole_source object, run CoAlign with and without each sole-source object's
points masked, rebuild the scene from detections, plan, and record plan change and ground-truth safety. Report
agreement between Level A and Level B labels. High agreement lets the paper use cheap Level A labels at scale.

**E10. Impairments (H6).** For CoAlign and fusion without alignment:
- Pose noise: already done in Phase 2.
- Agent dropout, random: drop each peer with probability p in 0.1, 0.3, 0.5 (seeded per frame).
- Agent dropout, targeted: drop the sole source of each IDC object, matched to the same number of dropped agents as the
  random condition.
- Packet loss: drop a random fraction of each peer's voxels or feature cells (check which level is easiest to hook
  without editing library code) at 10, 30 and 50%.
- Latency: replace each peer's data with its data from k frames earlier (k = 1, 2, 3, 5, using dt from Section 4),
  keeping the ego at t. Implement by loading the peer's earlier timestamp inside the wrapper.
- Bandwidth: optional here; the voxel-pooling compression from the user's earlier lab work is a natural fit later.
Report IDC-Recall versus AP slopes for each impairment.

---

## 9. Gate report and decision rules

After Phases 1 and 2, write `../results/idc/GATE_REPORT.md`: a one-paragraph verdict, then one table per experiment
E1 to E7, the headline figures, and the counts of excluded frames. Give the user that file before starting Phase 3.

| Check | Go | Pivot | Kill |
|---|---|---|---|
| H1 existence | At least a few hundred IDC instances, under 15% of sole_source | Under 100 in OPV2V: move labels to V2XSet and to CARLA pre-crash scenarios (V2Xverse or MDrive) | Near zero everywhere after relaxing thresholds |
| Planner sanity | Full-scene collision rate low, ego-only rate clearly higher | Retune once on train split | Full-scene plans collide as often as ego-only plans |
| H2 not a heuristic | Best heuristic AUROC clearly below 0.95 | AUROC near 0.95: reframe around redundancy and fragility (H6), which kinematics cannot express | Heuristic matches IDC and redundancy adds nothing |
| H3 concentration | Top 5% of objects hold over 50% of value | Weaker concentration: lead with H4 instead | Value spread evenly |
| H4 hidden by AP | IDC-Recall slope at least 2x AP slope | Slope similar but IDC level clearly lower: lead with level gap | IDC-Recall tracks AP closely |
| E5 stability | IDC Jaccard above 0.6 across settings | 0.4 to 0.6: report stable core only | Below 0.4 |

Two or more Kill rows means this is a workshop or IV/ITSC analysis, not the CVPR paper. Stop and report.

---

## 10. Configuration (one file, `idc_config.yaml`)

All values below are starting points; record the final ones in the gate report.

| Key | Default | Notes |
|---|---|---|
| dt | verify from data | expected 0.1 s |
| horizon_s | 3.0 | sweep 2.0, 4.0 |
| path_horizon_s | 6.0 | reference path length |
| vis_tau | 3 | sweep 1, 10 |
| vis_label | lidar | alternative: raycast |
| comm_range | from model config | must match the dataset |
| exclude_cavs | true | report both |
| accel_set | +1, 0, -1, -2, -4, -6 | m/s squared |
| box_inflation_m | 0.5 | sweep 0.3, 0.8 |
| ttc_threshold_s | 1.5 | sweep 1.0, 2.0 |
| traj_change_l2_m | 1.0 | plan-changing threshold |
| mask_inflation_m | 0.2 | Level B point mask |
| bootstrap_reps | 2000 | resample by scenario |
| seed | 303 | as in RQ1 |

---

## 11. Tests (write before running the big jobs)

1. Scene builder: velocities from finite differences match the yaml speed within tolerance on 20 random objects.
2. Planner: synthetic scenes with a stopped car on the path (must choose brake), an empty road (must choose proceed),
   and a car crossing far ahead (must not brake hard).
3. Counterfactual: a synthetic sole-source object in the path produces safety_critical true; a duplicate seen by two
   peers produces safety_critical false under single-source removal and true under removal of both.
4. Shapley: values sum to the full-coalition value minus the empty-coalition value (efficiency), and a peer that sees
   nothing gets zero.
5. Point mask: on one real frame, masked object has zero points left in that agent's cloud; point count of every other
   object is unchanged.
6. Join with RQ1 dumps: for one frame, recomputed recall of all objects equals the RQ1 analyzer's recall.

---

## 12. Compute and runtime estimates (RTX 2070 Super, 8 GB)

| Job | Device | Rough cost |
|---|---|---|
| Visibility labels, all splits | CPU, 8 workers | hours (RQ1 code already parallel) |
| Level A labels with Shapley, all splits | CPU | hours; parallelize by scenario |
| Phase 2 audit from dumps | CPU | minutes |
| Level B masking on test, CoAlign | GPU, batch 1 | about one RQ1 sweep per masked condition; restrict to frames with sole_source objects |
| Impairment sweeps | GPU | one RQ1-sized sweep per setting; run overnight |
| Training a new fusion model | GPU | 1 to 3 days each at small batch; Phase 4 only |

If VRAM runs out at inference: keep batch size 1, call the CUDA cache release each frame as RQ1 does, and lower
`max_cav` only for smoke tests.

---

## 13. Phase 4 (after the gate): broaden for the paper

1. **More CP methods for H5.** Configs already in this repo under `opencood/hypes_yaml/opv2v/lidar_only_with_noise/`:
   late fusion (single model), early fusion, F-Cooper, Self-Att (AttFuse), V2VNet, V2X-ViT, DiscoNet, CoAlign. First check
   whether pretrained OPV2V checkpoints are available from CoAlign, HEAL or OpenCOOD releases; train only what is
   missing, smallest first. Run `run_idc_sweep.py` on each and compute the ranking correlation.
2. **Second planner** (Section 5, item 7).
3. **Datasets with pedestrians and RSUs.** V2XSet (adds infrastructure agents; a base dataset already exists in this
   repo), DAIR-V2X (real, vehicle plus infrastructure; supported in this repo), V2X-Real or V2XPnP if time allows.
4. **Closed loop.** V2Xverse (CARLA, cooperative perception plus planning) or MDrive (pre-crash scenarios). Needed by the
   ICCV resubmission at the latest.
5. **Method (RQ5).** First the two cheap variants: detection loss reweighted by IDC labels, and oracle IDC-first
   transmission under a bandwidth cap as an upper bound. Build a learned necessity predictor only if the oracle helps.

---

## 14. Deliverables checklist

- [ ] Branch `idc-gate` with `opencood/tools/idc/` and passing tests
- [ ] `DECISIONS.md` filled in during implementation
- [ ] Label pickles and flat CSVs for train, validate and test
- [ ] Phase 1 tables and figures (E1 to E5)
- [ ] Phase 2 tables and figures (E6, E7)
- [ ] `GATE_REPORT.md` with the go, pivot or kill verdict per row of Section 9
- [ ] Tool README with exact reproduce commands
- [ ] Only after user sign-off: Phase 3 and 4

Timeline anchor: CVPR 2027 paper registration Nov 10 and submission Nov 16, 2026 (AoE). The gate report should be ready
by about Oct 31 so there is time to decide.

---

## 15. Resources and links

Verify each link once before citing it in the paper.

| Resource | Use | Link |
|---|---|---|
| CoAlign (this repo's upstream) | code, checkpoints, configs | https://github.com/yifanlu0227/CoAlign ; paper https://arxiv.org/abs/2211.07214 |
| OpenCOOD | dataset format, data intro | https://github.com/DerrickXuNu/OpenCOOD ; docs https://opencood.readthedocs.io |
| HEAL | possible pretrained baselines | https://github.com/yifanlu0227/HEAL |
| OPV2V | main dataset | https://mobility-lab.seas.ucla.edu/opv2v/ |
| V2X-ViT / V2XSet | baseline and RSU dataset | https://github.com/DerrickXuNu/v2x-vit |
| Where2comm | communication-efficient baseline | https://github.com/MediaBrain-SJTU/Where2comm |
| V2Xverse (CoDriving) | closed-loop platform | https://github.com/CollaborativePerception/V2Xverse |
| MDrive | closed-loop benchmark, motivation | https://arxiv.org/abs/2605.10904 |
| What's Hidden Matters | closest single-agent prior work (PKL on occluded agents) | https://arxiv.org/pdf/2607.00283 |
| RTL occlusion-risk paper | kinematic heuristic baseline for E2 | https://arxiv.org/pdf/2602.23051 |
| PKL planner-centric metrics | planning-aware metric background | https://github.com/nv-tlabs/planning-centric-metrics |
| PDM-Closed | rule-based planner reference for Section 5 | https://github.com/autonomousvision/tuplan_garage |
| Shapley credit in multi-agent settings | attribution background | https://arxiv.org/abs/2106.00285 |
| RQ1 dashboard | previous results | https://claude.ai/artifact/TTp7AdnT8yeVwFS5USHof8 |
| Research proposal | full RQs, venue plan, reviewer defenses | https://claude.ai/artifact/BszWTJfAvyNdyEA3dmJBxY |
