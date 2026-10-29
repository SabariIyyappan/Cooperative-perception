# S2 report: IDC benchmark, gate G1 (brief v2: E1 census, E2 toolchain, E3 pilot)

Date: 2026-10-25 · Brief: `research/briefs/implementation_v2.md` · Plan: `research/plans/PLAN_S2_upto_G1.md` · Branch `idc-bench` · Decisions log: `CoAlign/opencood/tools/idc_bench/DECISIONS.md`

## Verdict: **pivot (tune once), per type**

| Check (brief §8, G1) | Result | Row |
|---|---|---|
| IDC exists (≥ 30 % of hazard scenes) | **S2 crossing 7/19 = 37 % [16, 58]**, all 31 IDC instances are the staged hazard. S1 left turn 0/20; S5 cut-in 0/19. Pooled 7/58 = 12 %. | S2 go; S1/S5 pivot (tune once) |
| Oracle value of cooperation | At-fault rate of full-scene vs ego-only plans per frame: S2 5.8 % vs 6.5 % (reduction +0.7 points [+0.1, +1.4]); S1 +0.1; S5 0.0 | Small gap: pivot (check planner/timing on these scenes) |
| Domain gap | Plain traffic: CoAlign w/o BA AP@0.7 **0.873 vs 0.915** on OPV2V (ego-only 0.714 vs 0.743). Pass. Scenario benign twins: 0.72–0.76, explained by **occluder trucks/vans undetected** (recall 0.06–0.29; OPV2V has no trucks). Cars are detected as on OPV2V (0.7–0.98). | Sensors/format pass; occluder classes are a finding to handle |
| Signal | S2: IDC-Recall@0.7 **0.75** [0.33, 1.0] (n = 20 in range) vs sole-source recall 0.33 and AP 0.74. Detection-driven plans are unsafe w.r.t. the IDC object in **55 %** [31, 100] of IDC frames with fusion vs **100 %** ego-only. | Go for S2 (small n) |

Scale-up is not justified yet for S1 and S5. S2 is the working type. The brief allows one tuning round for the pivot
rows; the proposed changes are below. Stopping here for sign-off.

## What was run

- **E1 census:** the v1 labeler on OPV2V test and DeepAccident val (every vehicle as ego), plus a partial-future
  variant, because DeepAccident clips end at the crash.
- **E2 toolchain:**
  - CARLA 0.9.12 (Docker, headless GPU) and a recorder that reproduces OPV2V/OpenCDA data dumping;
  - LiDAR set to what OPV2V actually uses: **64 channels, 1.3M points/s**, measured from OPV2V point clouds;
    OpenCDA's current 32-channel default gave AP 0.60;
  - 3 plain-traffic scenes.
- **E3 pilot:**
  - S1, S2, S5, 20 seeds each, each a hazard scene plus a benign twin;
  - 116 scenes recorded (3 seeds lost to simulator crashes), 111 pass validation (5 have residual teleports);
  - labels from the v1 labeler (agent bodies excluded, planned route as the ego path, decision deadband
    −0.5 m/s², pre-registered);
  - CoAlign zero-shot without box alignment, plus ego-only. Box alignment on new data needs the stage-1 checkpoint,
    which is unavailable.
- **The first E3 run was invalid** (generator bugs: pose jitter, queue peers on the ego's own lane, spawn overlaps).
  It was discarded and regenerated with no tuning.

## E1 census (RQ0)

| Dataset / subset | Frames | Sole-source objects (median distance) | IDC (vehicle / VRU) | Full vs ego-only at-fault |
|---|---|---|---|---|
| OPV2V test | 1,690 | 2,165 (77 m) | 2 (2 / 0) | 3.7 % vs 3.7 % |
| DeepAccident val, accident, colliding cars as ego | 4,748 | 19,769 (65 m) | 3 (1 / 2) | 12.8 % vs 14.3 % (+1.5 [+0.7, +2.3]) |
| DeepAccident val, accident, all cars as ego | 10,400 | 40,515 (67 m) | 4 (2 / 2) | 8.5 % vs 9.2 % |
| DeepAccident val, normal twins, all cars as ego | 18,212 | 64,017 (66 m) | 5 (0 / 5) | 5.7 % vs 6.2 % |

Existing data, accident data included, contains almost no decision-critical cooperative content. DeepAccident's
crashes are mostly visible to the ego itself. (Its clips end at the crash; the table uses partial futures, ≥ 1 s.
A first run requiring 3 s of future is kept for the record.) V2XSet and DAIR-V2X are pending access.

## E3 pilot details

**Existence** (`E3/g1_existence.csv`):

| Type | Kind | Scenes | Scenes with IDC | IDC / events | IDC = hazard | Hazard unseen by anyone | Hazard seen by a single peer |
|---|---|---|---|---|---|---|---|
| S2 crossing | hazard | 19 | 7 (37 %) | 31 / 7 | 31 | 39 % of frames | 9 % |
| S2 crossing | benign | 19 | 0 | 0 | — | 39 % | 9 % |
| S1 left turn | hazard | 20 | 0 | 0 | — | 25 % | 4 % |
| S1 left turn | benign | 20 | 0 | 0 | — | 25 % | 4 % |
| S5 cut-in | hazard | 19 | 0 | 0 | — | 0 % | 0 % |
| S5 cut-in | benign | 19 | 0 | 0 | — | 0 % | 0 % |

- **Benign twins have 0 IDC and 0 at-fault plans in every type**, a check that the labels respond to the hazard and
  not to scene layout.
- S2 also has 13 redundant-critical instances: the hazard is critical but seen by 2+ peers.

**Detection, CoAlign w/o BA, IoU 0.7** (`E3/g1_detection.csv`):

| Type | Kind | AP | Recall, all | Recall, sole-source | IDC-Recall | Recall, hazard |
|---|---|---|---|---|---|---|
| S2 | hazard | 0.744 | 0.630 | 0.333 | 0.75 [0.33, 1.0] | 0.900 |
| S1 | hazard | 0.743 | 0.640 | 0.438 | — | 0.687 |
| S5 | hazard | 0.761 | 0.506 | 0.030 | — | 0.996 |

Ego-only: AP 0.48–0.52, sole-source recall 0.00–0.07, IDC-Recall 0.00. 11 of the 31 S2 IDC instances lie outside
the detector's GT range.

**Detection-driven driving** (E7 procedure, `E3/g1_driving.csv`):

| Type | Model | GT at-fault | Unsafe w.r.t. IDC object | False alarms (benign) | Decision agreement with oracle |
|---|---|---|---|---|---|
| S2 | fusion | 7.8 % | 55 % [31, 100] | 0 % | 0.86 |
| S2 | ego-only | 8.5 % | 100 % | 0 % | 0.82 |
| S1 | fusion / ego-only | 16.6 % / 16.7 % | — | 0 % | 0.94 / 0.93 |
| S5 | fusion / ego-only | 6.1 % / 5.3 % | — | 0 % | 0.40 / 0.37 |

S5's low agreement comes from the undetected lead truck (detection-driven plans ignore it).

## Why S1 and S5 produce no IDC

- **S5 is a design flaw.** The hazard drives in an open adjacent lane next to the lead truck, so the ego always
  sees it (hazard ego-visible in 100 % of frames). The occluder must be in the adjacent lane, between the ego and
  the hazard.
- **S1:** the oncoming hazard is usually visible to the ego (unseen 25 %, single-peer 4 %). Where it is not, no
  sampled peer stands on the oncoming road. 70 % of hazard scenes are at fault even with full information: the
  conflict is often unavoidable at the sampled timing.
- **In all types, peers rarely see the hazard while the ego cannot.** Peer modes are follow-ego, behind-hazard and
  queue; only behind-hazard looks at the hazard's road.

## Proposed one-time tuning (needs sign-off; brief allows once)

1. **S5 geometry:** occluding truck in the adjacent lane slightly ahead of the ego; hazard ahead of the truck in
   that lane, cutting into the ego's lane.
2. **Peer placement, all types:** add cross-street traffic modes (moving cars on the hazard's road from the far
   side, stopping at the line; queue on the hazard's road), sampled uniformly with the existing modes. Peers are
   still not placed by visibility.
3. **S1 timing:** shift the offset range so the hazard is avoidable when seen ≥ 2 s early (for example
   [−1.0, 2.0] s); keep S2 unchanged.
4. **Occluders:** report detection of OPV2V-unseen trucks as a finding, and run a variant with OPV2V-set large
   cars (e.g. nissan.patrol, jeep) as occluders to separate occlusion from out-of-distribution classes.

## Corrections made while running

- **S0 (visrecall, formerly "RQ1"):** the ego body in GT (fixed and pushed earlier).
- **v1 E7 (OPV2V):** the detection-driven planner treated the ego's own detected body as an obstacle. Corrected
  rates: ego-only 3.85 %, fusion 3.79 % (was 3.4 % / 2.4 %). Still flat across pose noise. `REPORT_S1_idc_opv2v_gate.md`
  is updated.

## Pending

- CoAlign stage-1 checkpoint (box alignment on new data);
- DAIR-V2X / V2XSet access (census);
- the 5 scenes failing validation are kept in the tables. Their effect is small; a sensitivity check without them
  is the first item after sign-off.
