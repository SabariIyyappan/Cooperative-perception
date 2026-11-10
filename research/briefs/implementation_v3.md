# Implementation Plan v3: IDC-Aware Evaluation and Training for Cooperative Perception

Status: supersedes v2 (`research/briefs/implementation_v2.md`). v1 and v2 code is reused, not rewritten.
Branch: create `idc-v3` from `idc-bench` (commit `403c4b9`).
Background and all earlier results: `research/reports/` and the consolidated log `CAV_research_log.md`.

This file is the brief for Claude Code. It contains **no code**. It says what to build, where it goes, what to reuse,
the order of work, the decision gates, and the resources. When something here conflicts with what the code or the data
actually shows, follow the evidence, record the difference in `DECISIONS.md`, and continue. Stop and ask the user only
at the gates marked **STOP**.

---

## 0. The claim this work must support

**IDC objects** (irreplaceable, decision-critical) are vehicles that the ego cannot see, that only one connected peer
can see, and that are about to interact with the ego. They are rare in object count but can cause the most dangerous
outcomes. Standard metrics (AP) weight every object equally, so a cooperative perception (CP) model can score well while
missing nearly all IDC objects.

The paper makes three claims:
1. **Evaluation:** on scenes that contain IDC situations, current CP models detect IDC objects far worse than their AP
   suggests, and AP hides this because IDC objects are about 1% of all objects.
2. **Metric:** an IDC-aware metric reveals differences between models that AP does not.
3. **Training:** a model-agnostic, IDC-weighted training objective improves IDC detection for several CP models at
   little or no cost in AP.

What the paper does **not** claim: that IDC situations are common in real traffic. Natural prevalence is reported
separately from a census of existing datasets (Phase 0). The new scenes are a **targeted stress-test set with stated
proportions**, and every result on them is stated as conditional on that design.

---

## 1. Non-negotiable rule: match the OPV2V environment exactly

Every model tested is trained on OPV2V. Any difference between our scenes and OPV2V beyond the IDC situation itself
is a confound. **Generated scenes must reproduce OPV2V's simulator, sensors, vehicles, traffic behaviour and file
format.** Most of this was already measured and fixed in v2. Keep these settings unless a check below shows a
mismatch.

### 1.1 Settings to keep (already verified in `opencood/tools/idc_bench/DECISIONS.md` §1 and §3)

| Aspect | Setting | Source of truth |
|---|---|---|
| Simulator | CARLA 0.9.12 in Docker (`carlasim/carla:0.9.12`), headless, synchronous mode, fixed step 0.05 s | DECISIONS §1 |
| Recording rate | Every 2nd simulator step after a 60-step warm-up, so frames are 0.1 s apart, like OPV2V timestamp keys | DECISIONS §1; OpenCDA `DataDumper` |
| LiDAR | **64 channels, 1.3M points/s**, range 120 m, rotation 20 Hz, vertical field +2° to −25°, OpenCDA default dropoff (0.3 / 0.7 / 0.4) and noise (0.02), mounted 1.90 m above the vehicle origin | DECISIONS §3 (measured from OPV2V point clouds); OPV2V site lists 120 m and 1.3M points/s |
| Cameras | Off (all audited models are LiDAR-only). Add OPV2V's 4 × 110°, 800 × 600 cameras only if a camera model is added | OPV2V site |
| Vehicle set | OpenCDA's CARLA 0.9.11 car blueprint list (OPV2V era), translated to 0.9.12 names; no trucks, vans, buses, emergency vehicles, or 2020 models | DECISIONS §3 |
| Occluders | **OPV2V-class large cars** (e.g. Nissan Patrol, Jeep Wrangler Rubicon) in the main set. Trucks and vans only in a separate, clearly labelled out-of-distribution condition | v2 results: models miss trucks (recall 0.06–0.29) |
| Traffic manager | OpenCDA's OPV2V settings: speed −10% of limit, traffic lights ignored 100%, automatic lane change on | DECISIONS §3 |
| Connected cars | 2 to 5 connected cars per scene (OPV2V has 2 to 7); all within the models' communication range (70 m in the CoAlign config; read it from each model's config) | OPV2V; model configs |
| File format | OPV2V layout: scenario folder → one folder per connected car → per timestamp a yaml and a LiDAR file. **The first agent folder is the ego.** Binary PCD is allowed (verified bit-identical to ASCII for CoAlign's reader) | DECISIONS §1, §12 |
| Ground truth in yamls | OPV2V rule: each agent's `vehicles` list holds vehicles within 120 m that its semantic LiDAR hits (OpenCDA `filter_vehicle_out_sensor`). A separate unfiltered `gt_actors.yaml` keeps every actor for labelling | DECISIONS §3 |
| Weather | OPV2V/OpenCDA default (clear daytime). Do not vary weather | OpenCDA default config |

### 1.2 Things not yet matched: check them in Phase 2

| Aspect | Why it matters | What to do |
|---|---|---|
| Towns | OPV2V uses 8 CARLA towns plus a Culver City digital twin. The Docker image ships Town01–05 and Town10HD; Town06/07 need the AdditionalMaps package | Find which towns appear in OPV2V train/test (OpenCDA scenario configs or yaml metadata). Generate only in towns OPV2V uses. Add AdditionalMaps if Town06/07 are needed |
| CARLA version | OPV2V was collected in the CARLA 0.9.11 era; we use 0.9.12 (MDrive also uses 0.9.12) | Keep 0.9.12; the plain-traffic check below is the test. If it fails, try 0.9.11 |
| Agent spacing and placement | v2 found peers placed behind buildings lowered visibility-label agreement; HEAL models lost peer-only recall on our scenes | Compare the distribution of peer–ego distances with OPV2V; keep peers mostly on roads near the ego, as OPV2V does |
| Traffic density and speeds | Affects object counts and distances | Compare objects per frame, object distance distribution and speed distribution with OPV2V test |
| Harsh braking | CARLA 0.9.12 traffic manager brakes harshly more often (0.3–0.7% of object-steps vs 0.009% in OPV2V) | Report; not a failure |

### 1.3 The environment-match gate (part of G1)

On plain-traffic scenes and on benign scenes (condition C5), for CoAlign without box alignment:
- AP@0.7 within **5 points** of its OPV2V test value (0.915). v2 measured 0.873 on plain traffic, so this is
  attainable.
- Points per frame per agent, objects per frame, object distance distribution and peer–ego distance distribution
  within the OPV2V test range (report side-by-side histograms).
- HEAL models' peer-only recall on plain scenes close to their OPV2V values (0.61–0.69 at IoU 0.5). If it is not, find
  the cause before generating at scale. Candidate causes to test one at a time: agent placement, town, density.

---

## 2. IDC definition (planner-free)

Labels are computed **offline from the recorded logs** for every split (train, validation, test), exactly like
ground-truth boxes. The network never receives them as input. They are used only in the loss and in the metrics.

An object o is **IDC at frame t** when all three conditions hold:

1. **Hidden from the ego:** fewer than τ = 3 of the ego's own LiDAR points fall in o's box (reuse
   `opencood/tools/visrecall/compute_visibility.py`). Report τ = 1 and 10 as sensitivity. Ray-cast labels are a
   cross-check only.
2. **Seen by exactly one peer:** exactly one connected car within communication range has at least τ points on o.
   Tier 2 (reported separately) = exactly two peers.
3. **Interacts with the ego within T seconds,** decided from the **logged futures** of both the ego and o:
   - **Ray filter:** o's heading ray (or its logged future path) crosses the ego's logged future route within the
     route horizon. Objects whose paths never cross are excluded.
   - **Timing check:** within [t, t + T], either the two vehicles' footprints come within d metres of each other, or
     both pass the crossing point with a time gap (post-encroachment time, PET) of at most P seconds.
   - Defaults: T = 4 s, d = 2.0 m, P = 2.0 s. Sensitivity: T ∈ {2, 3, 4, 5} s, d ∈ {1, 2, 3} m, P ∈ {1, 2, 3} s.

Rules:
- Exclude every connected car's own body from labelled objects and from recall (the S0 ego-body bug).
- Any vehicle can be IDC, not only the staged hazard. Report how many IDC objects are the staged hazard.
- Frames in the last T seconds of a clip use the future that exists (as done for DeepAccident); report how many.
- Connected cars themselves are excluded from IDC by default (their state arrives over V2X anyway).

**Validation against the old planner labels (not part of the definition):** on the existing 97 S2 scenes, compare
the new labels with the v2 PDM-Closed IDC labels (precision, recall, AUROC of the timing score). Agreement shows the
planner-free definition captures what a planner considered decision-critical. Disagreement is reported, not tuned away.

**Condition labels** for each scene and frame, from the same script:

| Condition | Ego sees the conflict vehicle? | Peers seeing it | Interacts with ego? |
|---|---|---|---|
| C1 IDC | No | Exactly 1 | Yes |
| C2 Redundant | No | 2 or more | Yes |
| C3 Ego-visible conflict | Yes | Any | Yes |
| C4 Occluded, no interaction | No | 1 | No (passes outside P, or no footprint approach) |
| C5 Benign | — | — | Conflict vehicle stops before the conflict zone |

---

## 3. Metrics

All metrics are computed per model, per condition, per scenario type, and per impairment level, with 95% bootstrap
intervals resampled **by scene** (2,000 resamples, seed 303).

| Metric | Definition |
|---|---|
| AP@0.5, AP@0.7 | OpenCOOD standard evaluation, same range as OPV2V (CoAlign/OpenCOOD evaluation code) |
| **IDC-AP@IoU** | AP where ground truth is only the IDC objects; predictions matched to non-IDC ground truth are **ignored** (KITTI "don't care" protocol); only unmatched predictions count as false positives |
| **IDC recall** | Share of IDC object-frames matched at IoU 0.5, IoU 0.7, and **centre distance ≤ 2 m** (score ≥ 0.2). Centre distance avoids the IoU artifact found in v2, where a 1-frame latency shift fails IoU 0.7 but not 0.5 |
| **IDC earliness** | Per IDC event: seconds between the first stable detection (matched in 3 consecutive frames) and the interaction time; report the median and the share detected at least 2 s before |
| Peer-only recall (ARCV-style) | Recall on objects hidden from the ego but seen by at least one peer. The baseline cooperative metric the IDC metric must be compared against |
| Recall per condition | C1–C4 conflict vehicles, so "occluded" and "critical" can be told apart |
| **Criticality-weighted AP (proposed)** | AP where each ground-truth object carries a weight (1 for ordinary objects, w for IDC objects; report w ∈ {10, 50, 100}). Pre-register the weights before seeing results |
| Ranking agreement | Kendall's τ between model rankings by AP and by each IDC metric |
| Robustness | All of the above under pose noise (σ 0, 0.1, 0.2, 0.4, 0.8), latency (1, 2, 3, 5 frames), packet loss (10, 30, 50%), random and targeted peer dropout. Reuse `opencood/tools/idc_bench/impairments.py` |

Also report the **share of all ground-truth objects that are IDC** in each split. This number is central to the
argument that AP hides IDC failures. Measure it; do not pad it.

---

## 4. Scenario construction (replaces random initialisation)

### 4.1 Principle

Build each scene **backwards from a chosen conflict**, place the occluder and peers **geometrically**, then **verify**
with the labeler and **accept or reject**. Randomness stays only inside each design (speeds, gaps, towns, junctions,
background traffic). Labels remain automatic.

### 4.2 Construction steps per scene

1. **Pick a template** (scenario type, Section 4.4) and a junction or road segment in an allowed town that supports
   it (reuse `scenarios.py` junction search).
2. **Choose the conflict point** where the ego's route and the conflict vehicle's route cross, then sample ego and
   conflict-vehicle speeds and solve their start positions so both reach the conflict point within the target time
   gap. Reuse the timing logic in `generate.py`.
3. **Place the occluder(s) on the sight line.** Every scripted role (ego, conflict vehicle V, occluder O, peers) has a
   **planned trajectory** solved backwards from the conflict time; occluders are roles like any other and may be
   static or moving. Occluder kinds (record the kind in the metadata):

   | Code | Kind | Example |
   |---|---|---|
   | O-PK | Parked or curb-stopped vehicle | Car parked near a junction corner |
   | O-GE | Static map geometry (building, wall, vegetation, crest) | Blind urban corner; no extra vehicle |
   | O-ST | Vehicle stopped in traffic | Queue at a stop line; oncoming car waiting to turn left |
   | O-LD | Moving lead vehicle | Car ahead of the ego hides what is ahead of it |
   | O-AJ | Moving adjacent-lane vehicle | Car alongside the ego hides cross traffic or the far lane |
   | O-ON | Moving oncoming vehicle | Oncoming car hides the vehicle behind it |
   | O-HF | **Hidden follower:** V travels close behind an occluding vehicle and then leaves its shadow (turns, cuts in, overtakes, pulls out) | V behind an oncoming car suddenly turns left across the ego's path |

   **Placement rule:** for the critical window (about 4 s to 1.5 s before the conflict), compute the lines of sight
   from the ego's planned positions to V's planned positions. Choose the occluder's position, speed and timing so that
   its footprint (or the map geometry) blocks those lines for at least a set share of the window (default 80%, in
   `v3_config.yaml`). Moving occluders follow lanes at OPV2V traffic speeds; parked occluders use legal parking or
   roadside spots. Pre-check with box intersection for vehicles and, for map geometry, CARLA ray casting (verify that
   `World.cast_ray` is available in 0.9.12; otherwise use a semantic-LiDAR pre-pass).
   - **Connected occluder:** an occluder may itself be a connected car. It then often becomes the sole peer, which is
     a realistic CP case. Tag it in the metadata and report results with and without it.
   - Stacked occluders (two or more) are allowed and recorded.
4. **Place peers by role:**
   - **Sole peer (C1, C4):** one connected car positioned with a clear line of sight to the conflict vehicle during
     the window (behind it on its road, on the far approach, or on the cross street).
   - **Second line-of-sight peer (C2 only).**
   - **Other peers:** in normal traffic positions near the ego (following, oncoming, queued) that do **not** see the
     conflict vehicle in the window.
5. **Set the condition** by changing one thing from the same layout:
   - C1: as above.
   - C2: add a second line-of-sight peer.
   - C3: remove the occluder, or shift its timing or lane, so the ego sees the conflict vehicle.
   - C4: shift the conflict vehicle's timing so it passes well outside the PET bound.
   - C5: the conflict vehicle abandons the conflicting manoeuvre (stops before the conflict zone, does not turn, does
     not cut in); layout and timing are otherwise unchanged (generalises the v2 benign-twin logic).
6. **Simulate and record** with the OPV2V settings (Section 1).
7. **Validate** (Section 4.5), **label** (Section 2), and **accept** the scene only if the labeled condition equals the
   target condition and, for C1, the IDC condition holds for **at least 1.5 s (15 frames)**. Otherwise resample the
   parameters, up to a retry limit. Log every attempt and its rejection reason.

### 4.3 Matched sets

Where possible, generate C1–C5 **from the same seed and layout**, so differences between conditions come from the
one changed factor. Where a template allows two occluder kinds, the matched set also includes the occluder-kind
variants. Record the matched-set id in each scene's metadata.

### 4.4 Scenario catalogue (vehicles only)

The suite covers ego manoeuvre × conflict-vehicle (V) manoeuvre × occluder kind in a systematic way. Template codes
avoid "C", which is used for conditions. Map each template to the NHTSA pre-crash typology and record the mapping in
the metadata.

| Family | Template | Ego | V | Occluder | Tier |
|---|---|---|---|---|---|
| **X** crossing paths | X1 straight crossing, parked occluder (v2 S2, now with geometric placement) | straight | straight from side road | O-PK | core |
| | X2 blind corner | straight | straight from side road | O-GE | core |
| | X3 masked far lane | straight | straight in far cross lane | O-ST / O-AJ (near-lane car) | core |
| **T** turn across path | T1 unprotected left, hidden by an oncoming left-turner (v2 S1 fixed: sole peer on the oncoming road behind the occluder) | left | oncoming straight | O-ST | core |
| | T2 hidden follower turns left in front of the ego | straight | oncoming, turns left | O-HF (behind O-ON) | core |
| | T3 lateral left turn from side road | straight | turns left from side road across the ego | O-PK / O-GE | ext |
| | T4 ego right turn, V in hidden second lane | right | straight | O-AJ | ext |
| **M** turn into path / merge | M1 right turn into the ego's lane | straight | right turn from side road | O-PK / O-GE | core |
| | M2 left turn into path | straight | left turn from side road into the ego's direction | O-GE | ext |
| | M3 on-ramp merge hidden by a right-lane car | straight (highway) | merges | O-AJ | ext |
| **L** same-direction lane change | L1 cut-in from beyond an occluding car (v2 S5 fixed: occluder **between** the ego and V's lane) | straight | two-lane change | O-AJ | core |
| | L2 hidden follower cut-in | straight | pulls out from behind O into the ego's lane | O-HF | core |
| **R** lead-vehicle reveal | R1 cut-out reveal of a stopped vehicle | straight | stopped | O-LD changes lane | core |
| | R2 lead turns off and reveals a queue | straight | stopped or slow | O-LD turns | ext |
| **H** opposite direction | H1 hidden overtaker | straight (two-lane road) | overtakes O into the ego's lane | O-HF (O-ON) | ext |
| | H2 hidden U-turn | straight | U-turn | O-ON / O-PK | ext |
| **P** road entry | P1 pull-out from a parking row | straight | pulls out | O-PK row | core |
| | P2 driveway or lot exit | straight | exits | O-GE / O-PK | ext |

- **Core tier (10 templates, 6 families)** is required for the paper. The **extended tier** is added only when its
  templates pass the same pilot acceptance and compute allows.
- Generate a template only in towns OPV2V uses that contain the needed road feature (two-lane rural roads, highway
  ramps, parking rows). Record the feasibility check for each template in `DECISIONS.md`.
- Out of scope for v1: pedestrians and cyclists (the OPV2V-trained models detect vehicles only), reversing vehicles,
  and weather.
- **Coverage table:** reports list scene counts per family × occluder kind × ego manoeuvre, so gaps are visible.

### 4.5 Scene validation (reuse and extend `validate_scenes.py`)

Format (loads through the OPV2V dataset class with each model's test config), timing (0.1 s, finite-difference speed
matches yaml speed), no teleports, no spawn overlaps, ground truth consistent between yaml and `gt_actors.yaml`, the
conflict actually happens (or, for C5, does not), and points per frame within the OPV2V range.

### 4.6 Scene metadata (one file per scene, ignored by OpenCOOD loaders)

Scenario type, NHTSA category, target condition, labeled condition, matched-set id, every sampled parameter, role ids
(ego, conflict vehicle, occluder, peers with their roles), conflict time, town, seed, CARLA and OpenCDA versions, and
the accept/reject log.

---

## 5. Dataset composition and size

### 5.1 Scene-level proportions (set by design)

| Condition | Test | Validation | Train |
|---|---|---|---|
| C1 IDC | 50% | 50% | 40% |
| C2 Redundant | 15% | 15% | 15% |
| C3 Ego-visible conflict | 10% | 10% | 15% |
| C4 Occluded, no interaction | 15% | 15% | 15% |
| C5 Benign | 10% | 10% | 15% |

Spread each split evenly over the scenario **families**, then over templates within a family.

### 5.2 Object-level share (measured, not forced)

Keep OPV2V-like background traffic. IDC objects are then expected to be roughly **0.5–1% of all ground-truth objects**
even in this IDC-rich set. Report the measured value per split.

### 5.3 Size targets

The unit that matters is the number of **independent IDC events** (scenes), not frames.

| Split | C1 IDC scenes | All scenes | Reason |
|---|---|---|---|
| Test | about 360 (about 60 per core family) | about 720 | About ±5 points (95% CI) on IDC recall overall, about ±12 per family |
| Validation | about 100 | about 200 | Choosing loss weights and thresholds |
| Train | about 600 | about 1,500 | Enough IDC examples for the weighted loss; mixed with OPV2V train |

These targets are for the core tier. Each extended family adds about 60 C1 test scenes (120 test scenes in total) and
proportionate validation and train scenes.

### 5.4 Splits and leakage rules

- Hold out **at least one town entirely for test** (pick from towns OPV2V uses; record which).
- Seeds never overlap between splits.
- Matched sets never cross splits.
- For the transfer experiment (Phase 6), hold out one scenario **family** and one occluder kind (recommended: O-HF)
  from training.

### 5.5 Storage estimate (verify in the pilot)

v2 measured about 130 MB per agent per 8 s as ASCII PCD; binary PCD is smaller. A 10 s scene with 4 agents is roughly
0.25–0.65 GB, so about 2,400 core-tier scenes need roughly **0.6–1.6 TB**. The laptop disk (1 TB, already about 78% full) cannot hold
this. Store generated data on HPC storage or an external drive. Measure the real size per scene in the pilot before
committing.

---

## 6. Models to audit

| Model | Source | Notes |
|---|---|---|
| CoAlign without box alignment | Existing checkpoint `opv2v_coalign_woba_withnoise_2023_02_10_13_46_05` | Box alignment on new data needs the stage-1 checkpoint (not released); keep looking, evaluate BA only if found |
| HEAL AttFuse, F-Cooper, DiscoNet, CoBEVT | HEAL OPV2V checkpoints, run through **HEAL's own pipeline** (`run_bench_heal.py`) | MDrive's runner has a transposed pairwise transform; do not use it |
| V2X-ViT | Look for an OPV2V checkpoint (OpenCOOD model zoo, V2X-ViT repo) | Train only if none exists |
| Where2comm | Check whether OPV2V weights are released | Train only if none exists |
| Late fusion, early fusion, V2VNet | OpenCOOD model zoo OPV2V checkpoints, if available | Cheap extra points for ranking statistics |
| Ego-only versions | Same weights with peers removed (existing ego-only slicing) | Lower bound |

Target **at least 5 cooperative models** (7 or more is better) for ranking statistics. Before adding any model,
confirm its OPV2V test AP@0.7 is close to the published value; exclude it from rankings otherwise (v2 check: HEAL
AttFuse 0.789 vs published 0.794).

---

## 7. IDC-aware training

### 7.1 Method (model-agnostic)

All OpenCOOD and HEAL LiDAR models in scope share a PointPillar-style detection head with classification and box
regression losses. Add a **loss wrapper** that multiplies each anchor's classification and regression loss by a
weight derived from the ground-truth object it is assigned to:
- weight 1 for ordinary objects;
- weight w for IDC objects, as a fixed value (w ∈ {5, 10, 20}) or scaled by a continuous criticality score from the
  interaction timing (shorter time to interaction, higher weight);
- negatives unchanged.

Weights come from the offline labels and are used only in the loss. Inference is unchanged. Implement it as a wrapper
selected in the training config, with no edits to library code (same rule as all earlier studies).

### 7.2 Data

- OPV2V train and validate (download needed: UCLA Box via a browser, or the Hugging Face mirror `gqk/opv2v`; v1 found
  the mirror's train split incomplete, so check).
- Generated train split (Section 5).
- Mix by frames, starting at 50/50; report the mix.

### 7.3 Training regime

Fine-tune from each released OPV2V checkpoint (primary, cheaper). Training from scratch is optional, on HPC only.

### 7.4 Required comparisons

The unweighted run on the same mixed data is the **key control**, because adding IDC-rich data alone may raise IDC
recall.

| Run | Purpose |
|---|---|
| Released checkpoint, no fine-tuning | Starting point |
| Fine-tune on mixed data, **unweighted** | Separates the data effect from the loss effect |
| Fine-tune, focal loss | Standard hard-example baseline |
| Fine-tune, distance-weighted loss | Simple alternative weighting |
| Fine-tune, peer-only-weighted loss (no interaction term) | Shows the interaction term matters |
| **Fine-tune, IDC-weighted loss** | The proposed method |

Apply to at least 3 model families (e.g. CoAlign, AttFuse, CoBEVT).

### 7.5 Reporting

IDC recall and IDC-AP gain vs overall AP change (trade-off curve over w), results on the held-out town and held-out
scenario type, results under impairments, and OPV2V test AP after fine-tuning (to show nothing broke on normal
traffic). Optional and stronger: detection-driven planning safety (v2 procedure) or earliness gains.

### 7.6 Optional extension (later paper)

A small head that **predicts** criticality at runtime from current and past frames only, trained on the offline
labels, used to prioritise communication under a bandwidth budget (Where2comm-style). Report its AUROC.

---

## 8. Phases, gates and order of work

| Phase | Work | Machine | Rough time |
|---|---|---|---|
The suite is generated first; the first audit gate runs on the generated suite, not on v2 scenes (they were not
built to contain IDC situations).

| Phase | Work | Machine | Rough time |
|---|---|---|---|
| **0. Tools and tests** | Implement the planner-free labeler (`label_v3`), `metrics_v3`, `env_match`, and the Section 12 unit tests. Side outputs that **do not gate** anything: the natural-prevalence census on OPV2V test and DeepAccident val (existing adapter), and agreement with the v2 PDM labels on the 97 S2 scenes (a labeler sanity check only) | Laptop (CPU) | 3–5 days |
| **1. Constructive generator and X1 pilot** | Implement Section 4 with the general occluder model. Plain-traffic environment-match runs. Generate about 50 X1 scenes (10 per condition). Run validation, labeling and the environment-match checks (Section 1.3). Measure generation time and disk per scene | Laptop or HPC | about 1–2 weeks |
| **G1 STOP** | Acceptance rate per condition, C1 window length, environment match, time and disk. Go only if the environment match passes and C1 acceptance is workable (target ≥ 30% of attempts) | | |
| **2. Remaining core templates (pilot suite)** | Implement the other 9 core templates; about 10 matched sets each; fix templates that fail acceptance. Report a per-template acceptance table | Laptop or HPC | 2–3 weeks |
| **3. Pilot audit** | Section 3 metrics for every available model on the pilot suite | Laptop GPU | about 1 week |
| **G2 STOP** | Report to user: on our suite, is IDC recall clearly below overall recall and AP for most models, and do AP and IDC metrics rank at least one model pair differently? | | |
| **4. Extended templates (optional) and full generation** | Test, validation and train splits (Section 5) | HPC | 2–3 weeks, unattended |
| **5. Full audit** | All models, all metrics, impairments, ranking statistics | HPC GPU | 1–2 weeks |
| **6. IDC-aware training** | Section 7 runs | HPC GPU | 2–3 weeks |
| **G3 STOP** | Does the IDC-weighted loss beat the unweighted same-data control on IDC recall, with overall AP drop ≤ 1 point, on the held-out town? | | |
| 7. Write-up support | Tables, figures, README, reproduction scripts | Laptop | 1–2 weeks |

Target venue: ICCV 2027 (deadline typically early March; verify) or the next cycle.

---

## 9. Compute

- **Laptop:** RTX 2070 Super (8 GB), 32 GB RAM, about 22% disk free; CARLA plus several LiDAR agents hits the CPU
  thermal limit (v2 thermal guard). Fine for Phases 0–1 and analysis; Phases 2–3 if the thermal guard allows.
- **HPC (needed for Phases 4–6, helpful for 2):** SJSU College of Engineering HPC (H100, A100 and P100 nodes; the advisor submits the
  request) and/or a NAIRR Pilot Start-Up (up to 2,000 GPU-hours for 3 months; advisor support letter, @sjsu.edu email).
- **Before planning CARLA on HPC,** confirm with the admins that GPU nodes support **Apptainer/Singularity** (Docker is
  usually not allowed) and headless **Vulkan off-screen rendering** (`-RenderOffScreen`). Split generation into
  restartable chunks shorter than the job time limit (check with `sinfo`).

---

## 10. Pitfalls already learned (do not repeat)

| Pitfall | Rule |
|---|---|
| Ego body in ground truth (S0) | Exclude every connected car's body from labels and recall |
| Ground-truth id misalignment (`generate_gt_bbx` range mask drops boxes without updating ids) | Use the id-carrying GT from `visrecall_utils.py`, asserted equal to library GT each frame |
| IoU-0.7 latency artifact (v2 E6) | Always report IoU 0.5 and centre distance next to IoU 0.7 |
| 32-channel LiDAR default | Keep 64 channels, 1.3M points/s |
| Truck/van occluders out of distribution | OPV2V-class occluders in the main set |
| Detection-driven planner treating the ego's own detected box as an obstacle (S1 E7) | Remove the ego's own box before any planning use |
| DeepAccident clips end at the crash | Use partial futures (≥ 1 s) |
| Thermal guard pausing CARLA past the client timeout | Never pause a running client; use restartable chunks |
| Too few independent events (v2 E6: 7 events) | Count and report events, not frames; bootstrap by scene |
| Single-peer scenes make targeted vs random dropout identical | Targeted-dropout analysis only on scenes with ≥ 2 peers in range |
| Library edits | None; use wrappers and subclasses as in S0–S2 |

---

## 11. Files to create (suggested; record final names in `DECISIONS.md`)

| Path | Role |
|---|---|
| `opencood/tools/idc_v3/README.md` | Reproduction commands, written last |
| `opencood/tools/idc_v3/DECISIONS.md` | Every judgement call, pre-registrations dated before results are seen |
| `opencood/tools/idc_v3/v3_config.yaml` | All thresholds (τ, T, d, P, weights), proportions, split rules, seeds |
| `opencood/tools/idc_v3/label_v3` (module) | Planner-free labeler and condition labels |
| `opencood/tools/idc_v3/templates/` | One scenario template per catalogue code, X1 … P2 (data files) |
| `opencood/tools/idc_v3/occluders` (module) | Occluder kinds and sight-line placement (Section 4.2 step 3) |
| `opencood/tools/idc_v3/construct` (module) | Constructive generator, accept/reject loop; reuses `idc_bench/generate.py` and `recorder.py` |
| `opencood/tools/idc_v3/env_match` (module) | Section 1.3 comparisons against OPV2V |
| `opencood/tools/idc_v3/metrics_v3` (module) | Section 3 metrics |
| `opencood/tools/idc_v3/train_wrapper` (module) | IDC-weighted loss wrapper and data mixing |
| `opencood/tools/idc_v3/tests/` | Section 12 tests |
| `research/reports/REPORT_V3_*.md` | One report per gate |

Large outputs (scenes, dumps, checkpoints) stay outside git, as before; small tables and figures are copied by
`research/sync_results.sh`.

---

## 12. Tests (write before running large jobs)

1. A constructed C1 scene passes all three IDC conditions for at least 15 frames; its C5 twin has 0 IDC frames.
2. C2 differs from C1 only by the extra line-of-sight peer; C3 only by the occluder's presence or timing; C4 only by
   timing.
2a. For each occluder kind, the planned occluder blocks the ego→V sight lines for at least the configured share of the
   window, and the labeler confirms the ego sees fewer than τ points on V.
2b. In O-HF templates, V is hidden from the ego until it starts its manoeuvre; in the C5 twin it never leaves the
   shadow into the conflict.
3. The interaction check flags a vehicle that waits at its stop line as **not** interacting.
4. No connected car's body is ever an IDC object or counted in recall.
5. IDC-AP equals ordinary AP when every ground-truth object is IDC; predictions matched to non-IDC objects never count
   as false positives.
6. Centre-distance matching accepts a box shifted 1 m along its length that IoU 0.7 rejects.
7. With weight 1 everywhere, the loss wrapper reproduces the original loss exactly.
8. Generated scenes load through every audited model's test config without errors.
9. All existing v1/v2 tests keep passing.

---

## 13. Resources

Verify each link before citing it.

| Resource | Use | Link |
|---|---|---|
| OPV2V | Environment to match; dataset download | https://mobility-lab.seas.ucla.edu/opv2v/ · paper https://arxiv.org/abs/2109.07644 · data https://ucla.app.box.com/v/UCLA-MobilityLab-OPV2V · mirror https://huggingface.co/datasets/gqk/opv2v |
| OpenCOOD | Dataset format, evaluation, model zoo | https://github.com/DerrickXuNu/OpenCOOD · https://opencood.readthedocs.io/en/latest/md_files/data_intro.html |
| OpenCDA | Generator OPV2V used; data dumping; vehicle filter | https://github.com/ucla-mobility/OpenCDA · https://opencda-documentation.readthedocs.io |
| CARLA 0.9.12 | Simulator, Python API (`World.cast_ray`), AdditionalMaps | https://carla.readthedocs.io/en/0.9.12/ · https://github.com/carla-simulator/carla/releases/tag/0.9.12 |
| CARLA ScenarioRunner | Reusable triggers and behaviours for templates | https://github.com/carla-simulator/scenario_runner |
| NHTSA pre-crash scenario typology | Grounding scenario types | Search "Pre-Crash Scenario Typology for Crash Avoidance Research", NHTSA DOT HS 810 767 |
| Surrogate safety measures (TTC, PET) | Basis for the interaction check | FHWA Surrogate Safety Assessment Model report (FHWA-HRT-08-051) |
| KITTI object devkit | "Don't care" evaluation protocol for IDC-AP | https://www.cvlibs.net/datasets/kitti/eval_object.php |
| CoAlign | Model, checkpoint, box alignment | https://github.com/yifanlu0227/CoAlign |
| HEAL | Models, OPV2V checkpoints, native pipeline | https://github.com/yifanlu0227/HEAL |
| V2X-ViT | Model, checkpoints | https://github.com/DerrickXuNu/v2x-vit |
| Where2comm | Model; communication baseline | https://github.com/MediaBrain-SJTU/Where2comm |
| Systematic review of vehicular CP (ARCV metric) | Existing cooperative metric to compare against | https://arxiv.org/abs/2504.04631 |
| DeepAccident | Census dataset (adapter exists) | https://ojs.aaai.org/index.php/AAAI/article/view/28370 |
| What's Hidden Matters | Closest single-agent work (PKL, rare-case mining) | https://arxiv.org/abs/2607.00283 |
| RTL occlusion-risk paper | Kinematic occlusion-risk baseline; novelty boundary | https://arxiv.org/abs/2602.23051 |
| MDrive | Closed-loop benchmark; perception-vs-planning gap | https://arxiv.org/abs/2605.10904 |
| Apptainer | Running CARLA on HPC | https://apptainer.org/docs/ |
| SJSU CoE HPC | Compute | https://sjsu.edu/cmpe/resources/hpc.php |
| NAIRR Pilot Start-Up | Compute | https://nairrpilot.org/opportunities/startup-project |
| Earlier work in this repo | Reused code, results, decisions | `research/README.md`, `research/reports/`, `opencood/tools/{visrecall,idc,idc_bench}/`, both `DECISIONS.md` files |
