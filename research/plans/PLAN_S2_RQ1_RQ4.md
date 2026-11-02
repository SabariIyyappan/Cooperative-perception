# S2 plan: RQ1–RQ4 (E4–E6), from gate G1 to the benchmark paper

## Context
S2 (`idc_bench`) passed through G1 with verdict **pivot**:
- S2 crossing has IDC in 37 % of hazard scenes; S1 and S5 have none.
- The oracle cooperation benefit is small (at-fault plans 6.5 % → 5.8 %). This may partly be a measurement
  artefact: our planner is scored open-loop per frame, so braking early never changes the ego's later position.

This plan covers what comes after G1:
- the agreed order from the handoff: closed-loop log replay → S2 concentration → one tuning round with gate G2 →
  E4–E6;
- a new requirement from the user: test an **existing state-of-the-art cooperative driving system on our
  scenarios**, live in CARLA, alongside the offline audit of OpenCOOD detectors.

No time estimates are given; the pace depends on how fast each part is built. Approved 2026-10-29; replaces
`HANDOFF_2026-10-29.md` (in git history at `4665f27`).

## Related work that changes the plan (checked 2026-10-29)
| Work | What it does | Effect on us |
|---|---|---|
| **OpenCDA-∞** (Chen, Xu, Shao, Zhang, Tu; NeurIPS 2024 D&B; PDF read 2026-10-29, `cav_research/2_dR2kAeiAo0.pdf`, not to be committed) | Runs OpenCOOD detectors (PointPillar early, late, AttFuse, V2X-ViT) live inside OpenCDA's planner (a rule-based state machine plus a collision check), closed-loop. **OPV2V-Safety** has 12 NHTSA pre-crash scenarios with occluding trucks and 2 connected cars each; the helper car is placed to aid the ego. There is **one run per scenario** (CR in steps of 1/12, no error bars). Findings: V2X-ViT has the best AP but the worst overall score; V2V cuts CR from 0.42–0.58 to 0.00–0.25; AP on OPV2V-Safety is 0.16–0.39. Code and data were "to be released"; no release was found. | **Closest neighbour; it already claims "AP ranking ≠ safety ranking".** So RQ3 is reframed (see Track R3 step 6 and M4). We differ on: sampled rather than helper peers, per-object and per-agent necessity labels, benign twins, statistical power (many scenes, bootstrap CIs), the census, the heuristic comparison and the impairments. Their large V2V crash reduction is the reference point for Phase A. Their platform cannot be reused (unreleased), so Track M stays on MDrive. |
| **MDrive** (2026, `ucla-mobility/MDrive`) | 225 closed-loop scenarios on CARLA 0.9.12. Systems: CoDriving, CoLMDriver, cooperative perception swaps (F-Cooper, AttFuse, DiscoNet, CoBEVT), and single-agent TCP, UniAD and LMDrive. Supports custom scenarios and a 300 ms delay setting. Finding: perception sharing does not always improve planning. | **Our live test bed (Track M).** It has no per-object necessity labels and does not control occlusion. |
| **CoDriving / V2Xverse** (T-PAMI) | End-to-end cooperative driving that requests messages for regions critical to driving. | The main state-of-the-art system we test (through MDrive). |
| **SRA-CP** (arXiv 2511.17461) | Selective cooperative perception aware of risk; under 1 % AP loss on safety-critical objects at 20 % bandwidth. | Neighbour for RQ5/E8; it defines "safety-critical" by risk zones, not by a planner counterfactual. |
| **What's Hidden Matters** (IROS 2026) | Ranks occluded agents critical to planning with PKL; single vehicle. | Already in the brief. |

---

## What exists (verified 2026-10-29)
- **Labels** (`results/idc_bench/E3/labels_pilot_s.pkl`, `objects_pilot_s.csv`):
  - per object: source set, CNS, IDC flags, and the heuristics `h_dist`, `h_inv_ttc`, `h_inv_ttc_path`, `h_rtl`;
  - per frame: exact Shapley per peer, `coalition_cost`, `time_to_conflict`, and the role of each object.
- **Analysis to reuse:**
  - `idc/analyze_idc.py`: `concentration()` (:197) for Lorenz and top-k shares; `e4()` (:250) for Shapley by
    distance band;
  - `idc_bench/analyze_bench.py`: scene bootstrap, AP and recall, time-to-conflict bins, at-fault, false-alarm and
    decision-agreement metrics. It has no earliness and no Kendall tau.
- **Planner:** `idc/planner_pdm.py`, `Planner.plan()` (:295), IDM unroll (:110–156) capped at 3 m/s², emergency
  brake 4.05, `evaluate_gt` (:345). There is no closed loop.
- **Inference:** `idc_bench/run_bench.py` wraps `visrecall/run_visrecall_sweep.py` (`--model_dir`, `--mode`,
  `--noise`, `--max_cav`).
- **Models:** only the CoAlign w/o BA checkpoint exists. Configs exist for early fusion, F-Cooper, AttFuse, V2VNet,
  V2X-ViT and DiscoNet.
- **Generator:** `idc_bench/scenarios.py`, `generate.py`, `recorder.py`, all on CARLA 0.9.12 (Docker) and the
  `opencda` env.
- **Impairments:** none written. The hook point that needs no library edits is to wrap
  `opv2v_basedataset.retrieve_base_data` (:167).

---

## Phase A: Is the small benefit real? (closed-loop log replay, CPU)
**A0.** Re-run the G1 tables without the 5 scenes that fail validation, and add a note to the report.

**A1. New file `idc_bench/closed_loop.py`.**
- **Ego:** starts 8 s before the conflict and replans every 0.1 s with the existing `Planner`. A longitudinal
  integrator moves it along the planned route at the commanded acceleration.
- **Other vehicles:** replay `gt_actors.yaml`. The hazard does not react to the ego; state this as a limitation.
- **What the ego knows at each tick:**
  - *ego-only*: objects visible to the ego in the logged visibility labels;
  - *full sharing*: objects visible to any agent;
  - *oracle*: every object.
  - Visibility comes from the logged ego pose. Record how far the ego drifts from its logged position, and flag
    ticks where the drift exceeds 2 m.
- **Outcome per scene:** collision, minimum TTC, and when braking starts.
- **Braking settings, pre-registered in `DECISIONS.md` before any result is viewed:**
  - primary: the current planner;
  - sensitivity: emergency brake at 6 and 8 m/s².
- **Scenes:** all hazard scenes and benign twins of S1, S2 and S5.
- **Tests:**
  - benign twins and hazard-free oracle runs give 0 crashes;
  - one tick matches the open-loop `plan()`.

**A2. Decision rule (pre-registered):**
- *Benefit is real* if, in S2 hazard scenes, ego-only crashes minus full-sharing crashes is ≥ 3 of 19 and the paired
  bootstrap 95 % CI excludes 0, under the primary or the 6 m/s² setting.
- *Otherwise:* the tuning round also shifts timing toward hazards that are avoidable when seen early.

## Phase B: RQ1 concentration preview on the S2 pilot (CPU)
New file `idc_bench/analyze_rq12.py`. It imports `analyze_idc.concentration` rather than copying it.
- **Share of value:** the share of CNS held by IDC objects, redundant-critical objects and the rest. Shown as a
  Lorenz curve with a Gini coefficient, per type and by time to conflict.
- **Heuristic overlap:** AUROC and precision@k for each of the 4 heuristics against IDC, with scene bootstrap CIs,
  plus the share of IDC objects each heuristic misses.
- **RQ2 preview:** Shapley by peer placement mode and by number of peers. Diminishing returns: the best k-agent
  coalition value against k, from `coalition_cost`.
- **Output:** `results/idc_bench/E4_pilot/`. With 7 IDC scenes this is a preview, not a claim.

## Phase C: The one tuning round, then gate G2
Apply the 4 tuning items from the G1 report:
1. S5 occluder in the adjacent lane;
2. cross-street peer modes;
3. S1 offset [−1.0, 2.0] s;
4. a variant with OPV2V-class large-car occluders.

If A2 failed, also adjust timing. Then regenerate 20 hazard scenes and 20 benign twins per type, and run
validation, labels, A1 and B on them.

**Gate G2:**
- *Go:* at least 2 of the 3 types have IDC in ≥ 30 % of hazard scenes, and the A2 rule passes on the pooled IDC
  types.
- *Fallback:* a census + S2 analysis paper (RQ0, RQ1 on S2, closed loop, and Track M on S2). Phase D and Track M
  then shrink to S2.

Stop for the user's sign-off.

## Phase D: E4 full generation and labels, RQ1 + RQ2
- **Scenes:** the types that passed G2, plus S3 and S4 if they pass a small pilot first. Aim for 60–100 hazard
  scenes per type, each with a benign twin.
- **Hold-out:** one type and one map, kept for E8.
- **Disk:** about 0.6 GB per scene and 237 GB free, so about 350 scenes fit. Convert PCD to binary after labelling,
  or cap the count; decide from a measured size first.
- **Second planner for labels:** the brief already asks for two planners. Use **OpenCDA's behaviour planner**
  (in `tools/OpenCDA`; it is the planner OpenCDA-∞ uses) instead of only our IDM variant. Report label agreement,
  and make claims on agreed labels only.
- **Final analysis:** `analyze_rq12.py` on the full set: Lorenz, heuristic AUROC table, and Shapley by agent type
  and placement, with redundancy curves.

## Track M (new): state-of-the-art cooperative driving on our scenarios, live in CARLA (RQ3 + RQ4)
The question: do existing cooperative driving systems handle IDC situations, and does their perception AP predict
that?

- **M1. Setup and feasibility gate.**
  - Install MDrive in its own conda env; it shares our CARLA 0.9.12 Docker.
  - Download the checkpoints for CoDriving, `perception_swap_{fcooper, attfuse, disco, cobevt}`, and one
    single-agent baseline (TCP; UniAD if it fits).
  - Run one stock MDrive scenario and measure GPU memory and simulation speed on the 8 GB GPU.
  - Check that a hook can remove an object's points from shared LiDAR data (needed for M6).
  - *Gate:* CoDriving runs. If it does not fit, the fallbacks are a smaller batch or a rented GPU; ask the user.
  - CoLMDriver (LLM) is out of scope unless a GPU is rented.
- **M2. Scenario port.**
  - Write an adapter from our `scenarios/*.yaml` and `scenarios.py` role and trigger logic into MDrive's scenario
    format.
  - The hazard's trigger must key on the ego's live position (time to conflict), because the system drives the
    ego.
  - Keep benign twins.
  - Check how MDrive treats connected agents: are peers also driven by the system, or can they be sensing-only
    background cars? Record the choice in `DECISIONS.md`.
- **M3. Recording and labels.**
  - During each live run, also log `gt_actors` and per-agent LiDAR hits through our `recorder.py` hooks, so our
    labeler can mark IDC objects on the run actually driven.
  - Outcomes per run: collision, minimum TTC, braking onset compared with when the hazard is first visible to
    anyone, and route completion.
  - Each system runs in cooperative mode and ego-only (single-agent) mode.
- **M4. RQ3 inputs.**
  - For each perception-swap system: AP and IDC-Recall on the recorded run frames (open-loop), and crash rate and
    minimum TTC in the IDC scenes (closed loop).
  - These systems are added to the offline OpenCOOD models for the Kendall tau rankings.
- **M6. Check our IDC labels with a state-of-the-art planner** (answers "labels come only from our own planner").
  - Our labels stay from our planner: it re-implements PDM-Closed (nuPlan 2023 winner), and the Shapley
    attribution needs thousands of replans per frame, which only a fast planner can do.
  - For each IDC scene, CoDriving drives three times: (a) full sharing; (b) the IDC object's LiDAR points removed
    from the peers' shared data; (c) a random non-IDC object removed instead, matched in distance band.
  - *Labels hold* if (b) crashes clearly more than (c): paired bootstrap CI excluding 0.
  - Also run (d) sharing only the IDC object's points and compare it with full sharing and with ego-only. If (d)
    comes close to (a), the safety value of cooperation sits in IDC objects (RQ1 confirmed on a SOTA planner).
  - Feasibility, checked in M1: can points be removed from shared data through a hook on the sensor input, without
    editing MDrive/CoDriving code?
- **Standard live metrics** in every run, so our numbers compare with MDrive and OpenCDA-∞:
  - from MDrive: driving score, success rate, route completion;
  - shared by both: collision rate, time-to-collision.
- **M5. RQ4 in the loop.**
  - MDrive's communication delay (e.g. 100 / 300 ms).
  - Random peer dropout, and targeted dropout of the IDC object's sole-source peer, matched in count.
  - Report crash rate against impairment level.

## Track R3 (in parallel): offline OpenCOOD detector audit (RQ3 / E5)
1. **Released checkpoints first:** the OpenCOOD model zoo, HEAL, v2x-vit and Where2comm. For each one: does it
   load with this fork? Is its OPV2V test AP within 3 points of the published value? A model that fails either
   check is excluded.
2. **Train what is missing,** cheapest first. This needs the OPV2V train split (user blocker).
3. **Need ≥ 5 models in total.** The offline OpenCOOD models and the Track M perception swaps count separately,
   and the paper says which ranking each comes from.
4. **New file `idc_bench/metrics.py`:**
   - earliness: 3-frame persistence, median lead time, and the share detected ≥ 2 s before the conflict;
   - Kendall tau with bootstrap CIs;
   - bump-chart data;
   - a model-list driver in `run_bench.py`.
   - Tests: earliness flicker, and decision agreement = 1 on GT detections.
5. **E5 run:** all models, all scenes. Outputs are the Section 7 table and the bump chart: AP against IDC-Recall,
   earliness, detection-driven safety and (from Track M) closed-loop crashes.
6. **RQ3 headline, reframed after OpenCDA-∞:**
   - Ranking swaps are already known, so the claim becomes: **"Offline IDC-Recall and earliness predict closed-loop
     crashes; AP does not."**
   - Measure it per system, joining the offline metrics with the Track M crash rates: rank correlation (Kendall
     tau) with bootstrap CIs, and per-scene logistic regression of crash on IDC detected in time vs. AP.
   - A ranking swap alone is reported as consistent with OpenCDA-∞, not as new.

## Track R4 (after A1): offline impairments (RQ4 / E6)
New file `idc_bench/impairments.py`. It wraps `retrieve_base_data`; library code is not edited.
- **Latency:** peer data from k = 1, 2, 3, 5 frames earlier.
- **Packet loss:** drop 10 / 30 / 50 % of each peer's points before voxelisation. This is a stated proxy for
  feature loss.
- **Random dropout:** p = 0.1 / 0.3 / 0.5.
- **Targeted sole-source dropout:** matched in count to random dropout.
- **Pose noise:** the existing `--noise` levels.
- **CLI:** `run_bench.py --impair … --level …`.
- **Tests:**
  - targeted dropout removes exactly the sole source (brief §11.7);
  - latency of k = 0 gives identical dumps.
- **E6 run:** the 3–4 most interesting models. Outputs are the slopes and the slope ratios against AP.

## Order and dependencies
- **Do first, together:**
  - A0–A2, then B;
  - M1, the feasibility check;
  - R3 step 1, finding checkpoints;
  - OpenCDA-∞ is recorded here, not in the brief (briefs are kept verbatim); it goes into the paper's
    related work.
- **Then:** C and the G2 sign-off.
- **After G2:** D, M2–M5, R3 steps 2–6, and R4. R4 can start any time after A1.

## Blockers needing the user
- **OPV2V train split** (UCLA Box, browser download): needed to train missing models and CoAlign's stage-1 model.
- **CoAlign stage-1 checkpoint** (ask the authors): needed for box alignment on generated scenes.
- **DAIR-V2X access and V2XSet** (dead link): needed for the rest of the census.
- **GPU:** whether to rent a larger one if CoDriving does not fit in 8 GB.

## Practical (from the handoff)
- **Conda envs:** `coalign` for models, labels and analysis; `opencda` (py3.7) for the CARLA client; a new `mdrive`
  env for Track M.
- **CARLA:** `docker run -d --rm --name carla912 --gpus all --net=host carlasim/carla:0.9.12 /bin/bash ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000`.
  Stop it when idle.
- **Data:** `data/idc_bench/pilot_s`, `pilot_plain`, `data/deepaccident/val`.
- **Results:** `results/idc_bench/<phase>/`. Run `research/sync_results.sh` before committing.
- **Commits:** no Claude co-author line; ask before commits and pushes.

## Verification
- Unit tests in `idc_bench/tests/` for closed-loop consistency, earliness flicker, decision agreement on GT,
  targeted dropout and zero latency. The v1 tests must still pass.
- **Closed loop:** 0 crashes on benign twins and in oracle hazard-free runs. Speed and distance plots for 3 scenes.
- **Track M:** each stock MDrive scenario reproduces the published CoDriving score within its reported spread before
  our scenarios are used. Each ported benign twin gives no crash for the oracle-perception rule baseline.
- **Impairments:** per-impairment peer point counts before and after. AP must not rise with impairment level.
- **G2:** stop for sign-off, as at G1.
