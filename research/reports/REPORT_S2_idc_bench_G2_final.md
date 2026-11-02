# S2 report: IDC benchmark after G1 — gate G2, pooled S2, R3 audit, E6 impairments, M1 (plan PLAN_S2_RQ1_RQ4)

Date: 2026-11-02 · Plan: `research/plans/PLAN_S2_RQ1_RQ4.md` · Branch `idc-bench` · Decisions log:
`CoAlign/opencood/tools/idc_bench/DECISIONS.md` (§8–§13) · Previous report: `REPORT_S2_idc_bench_G1_pilot.md`

IDC = *irreplaceable decision-critical* object: losing it makes the ego's plan unsafe, and exactly one peer sees it.

## Verdict: **audit framing** (RQ1/RQ2 concentration + RQ3/RQ4 fragility lead; no large crash-reduction claim)

| Question | Result | Reading |
|---|---|---|
| Is IDC common? (pooled S2, §12) | **14 of 97 valid hazard scenes = 14 % [7, 22]**; 0 of 89 benign twins. Speed has no clear effect: slow − tuned = +4 points [−11, +21]. S1 and S5: 0 IDC after tuning. | §12 mapping (≈15 %) → audit framing |
| Does sharing prevent crashes? (A2, closed loop) | Ego-only 11 vs full sharing 6 vs oracle 4 crashes (diff 5 [1, 10]); rule needs ≥ 15.3. **0 crashes in every mode** with 6 or 8 m/s² braking. | **A2 fails.** The benefit is real but small and exists only with soft braking |
| Is value concentrated? (RQ1) | Gini **0.99**; the top 1 % of shared objects hold 97 % of cooperative value; IDC objects hold **64 % [33, 82]**. | Strong |
| Which cheap cue finds IDC? (RQ1) | AUROC: time-to-path (inv_ttc_path) **0.89 [0.76, 0.98]**, distance 0.87, route-relative 0.80, plain inverse TTC 0.55. | Strong; path-aware TTC is the baseline to beat |
| Which peers matter? (RQ2) | Peers placed **behind the hazard** carry 100 % of positive Shapley value; follow-ego and queue peers 0. | Strong (by construction of S2) |
| Does AP predict IDC detection? (RQ3) | Models with equal AP differ widely on peer-only / IDC objects (CoAlign 0.66 AP, IDC recall 0.48; HEAL CoBEVT 0.66 AP, IDC recall 0.03). Kendall τ(AP, IDC recall) = 0.72 over 7 models. | Real but small-n (20 IDC objects) |
| How fragile is IDC detection? (RQ4/E6) | **0.1 s latency: AP −7 %, IDC recall 0.75 → 0.11.** Pose noise 0.2 m: AP −4 %, IDC recall 0.75 → 0.30. | Strongest new result |
| Can a SOTA cooperative driver run here? (M1) | CoDriving completes MDrive precrash A (score 100, no collisions) and drives our ported S2 scene; peak GPU 7.8 / 8 GB; 16× slower than real time; CPU at its 100 °C limit. | Gate passes; large live studies need a bigger machine |

## What was run (after G1)

- **Phase A — closed-loop log replay** (`closed_loop.py`): ego replans every 0.1 s with our PDM-Closed planner; other
  actors replay the log; ego-only / full sharing / oracle knowledge; three braking settings pre-registered (§8).
- **Phase B — RQ1/RQ2 analysis** (`analyze_rq12.py`): value concentration, heuristic AUROC, Shapley by peer placement.
- **Phase C — one tuning round + gate G2** (§10): 20 hazard scenes + twins per type; G2 **failed** (S2 3/19 and
  occluder-variant 3/19 IDC scenes, S1/S5 0/18; A2 diff 1). The user chose to finish all shared steps before deciding
  scope.
- **S2 scale-up at two speeds** (§12): seeds 201–220 × 4 specs with twins; pooled with the tuned round.
  All scene LiDAR converted to binary PCD (bit-exact; disk 86 % → 78 %).
- **Track R3** — HEAL AttFuse, F-Cooper, DiscoNet, CoBEVT through **HEAL's own pipeline** (MDrive's runner has a
  transposed pairwise transform, §11), plus CoAlign w/o BA, on the pilot scenes.
- **Track R4 / E6** — CoAlign w/o BA under pose noise, latency, packet loss, random peer dropout and targeted
  sole-source dropout (`impairments.py`, wraps `retrieve_base_data`; no library edits).
- **Track M / M1** — MDrive in the `tcp_codriving` env against our CARLA 0.9.12 Docker.

## Pooled S2 (97 valid hazard scenes, 19 scenes excluded by validation)

| Spec | Hazard scenes | IDC scenes | Share [95 % CI] |
|---|---|---|---|
| s2_crossing (tuned speeds) | 34 | 4 | 12 % [3, 24] |
| s2_crossing_occ_opv2v (OPV2V-class occluders) | 34 | 5 | 15 % [3, 26] |
| s2_crossing_slow | 14 | 2 | 14 % [0, 36] |
| s2_crossing_occ_opv2v_slow | 15 | 3 | 20 % [0, 40] |
| **All** | **97** | **14** | **14 % [7, 22]** |

Per frame, sharing lowers the at-fault plan rate by about 1 point (s2_crossing 7.6 % → 6.4 %, CI [0.1, 2.5]); per
scene it does not (ego-only 35 % vs full sharing 38 % of scenes contain an at-fault plan). IDC is concentrated 2–4 s before the conflict
(no IDC frame in the 1–2 s bin).

### Closed loop (A2)

| Braking | Scenes | Crashes ego-only | Full sharing | Oracle | Diff [95 % CI] | Rule (≥ 15.3, CI > 0) |
|---|---|---|---|---|---|---|
| Primary (current planner) | 97 | 11 | 6 | 4 | 5 [1, 10] | fail |
| Emergency brake 6 m/s² | 97 | 0 | 0 | 0 | 0 | fail |
| Emergency brake 8 m/s² | 97 | 0 | 0 | 0 | 0 | fail |

Benign twins: 0 hazard at-fault crashes in every mode. Full sharing knows the hazard earlier (median TTC when first known 5.4 s vs 3.4 s ego-only), but a firm brake
rescues the ego-only plan as well.

## R3 — offline detector audit

**Validity on OPV2V test** (our scoring, 140.8 × 40 m): AttFuse AP@0.7 0.789 vs published 0.794 (same range: pass).
CoBEVT 0.839, DiscoNet 0.780, F-Cooper 0.669 — published values exist only for 102.4 × 102.4 m (lower), ranking order
matches.

**Our scenes** (pilot set; IoU 0.7 unless noted):

| Model | AP@0.7 | IDC recall (all 31; S2 in-range n = 20 in brackets) | Sole-source recall (S2 hazard) | Peer-only recall, S0 measure, IoU 0.5 |
|---|---|---|---|---|
| CoAlign ego-only | 0.42 | 0.00 | 0.07 | 0.09 |
| **CoAlign fusion (w/o BA)** | **0.66** | **0.48** (0.75) | **0.33** | **0.64** |
| HEAL AttFuse ego-only | 0.55 | 0.00 | 0.00 | 0.03 |
| HEAL AttFuse | 0.59 | 0.00 | 0.04 | 0.24 |
| HEAL CoBEVT | 0.66 | 0.03 | 0.03 | 0.35 |
| HEAL DiscoNet | 0.53 | 0.00 | 0.06 | 0.23 |
| HEAL F-Cooper | 0.51 | 0.00 | 0.04 | 0.25 |

**Debugging the HEAL gap (not a bug):**
1. HEAL's pairwise transform on our scenes equals the transform from the logged poses (difference ≈ 1e-14).
2. Peer and ego scans align to 0.05–0.14 m (median nearest neighbour) when the peer is within 30 m — as good as
   OPV2V (0.15–0.20 m). The recorder's poses are fine.
3. Control on OPV2V test with the same pipeline: HEAL peer-only recall **0.61–0.69** (IoU 0.5) vs 0.21 ego-only, so
   peer data does reach the models.
4. On our scenes it drops to 0.23–0.35; CoAlign (trained with pose noise) keeps 0.64. → a real generalization gap
   of the HEAL checkpoints on new scenes.

Open: the idc_bench sole-source class (S2 hazards) and the S0 peer-only class give different levels (0.04 vs 0.24 for
AttFuse); not yet reconciled object by object. Rank statistics rest on 20–31 IDC objects from a few hazard events.

## E6 — impairments (CoAlign w/o BA, S2 pilot hazard scenes)

| Impairment | AP@0.7 | IDC recall (n) | Sole-source recall | Hazard recall |
|---|---|---|---|---|
| None | 0.744 | **0.75** (20) | 0.33 | 0.90 |
| Pose noise σ 0.1 / 0.2 / 0.4 / 0.8 | 0.732 / 0.711 / 0.673 / 0.636 | 0.60 / **0.30** / 0.10 / 0.00 | 0.29 / 0.18 / 0.12 / 0.08 | 0.89 / 0.87 / 0.80 / 0.76 |
| Latency 1 / 2 / 3 / 5 frames | 0.693 / 0.578 / 0.581 / 0.542 | **0.11** / 0.00 / 0.00 / 0.00 | 0.16 / 0.06 / 0.03 / 0.05 | 0.79 / 0.74 / 0.77 / 0.78 |
| Packet loss 10 / 30 / 50 % | 0.739 / 0.729 / 0.718 | 0.70 / 0.75 / 0.65 | 0.31 / 0.25 / 0.19 | 0.90 / 0.89 / 0.88 |
| Random peer dropout 10 / 30 / 50 % | 0.727 / 0.688 / 0.640 | 0.70 / 0.70 / 0.45 | 0.32 / 0.27 / 0.19 | 0.88 / 0.85 / 0.81 |
| Targeted sole-source dropout | 0.740 | 0.00 | 0.29 | 0.87 |
| Count-matched random dropout | 0.741 | 0.00 | 0.29 | 0.87 |

- IDC recall collapses under latency and pose noise while AP barely moves: the impairments that shift a peer's
  geometry destroy exactly the objects that matter; thinning the points (packet loss) does not.
- **Targeted vs random is uninformative here:** 20 of the 31 IDC frames have a single peer, so the count-matched
  random draw removes the same peer. A valid control needs scenes with ≥ 2 peers in range.

## M1 — MDrive / CoDriving feasibility

| Run | Outcome |
|---|---|
| MDrive precrash scenario A, CoDriving, 2 egos | Completed: route completion 99.7 % / 100 %, driving score 100, no collisions, 24 s game time in 400 s |
| Our S2 crossing seed 3 (ported), CoDriving, 5 egos | Loads and drives (447 frames); stopped by the thermal guard (CPU 99 °C for 3 min) |
| S2 benign twin; AttFuse perception swap (×2) | Not run (CARLA stopped by the guard) |

Peak GPU 7.8 of 8 GB. MDrive drives every connected car of our scene with the planner; whether peers stay
sensing-only is an M2 design question. Local fixes needed to run MDrive here are listed in DECISIONS §13.

## What this supports in a paper

- **Claims with good support:** cooperative safety value is extremely concentrated (RQ1); a path-aware TTC cue
  recovers most of it (RQ1 baselines); only peers placed beyond the occluder matter (RQ2); IDC detection is far more
  fragile than AP under latency and pose error (RQ4).
- **Claims to frame carefully:** model rankings by AP vs IDC recall (RQ3; 20 IDC objects); HEAL's generalization gap.
- **Not supported:** a large crash reduction from sharing (A2 fails; firm braking removes all crashes), IDC in
  left-turn (S1) or cut-in (S5) layouts.

## Pending / not done

- Reconcile the sole-source vs S0 peer-only classes for HEAL (object-by-object).
- Multi-peer scenes for a valid targeted-dropout control.
- The remaining M1 smoke runs and all of M2–M6 (need a cooler / larger GPU machine).
- OPV2V train split (not downloaded): no new models trained; ranking uses released checkpoints only.

## Where things are

- Code: `opencood/tools/idc_bench/` — `closed_loop.py`, `analyze_rq12.py`, `metrics.py`, `impairments.py`,
  `run_bench_heal.py`, `pcd_to_binary.py`, `to_mdrive.py`, scenario specs, `tests/`.
- Small results: `research/results/idc_bench/` (`S2_pooled/`, `E5/native/`, `E6_s2/`, `C_tuned/`, `M1/`).
  Large outputs (pickles, scenes) stay in `../results` and `../data`.
- Run scripts: `results/idc_bench/run_next.sh`, `run_R3_native.sh`, `M1/run_M1.sh`, `thermal_guard.sh`.
