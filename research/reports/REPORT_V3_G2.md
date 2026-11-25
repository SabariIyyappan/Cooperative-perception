# v3 G2: pilot audit of cooperative perception models on IDC scenes

Date: 2026-11-15. Branch `idc-v3`. Brief: `research/briefs/implementation_v3.md` §8, gate G2.
- **Data:** v3 pilot suite (see `REPORT_V3_G1.md`).
- **Raw results:** `results/idc_v3/P3/metrics_models/` (8 models, grouped by condition, template, family, occluder,
  connected occluder and town) and `results/idc_v3/P3/metrics_robust/` (23 runs including impairments).
- **Confidence intervals:** 95 % scene-bootstrap intervals in brackets (2,000 resamples; 500 for the impairment
  table).

**IDC car:** hidden from the ego (fewer than 3 ego LiDAR points), seen by exactly one connected peer, and interacting
with the ego within 4 s. It is the C1 condition.

![AP vs IDC recall](v3_ap_vs_idc_recall.png)

## Verdict: pass

The goal was to show, on purpose-built scenes, three things:
1. CP models detect IDC cars worse than AP suggests.
2. AP hides this.
3. IDC metrics expose it and can rank models differently.

All three hold, with one qualification: clean CoAlign is the exception for point 1.

## 1. IDC cars are 0.55 % of objects, so AP cannot see them

- **IDC share:** 52 IDC events and 0.55 % of all ground-truth objects. Even at zero IDC recall, AP would hardly move.
- **AP by scene condition:** CoAlign scores AP@0.7 0.695 on C1 scenes and 0.699 on C5 scenes (no IDC). Every other
  model shows the same pattern.
- **Removing the IDC information:** dropping exactly the one peer that sees V costs CoAlign 0.6 AP points
  (0.712 → 0.706). IDC recall falls from 0.81 to 0.05.

## 2. Models detect IDC cars worse than their overall recall

Clean suite, all 176 scenes. Recall at IoU 0.5.

| Model | AP@0.7 | Recall, all objects | Peer-only recall | IDC recall @ IoU 0.5 | IDC recall @ 2 m | IDC-AP @ IoU 0.5 | Median lead (s) |
|---|---|---|---|---|---|---|---|
| CoAlign w/o BA | 0.712 [.68–.74] | 0.840 | 0.653 | 0.810 [.73–.88] | 0.810 [.73–.88] | 0.229 | 3.9 |
| HEAL CoBEVT | 0.601 [.57–.63] | 0.739 | 0.369 | 0.584 [.51–.66] | 0.826 [.75–.89] | 0.158 | 3.4 |
| HEAL AttFuse | 0.566 [.53–.60] | 0.729 | 0.305 | 0.355 [.23–.48] | 0.726 [.62–.83] | 0.030 | 2.4 |
| HEAL DiscoNet | 0.566 [.53–.60] | 0.725 | 0.325 | 0.359 [.24–.49] | 0.813 [.72–.89] | 0.044 | 2.5 |
| HEAL F-Cooper | 0.558 [.53–.59] | 0.717 | 0.360 | 0.444 [.31–.57] | 0.969 [.94–1.0] | 0.077 | 2.4 |
| CoAlign ego-only | 0.529 | 0.627 | 0.066 | 0.033 | 0.056 | 0.000 | 2.2 |
| AttFuse ego-only | 0.516 | 0.677 | 0.027 | 0.035 | 0.054 | 0.000 | 2.2 |
| CoBEVT ego-only | 0.480 | 0.562 | 0.037 | 0.016 | 0.027 | 0.000 | 2.0 |

**How far below overall recall IDC recall falls:**
- The four HEAL models detect the IDC car at IoU 0.5 only 36–58 % of the time, against 72–74 % for all objects.
- Their IDC recall tracks their peer-only recall (0.31–0.37). The failure is the general weakness of peer-only
  objects in these models, and IDC cars are the safety-critical subset of that.
- Clean CoAlign is the exception: IDC recall 0.81 against 0.84 overall.
- Ego-only models find 2–4 % of IDC cars. Those detections come from frames where a few points still reach the ego.

**What the 2 m centre-distance criterion adds:**
- Measured by centre distance, HEAL models find 73–97 % of IDC cars, so they *know something is there*.
- Most of their boxes miss IoU 0.5 because the heading is wrong (section 6).
- The gap is largest in the X family (crossing traffic) and the T family (left turns), where V crosses the ego's
  view:

| Family (scenes) | X (58) | T (28) | M (19) | L (30) | R (20) | P (21) |
|---|---|---|---|---|---|---|
| AttFuse IDC recall @ IoU 0.5 | 0.09 | 0.26 | 0.32 | 0.91 | 0.92 | 0.75 |
| F-Cooper IDC recall @ IoU 0.5 | 0.20 | 0.34 | 0.36 | 1.00 | 0.88 | 1.00 |
| CoAlign IDC recall @ IoU 0.5 | 0.72 | 0.87 | 0.81 | 0.98 | 1.00 | 0.72 |

**IDC-AP:**
- IDC-AP (AP over IDC frames, counting only the IDC car as ground truth) is low for every model, at 0.03–0.23.
- Its precision includes every false positive in those frames, so it measures how well the IDC car stands out from
  the clutter.

## 3. The rankings disagree

| Rank | By AP@0.7 | By IDC recall @ 2 m | By IDC recall @ IoU 0.5 |
|---|---|---|---|
| 1 | CoAlign 0.712 | **F-Cooper 0.969** | CoAlign 0.810 |
| 2 | CoBEVT 0.601 | CoBEVT 0.826 | CoBEVT 0.584 |
| 3 | AttFuse 0.566 | DiscoNet 0.813 | **F-Cooper 0.444** |
| 4 | DiscoNet 0.566 | CoAlign 0.810 | DiscoNet 0.359 |
| 5 | F-Cooper 0.558 | AttFuse 0.726 | AttFuse 0.355 |

**The clearest reversal is between F-Cooper and CoAlign:**
- By AP, CoAlign beats F-Cooper: 0.712 [.68–.74] against 0.558 [.53–.59].
- By IDC recall at 2 m, F-Cooper beats CoAlign: 0.969 [.94–1.0] against 0.810 [.73–.88].
- Both pairs of intervals are disjoint.
- F-Cooper is last by AP and first at warning that something is there.

**Kendall τ against the AP@0.7 ranking (8 models):**
- IDC recall @ 2 m: 0.57 [0.36–0.79]
- IDC-AP @ 2 m: 0.71 [0.50–0.86]
- IDC recall @ IoU 0.5: 0.79 [0.71–1.0]

All three are below 1, so the IDC metrics rank the models differently from AP.

## 4. Matched conditions: what drives the failure

Recall of the conflict car V at IoU 0.5, counted in the frames where V's label is each condition:

| Model | C1 one peer sees V | C2 two peers see V | C3 ego sees V | C4 hidden, not interacting |
|---|---|---|---|---|
| CoAlign | 0.81 | 0.98 | 0.93 | 0.68 |
| CoBEVT | 0.58 | 0.73 | 0.90 | 0.54 |
| AttFuse | 0.36 | 0.52 | 0.92 | 0.52 |
| DiscoNet | 0.36 | 0.54 | 0.93 | 0.47 |
| F-Cooper | 0.44 | 0.45 | 0.88 | 0.61 |
| CoAlign ego-only | 0.03 | 0.04 | 0.92 | 0.03 |

- **C3 vs C1 (hiddenness):** when the ego sees V, every model, including ego-only, finds it about 90 % of the time.
  Hiddenness causes the drop.
- **C2 vs C1 (single source):** a second peer that sees V raises recall for CoAlign (+17 points), CoBEVT (+15),
  AttFuse (+17) and DiscoNet (+18), but not for F-Cooper. Single-source information is the weak point.
- **C4 vs C1 (interaction):** a hidden car that does not interact is detected about as poorly as an interacting
  one. Detectors cannot know about interaction, so the interaction condition does not change detection. It is what
  makes the miss matter, and it is what the criticality-weighted AP and the IDC metrics weight.
- **C5:** V never interacts, so these scenes have no IDC events. Their AP equals the C1 scenes' AP (section 1).
- **Caveat:** the C2–C4 cells use the scenes available per template. M1 has no C3; T1 has no C2 or C4 (G1 report).

**Connected occluder:**
- When the occluder is itself a connected car (28 scenes), CoAlign's IDC recall is 0.70, against 0.83 when it is
  not. CoBEVT shows 0.45 against 0.61.
- The other models do not differ.

## 5. Robustness: impairments hit IDC recall many times harder than AP

All rows are CoAlign w/o BA on the clean suite plus one impairment.

| Impairment | AP@0.7 | Δ AP | IDC recall @ IoU 0.5 | Δ IDC recall |
|---|---|---|---|---|
| none | 0.712 | | 0.810 | |
| pose noise σ 0.2 m | 0.660 | −0.05 | 0.718 | −0.09 |
| pose noise σ 0.4 m | 0.613 | −0.10 | 0.465 | −0.35 |
| pose noise σ 0.8 m | 0.578 | −0.13 | 0.189 | −0.62 |
| latency 1 frame | 0.638 | −0.07 | 0.661 | −0.15 |
| latency 2 frames | 0.590 | −0.12 | 0.258 | −0.55 |
| latency 5 frames | 0.556 | −0.16 | 0.166 | −0.64 |
| packet loss 50 % | 0.688 | −0.02 | 0.734 | −0.08 |
| random peer drop 50 % | 0.634 | −0.08 | 0.416 | −0.39 |
| drop one random peer | 0.706 | −0.01 | 0.248 | −0.56 |
| drop the one peer that sees V | 0.706 | −0.01 | 0.052 | −0.76 |

- **Latency and pose noise:** at 2 frames of latency, or 0.4 m of pose noise, CoAlign keeps 83–86 % of its AP but
  only 32–57 % of its IDC recall.
- **Peer drop:** losing a single peer is invisible to AP and removes most IDC detections.

## 6. Box check: three HEAL models turn peer-only boxes by the peer's angle

Added 2026-11-25. Every detection within 2 m of a car, at score ≥ 0.2, compared with the true box. Heading is the
box's long axis, so the error is in 0–90°.

**On the v3 suite:**
- Centre and size are right for every model. Among IDC hits, the median centre error is 0.2–0.7 m, and length and
  width errors are under 0.25 m.
- Only the heading is wrong, and only for cars that one peer sees. Cars the ego sees get the right heading in every
  model (median ≤ 3°).

Median heading error of single-peer cars (IDC cars on the v3 suite; cars seen by exactly one peer and not by the ego
on OPV2V test), by how far the witness peer is turned relative to the ego:

| Dataset, peer angle | F-Cooper | AttFuse | DiscoNet | CoBEVT | CoAlign |
|---|---|---|---|---|---|
| v3, 0–20° | 1.5° | 1.9° | 1.7° | 2.0° | 1.4° |
| v3, 20–70° | 47° | 42° | 52° | 21° | 6° |
| v3, 70–90° | **87°** (85 % > 45°) | **88°** (95 %) | **87°** (92 %) | 3° (0 %) | 2° (0 %) |
| OPV2V test, 0–20° | 2.6° | 2.4° | 2.5° | 2.1° | 1.7° |
| OPV2V test, 20–70° | 29° | 26° | 27° | 8° | 6° |
| OPV2V test, 70–90° (n = 11–17) | **77°** (76 %) | **75°** (82 %) | **74°** (56 %) | 3° (0 %) | 2° (0 %) |

**Reading:**
- For F-Cooper, AttFuse and DiscoNet, the heading error is about the angle between the witness peer and the ego.
  The peer's features are placed correctly on the ego's map, but the box heading is decoded in the peer's frame.
- **A model issue, not our scenes.** The same happens on OPV2V test (HEAL native dumps from S2 E5).
- **Not our transform either:**
  - box positions are right;
  - HEAL's pairwise transform equals the logged poses (`REPORT_S2_idc_bench_G2_final.md` R3);
  - CoBEVT, run through the same pipeline, is right.
- **Why AP misses it:** on OPV2V test only 11–17 of about 1,000 single-peer cars have a witness turned more than
  70°, and most cars are also seen by the ego.
- **Effect on the results:**
  - F-Cooper's IDC recall of 0.97 at 2 m is real: the location is right.
  - On crossing streets, most of those boxes point along the ego's lane, so a planner would predict the wrong path.
  - This explains most of the X and T family drop in section 2.
  - Among the models tested, CoAlign is the best choice and CoBEVT the second.

Scripts: `results/idc_v3/P3/boxcheck/{boxcheck,peeryaw,opv2v_yaw}.py` (run in the `coalign` env).

## Limits

- **Absolute AP:** CoAlign scores AP@0.7 0.786 on plain v3 scenes against 0.915 on OPV2V, so absolute AP is not
  comparable to OPV2V (G1). All comparisons here are within the suite.
- **Pilot size:** 176 scenes and 52 IDC events. Per-template and per-family cells are small (3–9 C1 scenes each).
  The full splits (brief Phase 4) need HPC.
- **Earliness:**
  - The "early" share uses a 2 s threshold, which most fusion models clear easily, so it separates models weakly.
    Its τ against AP is 0.91.
  - The median lead time is the better earliness measure: CoAlign 3.9 s, CoBEVT 3.4 s, the other fusion models
    about 2.4 s, ego-only about 2.1 s.
- **Not tested:**
  - Late fusion: dropped, because it has no published LiDAR-only AP.
  - The impairments ran on CoAlign only, because they are wired into `run_bench.py` and not into HEAL's pipeline.
- **IoU vs centre distance for HEAL:** explained in section 6. It is a heading error of three checkpoints on cars
  seen by a turned peer, confirmed on OPV2V test.

## Next

Phase 4 (full splits) and Phase 6 (training) need HPC or an external drive. Before Phase 4:
- vary the C3 and C4 retries (G1);
- add heading error of IDC hits as a metric in `metrics_v3.py` (section 6);
- find why CoBEVT and CoAlign handle turned peers and the other three HEAL models do not.
