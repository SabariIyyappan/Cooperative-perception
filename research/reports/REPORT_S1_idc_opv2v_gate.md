# S1 report: IDC gate on OPV2V (brief v1, Phases 1–2)

Date: 2026-10-24 (E1/E6 updated the same day: connected cars' bodies excluded from counts and recall) · Brief: `research/briefs/implementation_v1.md` · Branch `idc-gate` · Pre-registration and all judgement calls: `CoAlign/opencood/tools/idc/DECISIONS.md`

## Verdict

**Pivot away from OPV2V. The hypothesis is not refuted, but it cannot be tested on this dataset.**

Under the pre-registered setting, OPV2V test contains **2 IDC instances** (2 events) among 2,165 sole-source objects in
1,690 frames. All 13 robustness variants give 0–4, including a run with every threshold relaxed at once (0). The
cause is how far away the objects are, not a threshold choice. Objects that only one peer sees have median distance
77 m (10th percentile 48 m); only 50 of 2,165 are within 30 m. In a 2–4 s plan they almost never matter: removing
them changes the plan in 4 cases. At the frame level, cooperation has no measurable oracle safety value. Plans made
from the ego's view alone and plans made from the full cooperative scene have the same ground-truth at-fault
collision rate (3.7 % vs 3.7 %), and cooperation lowers the ground-truth cost in only 4 of 1,627 frames.

By the doc's rules (Section 9), H1 is at **kill level on OPV2V**: near zero after relaxing thresholds. H2–H4 cannot be
evaluated. That is two or more Kill rows, which means **stop and report, not a CVPR paper on OPV2V**. Before
dropping the idea, the prescribed pivot is to datasets with staged safety-critical occlusions (see "Next steps").

Two results are robust and worth keeping (details below):
1. **Sole-source recall falls 3.2–6.6× faster than AP under pose noise**, with every CI lower bound ≥ 2.4.
2. **Correction to S0 (visrecall, formerly "RQ1"):** 40 % of S0's "peer-only" objects were the ego's own body.

## Gate table

| Check | Result | Row |
|---|---|---|
| H1 existence | 2 instances / 2 events (needed: a few hundred and ≥ 30 events). Variants 0–4. | **Kill (OPV2V)**, pivot to other data |
| Planner sanity | Full-scene GT at-fault rate 3.7 %, or 1.1 % after excluding 45 frames where the logged ego itself fails the same check. Ego-only rate 3.7 %, difference 0.0 [0.0, 0.0]. | **Kill row by the letter.** The cause is that cooperation changes nothing, not a broken planner (see sanity notes) |
| H2 not a heuristic | Not evaluable: 2 positives (AUROCs 0.37–0.85, meaningless at n = 2) | n/a |
| H3 concentration | Trivially "concentrated": only 10 shared objects have positive CNS, so the top 1 % holds 100 %. The ego-visible null is just as concentrated (99.9 %). Not informative. IDC hold 0 % of the positive shared CNS. | n/a (fails the null check) |
| H4 hidden by AP | IDC-Recall undefined: both IDC instances lie outside the detector's GT range (n = 0). Sole-source surrogate: see E6. | n/a for IDC; strong for sole-source |
| E5 stability | Jaccard of 2-element sets: 0–1. Meaningless at this size. | n/a |

## E1 Existence and planner sanity (primary setting)

| Count | Value |
|---|---|
| Frames labelled (≥ 3 s future) / dropped | 1,690 / 480 |
| Objects (frame × object, connected cars' bodies excluded) | 27,054 |
| ego_visible / unavailable / sole_source / multi_source | 21,787 / 1,486 / 2,165 / 1,616 |
| sole_source non-CAV / multi_source non-CAV | 2,165 / 1,616 |
| sole_source plan-changing / safety-critical / IDC | 4 / 2 / 2 |
| redundant-critical | 1 |
| ego_visible safety-critical (for scale) | 18 |
| failed frames (full plan at fault on GT) | 63, of which 45 also fail for the logged ego |

Distance of non-CAV objects to the ego (q10 / median / q90): ego-visible 11 / 35 / 70 m; **sole-source 48 / 77 / 125 m**;
multi-source 38 / 65 / 122 m. Sole-source objects with constant-speed path TTC < 4 s: 6 instances (one object).

Planner sanity (95 % scenario-bootstrap CI):

| Metric | Value |
|---|---|
| Full-scene GT at-fault rate | 3.7 % [0.7, 8.3] |
| Ego-only GT at-fault rate | 3.7 % [0.6, 8.4] |
| Decision mix (full scene) | brake 13 %, slow 51 %, proceed 36 % |
| Frames with a virtual stop line | 15 % |
| Frames where the plan reaches the straight path extension | 10 % |
| Frames where cooperation lowers GT cost | 0.24 % |

Sanity notes:
- **Failures are mostly data artifacts.** 37 of the 63 come from one object in `2021_08_18_19_48_05`, whose box
  overlaps the logged ego's box even without inflation (a very close cut-in). Others are adjacent-lane cars that
  "collide" only because of the 0.5 m inflation, which the logged CARLA ego would fail too.
- The rest are **real IDM limits**: a slow lead car about 5 m ahead, with deceleration capped at 3 m/s² (PDM's
  value).
- **Unit tests:** the planner brakes for a stopped car, proceeds on an empty road, does not brake hard for a far
  crossing car, and is never at fault when rear-ended while stopped. About 500 plan changes come from ego-visible
  objects. So the planner does react to nearby objects.

## E2–E5

- **E2** (`phase1/e2_heuristics.csv`): 2 positives among 2,091 sole-source candidates. No conclusion possible.
- **E3** (`phase1/e3_concentration.csv`, `fig_e3_lorenz.png`): shared objects: 10 with positive CNS, total 0.53;
  ego-visible: 281, total 27.0. Cooperation's oracle value is about 2 % of the value of what the ego already sees.
  Summed over frames, value of cooperation = −1.6: seeing more objects makes the planner more cautious, which costs
  progress.
- **E4** (`phase1/e4_attribution.csv`): mean Shapley per peer is about 0 in every distance band, slightly negative
  for peers 20–40 m away. The 2 IDC instances are in 2-agent frames.
- **E5** (`phase1/e5_stability.csv`): IDC counts per variant:

| Variant | IDC | Variant | IDC |
|---|---|---|---|
| primary | 2 | oracle prediction | 2 |
| τ = 1 / τ = 10 | 3 / 2 | IDM-only planner | 1 |
| ray-cast labels | 0 | TTC rule "ahead" | 2 |
| horizon 2 s / 4 s | 0 / 0 | no virtual stop lines | 2 |
| TTC 1.0 / 2.0 s | 0 / 0 | CAVs not known via V2X | 4 |
| inflation 0.3 / 0.8 m | 2 / 2 | **all relaxed** (τ 1, 4 s, TTC 2 s, CAVs, no stop lines) | **0** |

The 2 primary instances (object 335, about 85 m away) are borderline: TTC 1.5 s with the object vs 1.2–1.4 s
without, and **negative** CNS. See `phase1/fig_cases/`.

## E6 Sole-source fragility (Phase 2, S0 dumps, IoU 0.7)

| Mode | AP σ 0 → 0.8 | Recall, all | Recall, sole-source | Sole-source slope / AP slope [95 % CI] |
|---|---|---|---|---|
| CoAlign (BA) | 0.911 → 0.832 | 0.916 → 0.850 | **0.597 → 0.320** | **3.5 [2.6, 5.3]** |
| Fusion w/o BA | 0.913 → 0.751 | 0.918 → 0.776 | **0.609 → 0.097** | **3.2 [2.4, 4.6]** |
| Ego only | 0.739 | 0.796 | 0.103 | — |

At IoU 0.5 the ratios are 6.6 [5.0, 10.7] (BA) and 6.0 [4.5, 9.0] (noBA). Recall excludes connected cars' bodies (1,004 sole-source objects inside the detection range); AP is the library's standard score. Under σ = 0.8 without alignment,
sole-source recall falls to the ego-only level: the cooperative benefit for these objects is gone, while AP still
reads 0.75. Figure: `phase2/fig_e6_ap_vs_idc_iou0.7.png`.

## E7 Detection-driven driving (Phase 2)

Plans built from each model's detections (score ≥ 0.2), evaluated on ground truth, 1,690 frames. **Corrected
2026-10-25:** the first version treated the ego's own detected body as an obstacle (fusion detects it, because the
library GT contains it). See `phase2_e7fix/`.

| Mode | GT at-fault rate, every σ |
|---|---|
| Ego only | 3.85 % [0.6, 8.4] |
| CoAlign / fusion w/o BA | 3.79 % [0.6, 9.0] |

On OPV2V, cooperation does not measurably change the driving outcome, and the rate does not change with pose noise
at all, even though AP drops to 0.75.

## Correction to S0 (visrecall, formerly "RQ1")

S0's ground truth includes the ego's own body, because peers list the ego among their vehicles. 917 of the 2,276
"peer-only" objects (40 %) are the ego body, detected at 0.94. Without them, peer-only recall at IoU 0.7 goes from
0.639 to 0.366 (BA) and from 0.655 to 0.097 (noBA) as σ goes 0 → 0.8, instead of the reported 0.761 → 0.583 and
0.770 → 0.422. The S0 dashboard has been updated. S0's `--exclude_cav` tables already mostly removed
this effect.

## Limitations

- Test split only. Train and validate are not downloadable from here: both Google Drive folders return 404, the HF
  mirror has only partial train, and Box needs a browser. More OPV2V frames would not change a distance-driven null.
- Open-loop and non-reactive. The planner controls speed only along the logged path: no lane changes, no maps, no
  traffic lights (virtual stop lines stand in for them).
- Level A assumes oracle perception, so it is an upper bound on cooperation's value. Even that upper bound is about 0
  here.
- The PDM-Closed re-implementation deviates in 10 documented ways (DECISIONS.md §2).

## Next steps (for decision)

1. **Feasibility count before any new build (about 1 day):** on a candidate dataset, count objects that are
   sole-source, within 30 m, and crossing the ego's path within 4 s. OPV2V: 6 instances. Candidates:
   - DeepAccident: V2X, CARLA, staged accidents. Verify access and format first.
   - V2Xverse / MDrive: closed-loop pre-crash scenarios.
   The planner, labeler and analysis code carry over; only a scene builder is new.
2. **Or reframe around the robust result:** sole-source evidence is the most fragile part of cooperative perception
   (slopes 3–6.6× AP). That is publishable as a detection and robustness analysis, but it is a weaker,
   workshop/IV-level claim without a driving-safety link.
3. Phases 3–4 (masking, impairments, more methods) are **not** started, per the gate rule.

## Reproduce

```
conda activate coalign && cd CoAlign
python -m unittest opencood.tools.idc.tests.test_idc
python opencood/tools/idc/label_idc.py --data_dir dataset/OPV2V/test --vis ../results/visrecall/visibility_opv2v_test.pkl \
    --out_dir ../results/idc/phase1 --split test
bash ../results/idc/phase1/run_variants.sh            # 13 robustness variants (~70 min)
python opencood/tools/idc/analyze_idc.py --labels ../results/idc/phase1/labels_test.pkl --data_dir dataset/OPV2V/test \
    --out_dir ../results/idc/phase1 --variants tau1=../results/idc/phase1/labels_test_tau1.pkl ...
python opencood/tools/idc/audit_from_visrecall.py --labels ../results/idc/phase1/labels_test.pkl --visrecall_dir ../results/visrecall \
    --data_dir dataset/OPV2V/test --out_dir ../results/idc/phase2
python opencood/tools/idc/plot_idc.py --phase1 ../results/idc/phase1 --phase2 ../results/idc/phase2 --cases 10 \
    --data_dir dataset/OPV2V/test
```
