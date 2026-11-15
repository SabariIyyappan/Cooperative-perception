# v3 G1: scenario generator pilot and environment match

Date: 2026-11-15. Branch `idc-v3`. Brief: `research/briefs/implementation_v3.md` §8, gate G1.
Raw material: `results/idc_v3/P2/` (attempt logs), `results/idc_v3/G1/` (acceptance table, env stats).

## Verdict: pass, with two caveats

- **Pass.** All 10 core templates produce accepted C1 scenes. The weakest are L2 and X3, both at 14 % C1 acceptance;
  the hard-failure line was 10 %.
- **Pass.** Traffic statistics match OPV2V test: every median is inside OPV2V's 5–95 % range.
- **Caveat 1.** CoAlign AP@0.7 is 0.786 on plain v3 scenes, against 0.915 on OPV2V test. That is 13 points, and the
  target was 5. Absolute AP numbers are therefore not comparable to OPV2V. Contrasts inside the suite are still
  valid, because all conditions share the same environment.
- **Caveat 2.** The suite has 176 scenes instead of about 250, and some matched conditions are thin: M1 C3, T1 C2
  and C4, X2 C3 and R1 C4 have 0 scenes (the last two by design).

## What was built

- **Scenes:** 176, 43 GB (median 267 MB per scene), each 101 frames at 10 Hz.
- **Towns:** Town05 73, Town04 71, Town03 20, Town10HD 12.
- **Labels:** every scene's conflict car carries its target condition, checked by the labeler before acceptance.
  C1 means hidden from the ego, seen by exactly one peer, and interacting with the ego.

| Template | C1 | C2 | C3 | C4 | C5 | C1 acceptance |
|---|---|---|---|---|---|---|
| X1 straight crossing, parked occluder | 9 | 4 | 4 | 4 | 9 | 35 % |
| X2 blind corner (buildings) | 5 | 4 | n/a | 3 | 5 | 83 % |
| X3 masked far lane (car stopped in near lane) | 3 | 3 | 1 | 1 | 3 | 14 % |
| T1 left turn hidden by an oncoming left-turner | 3 | 0 | 3 | 0 | 3 | 17 % |
| T2 hidden follower turns left | 5 | 3 | 5 | 1 | 5 | 71 % |
| M1 right turn into the ego lane | 5 | 5 | 0 | 4 | 5 | 36 % |
| L1 cut-in from beyond an adjacent car | 4 | 4 | 4 | 2 | 4 | 19 % |
| L2 cut-in from in front of a car it leads | 3 | 2 | 1 | 3 | 3 | 14 % |
| R1 lead cuts out, reveals a stopped car | 5 | 5 | 5 | n/a | 5 | 50 % |
| P1 pull-out from a parked row | 5 | 3 | 5 | 3 | 5 | 56 % |
| **Total** | **47** | **33** | **28** | **21** | **47** | |

How the attempts went:
- **Totals:** 422 attempts. 349 were recorded and 73 found no layout or were not applicable.
- **Why recorded attempts were rejected:**
  - 159 times the scene came out in the wrong condition. The most common cases: a C4 attempt still interacted, and a
    C1 attempt was not hidden long enough.
  - 9 failed validation (a vehicle overlap or teleport).
  - 4 had a background collision.
- **Time:** 36 hours wall time over two CARLA streams, with a median of 131 s per recorded attempt. Most of the wall
  time was CPU cooling pauses between scenes.

**C1 quality:**
- The conflict car stays in C1 for 15–30 consecutive frames (median 18), so 1.5–3 s of single-source warning.
- At planning time the occluder blocks a median of 100 % of sight rays (minimum 85 %).

## Environment match against OPV2V test

Medians, with OPV2V's 5–95 % range in brackets. KS is the distance between the two distributions.

| Measure | OPV2V test | v3 pilot suite | KS |
|---|---|---|---|
| LiDAR points per frame | 57.9k [54.3k–58.5k] | 57.7k | 0.16 |
| Objects per frame | 14 [5–29] | 9 | 0.29 |
| Ego–object distance (m) | 36.7 | 54.4 | 0.25 |
| Ego–peer distance (m) | 32.5 | 30.8 | 0.15 |
| Object speed (m/s) | 7.0 | 7.0 | 0.20 |
| Ego speed (m/s) | 7.6 | 10.2 | 0.51 |

- The two Phase 0 gaps are closed. Points went from 45k to 57.7k per frame after `dropoff_general_rate` 0.1, and
  objects per frame from 3 to 9 after adding near-ego background traffic.
- The ego drives faster than in OPV2V, by template design: conflicts need speed.

**Model-side check:**
- CoAlign w/o BA on the 8 plain v3 scenes scores AP@0.7 0.786 (AP@0.5 0.851). On the suite, the C5 scenes (no IDC)
  score 0.699.
- The detector validity check on OPV2V test is already done in S2 (`REPORT_S2_idc_bench_G2_final.md`): AttFuse
  0.789 against 0.794 published, and the CoBEVT, DiscoNet and F-Cooper rankings match.

## Problems and fixes

Full list in `opencood/tools/idc_v3/DECISIONS.md` §5–§8.
- **Retries:** C3 and C4 retries are deterministic, so fixing the layout made all three tries fail together. For the
  full splits, retries should also vary the occluder shift and V's timing.
- **Restarts:** a restart reran attempts that had already been rejected. They are now skipped.
- **Heat:** the laptop runs at 96–100 °C (the `cups-browsed` daemon). Stopping it would roughly halve generation time.
