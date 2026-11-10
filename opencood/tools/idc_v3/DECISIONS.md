# IDC v3: decisions log

Brief: `research/briefs/implementation_v3.md` (revised 2026-11-10). Branch `idc-v3` from `idc-bench` (`403c4b9`).
Every judgement call is recorded here with its date. Pre-registrations are dated before any v3 result is seen.

## 0. Brief revision (2026-11-10, user)
- Occluders are no longer only parked cars. Brief §4.2 step 3 defines seven occluder kinds, including moving
  vehicles and the hidden-follower case (O-HF). Every scripted role has a planned trajectory solved backwards from
  the conflict time.
- §4.4 is a catalogue of 7 families and 18 templates. The 10 core templates are required; the extended templates
  follow if they pass pilot acceptance.
- A connected occluder (the occluder is a connected car, often the sole peer) is allowed, tagged, and reported
  separately.
- The audit gate on existing v2 data was removed: the suite is generated first, and the first audit gate (G2) runs
  on the pilot suite. Phase 0 still runs the natural-prevalence census and agreement with the v2 PDM labels; neither
  gates anything.
- Gates are now G1 (generator pilot and env match), G2 (pilot audit) and G3 (training).

## 1. Planner-free interaction check (2026-11-10, `label_v3.interaction`)
The brief's "ray filter + timing check" is implemented as follows. All choices were fixed before any label was
inspected; parameters are in `v3_config.yaml`.
- **Path conflict (ray filter):** the object's footprint over [t, t + route_horizon_s = 8 s] overlaps the ego's
  footprint over the same future at some pair of times. This uses footprints rather than a heading ray, so it covers
  crossings, merges, cut-ins, stopped vehicles on the route and head-on encroachment with one rule. When the future
  is short, the part that exists is used.
- **Follower rule:** an object behind the ego (in the ego frame, x < 0), within 2.5 m laterally (the same lane) and
  travelling in the same direction (heading difference < 45°) never interacts. Without this rule, car-following
  traffic behind the ego passes PET. The lateral bound was added on 2026-11-10 after the first S2 run. Without it,
  a crossing vehicle 60 m to the side of an ego on a curve (ego heading 149°, crosser 180°, S2 seed0102) was called
  a follower. That was 46 of the 68 v2-IDC object-frames v3 rejected. It is a bug fix with a regression test, not a
  threshold tuned to agreement.
- **Footprint approach:** the minimum footprint distance at equal times within T is at most d_m.
- **PET:** over footprint-overlapping pairs (ego at time i, object at time j), |i − j|·dt ≤ pet_s, with both i and
  j within T. Same-direction pairs are excluded when the object arrives after the ego (car following) or was already
  on the ego's route at t (lead traffic). Lead traffic interacts only through the approach test. This keeps steady
  lead cars out while keeping cut-ins (the object enters the route ahead of the ego) and stopped vehicles (approach).
- **t_int:** the ego's arrival time at the best PET pair, or the time of closest approach. It is the continuous
  criticality used for training weights and the interaction time used for earliness.
- Known limit: a car in the adjacent lane that later moves onto the ego's route can pass the approach test while it
  is still alongside. It is expected to be rare; it will be checked in the census.
- Unit tests: `tests/test_label_v3.py`, which covers the stop-line waiter, follower, steady lead, adjacent lane,
  oncoming lane, stopped vehicle ahead, cut-in, left turn across an oncoming car and the horizon limit.

## 2. Metric definitions (pre-registered 2026-11-10, before any v3 result)
- IoU matching reuses the greedy matches stored in each dump, which are identical to OpenCOOD. Centre-distance
  matching is greedy by descending score, against the nearest unmatched GT centre within 2.0 m.
- **IDC-AP:** follows the KITTI don't-care protocol. Predictions matched to non-IDC GT are removed; unmatched
  predictions are false positives. The GT count is the number of IDC objects.
- **Criticality-weighted AP:** recall is weighted (IDC GT weight w, others 1) and precision counts predictions.
  Predictions matched to connected-car bodies are don't-care, and connected cars are not in the GT weight. Weights
  are w ∈ {10, 50, 100}.
- **Earliness:** for an IDC event (scene, object id), the interaction time is the median over the event's IDC frames
  of (frame time + t_int). Lead = interaction time − first frame of 3 consecutive detections (IoU 0.5 by default),
  or −inf if never detected. "Early" means a lead of at least 2 s.
- **Bootstrap:** resampled by scene, 2,000 reps, seed 303. Kendall τ is computed between the ranking by AP@0.7 and
  each IDC metric, re-ranked on every resample.

## 3. IDC-AP restricted to IDC frames (2026-11-10, before any v3-suite result)
The first implementation counted every unmatched prediction in the whole dataset against the IDC GT. On the v2
`subset_s2` dump (CoAlign w/o BA), that gave IDC-AP 0.003 next to IDC recall 0.88. That version measures only the
global false-positive rate, so IDC-AP is now computed over the frames that contain at least one IDC object, and
the unmatched predictions in those frames are the false positives. The check was a code sanity test on v2 data,
not a v3 result.
Dump frames without labels (the last `min_future_s` of each clip) still count in standard AP. With them, the
v3 AP equals the library AP to 1e-7 on that dump (0.8127 / 0.7622 at IoU 0.5 / 0.7).
