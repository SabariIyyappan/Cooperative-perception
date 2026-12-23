# v4 status and handoff

Updated 2026-12-23. **Start here in a new session.** Paths are relative to `CoAlign/`; `R` = `../results/idc_v4/`.
Target: ICCV 2027, paper due about 2027-03-08, experiment freeze 2027-02-14.

## Next session (2026-12-23): refine the plan from the literature

- The user found literature that bears on the plan and will give it in the new session. Refine the plan with them
  before more implementation.
- Meanwhile on the HPC: rerun job 202477 finishes the full build (see "Next action" below). Check it first.
- Do not start labelling or detector runs on the full split until the refined plan is agreed.

## Where things are

| What | Where |
|---|---|
| Brief (RQs, hypotheses) | `research/briefs/implementation_v4.md` (copy of `../implementation_v4.md`) |
| Plan and gates | `research/plans/PLAN_V4.md` |
| Rules fixed in advance | `opencood/tools/idc_v4/DECISIONS.md` |
| Reports | `research/reports/REPORT_V4_GA.md` (heading), `REPORT_V4_GB.md` (5-model pilot), `REPORT_V4_CRASH.md` (30 systems) |
| Findings page (private) | https://claude.ai/artifact/4UzAtg79uHRzQpFACvnYbS, source `research/page_v4/` (slug 1c33baf9-1196-479a-9956-f59457e8aea1) |
| v3 findings page | https://claude.ai/artifact/JmfsSuvTDagjM1K59AZ7qc |
| HPC job scripts | `research/results/idc_v4/hpc/` (on the HPC: `~/jobs/`) |

## Findings so far (176 pilot scenes, 47 usable C1 scenes)

- **RQ2, heading failure: confirmed.** F-Cooper, AttFuse and DiscoNet turn a peer-only box by the peer's angle to the
  ego (83-86 deg at 75-90 deg on v3). CoBEVT and CoAlign do not. HEAL's unmodified script shows it too. The likely cause
  is read from the code, not yet tested: these three fuse each map cell separately and decode it directly, while CoBEVT
  and CoAlign use neighbouring cells or further layers. `proj_first: false` is shared by all five, so it is not enough.
- **RQ1, crash test:** over 30 systems AP@0.7 has almost no rank correlation with crashes (-0.10); IDC recall at 2 m +
  heading reaches -0.85. The gap comes from the dropped-peer conditions; without them AP does as well (-0.68 vs -0.61).
- **H2 (wrong headings cause crashes):** supported only on the secondary outcome, with a planner that uses box
  heading, and noticed after seeing the data. Needs confirmation on the full split.
- **Turned-heading test (DECISIONS 12):** true boxes with only the peer-only headings turned. Unsafe C1 scenes rise from
  0.00 to 0.45 when the planner trusts box heading; with tracked velocity 0.11 to 0.17 (CI touches 0).
  `REPORT_V4_CRASH.md` section 6. So the RQ2 fix stays in the plan; report both planner types.
- **Corrected:** GB's "IoU 0.7 predicts crashes best" did not hold up with 30 systems.

## The user's agreed order

1. Crash test on the weakened systems: **done** (HPC job 194553).
2. C3/C4 retry fix: **done**, 15 of 26 cells rescued (job 195775). DECISIONS 10, 10b, 10c.
3. Write the full-split rules in DECISIONS.md before any full-split scene: **done**, agreed 2026-12-19
   (DECISIONS 11).
4. Build about 800 scenes on the HPC: **first pass done** (846 scenes, DECISIONS 11b). A wrapper bug stopped 3 tasks;
   fixed and rerunning as job 202477 (started 2026-12-23 02:20).
5. RQ2 fix: retrain F-Cooper, AttFuse, DiscoNet with turned peers on the HPC: **not started**.

## Retest result (done, DECISIONS 10c)

15 of 26 failed cells rescued. X1, X2, X3 and P1 work. M1 C3, L2 C3, T2 C4, T1 C4 and L1 C4 were not rescued at all:
the road layout prevents them. Accepted as small cells; no more tuning.

## AP-gap test (A3): done

AP@0.7: current background 0.879 (gap 3.6 points), `close` 0.905, `dense` 0.865, OPV2V 0.915. The user kept the current
background (DECISIONS 11a, which also says how this departs from the literal rule). Scores in `R/plain_ab/`.

## Next action: finish the full build (rerun job 202477), then score the main part

- Rerun: tasks 3 (main T1, sets 24-26), 7 (main L2, set 26), 15 (main C1-only M1, all 18 sets). Check:
  `ssh sjsu-hpc3 'squeue -u $USER; grep -h FINISHED ~/jobs/gen_full_202477_*.out'`
- First pass: main matched 561 scenes (C1 140, C2 105, C3 97, C4 81, C5 138); main C1-only 138; held out 148 (C1 37,
  M1 none). X3 is thin (C1 7 of 16 and 9 of 18). Expected after the rerun: about 875 scenes, about 335 C1.
- Scenes: `~/cav_research/data/idc_v4/full/{full_suite,heldout_suite}`. Logs: `~/cav_research/results/idc_v4/full/`.
- Then: write the yield table into a report, label the main part, and run the detectors on it (HPC: HEAL models;
  CoAlign still laptop-only, so either set it up on the HPC or copy the 700 main scenes, about 170 GB, to the laptop).
  The held-out part is scored once, at the end.

Town10HD has no straight sites, so L1, L2, R1 and P1 cannot be built there; the held-out part covers the other six.

## Still open

- CoAlign itself has not been run on the HPC; its detections are from the laptop. HEAL models run there.
- Not done: competing metrics (Risk-AP, EC-IoU, RTL), IDM planner runs, literature check, published-AP check for
  DiscoNet and CoBEVT.
- Real data: V2V4Real not downloaded (the UCLA Box share has a `v2vreal` folder, unchecked). DAIR-V2X needs the user to
  register. OPV2V train and validate are on the HPC at `~/data/OPV2V`.
- Closed loop not started.

## How to run

- Crash scoring: `python opencood/tools/idc_v4/analysis/crash_systems.py --out R/crash/summary`, then
  `heading_effect.py` (env `coalign`, from `CoAlign/`). Raw outputs: `R/crash/out/` and `R/openloop/`.
- Turned-heading test: `R/turned/run.sh`, then `analysis/turned_oracle.py R/turned` (about 50 min on the laptop).
- HPC code is a copy: rsync changed files to `sjsu-hpc:cav_research/CoAlign/` before submitting, and run a small test
  before any array job.
- Downloads only work on `sjsu-hpc` (hpc1). Slurm commands run on `sjsu-hpc3`. Exclude node cs002 (it crashes CARLA).

## Git rules

- Branch `idc-v4`. No Claude co-author line. Ask the user before each commit or push. Push only to `mine`, never `origin`.
- Never commit `research/briefs/implementation_v2.md` edits or `research/results/idc_bench/M1/failed_try*/`.
