# v4 status and handoff

Updated 2026-12-19. **Start here in a new session.** Paths are relative to `CoAlign/`; `R` = `../results/idc_v4/`.
Target: ICCV 2027, paper due about 2027-03-08, experiment freeze 2027-02-14.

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
2. C3/C4 retry fix: **written, retest running** (job 195775, 8 tasks). Rule: DECISIONS 10 and 10b.
3. Write the full-split rules in DECISIONS.md before any full-split scene: **not started**.
4. Build about 800 scenes on the HPC: **not started**.
5. RQ2 fix: retrain F-Cooper, AttFuse, DiscoNet with turned peers on the HPC: **not started**.

## Next action: read the retest

Needs the VPN. `ssh sjsu-hpc3 'squeue -u $USER; grep -hE " seed |FINISHED" ~/jobs/gen_retry2_195775_*.out'`

- It retries only the pilot's failed C3/C4 cells in Town03/04/05. Logs: `~/cav_research/results/idc_v4/gen_retry2/job*/attempts.csv`
  (each log is preloaded with 96 pilot try-0 rows; new rows have `variant_try` >= 1).
- At 10:34 on 2026-12-19: X1 set 1 C3 and X1 set 3 C4 rescued on try 1; X1 set 4 C3 try 1 rejected; the rest pending.
- First version (job 194580): C3 rescued 2 of 3 cells, C4 0 of 2.
- Most cells rescued: go to step 3. A template still failing: adjust its shifts, or accept a smaller cell and report it.

## What the full-split rules must settle

- Number of sets per template (about 800 scenes, about 400 C1) and the seeds. They must differ from the pilot's.
- **Town10HD is held out** (the user's decision, DECISIONS 9). Check how `build.py` picks the town, so tuning and
  held-out scenes stay separate. The pilot already contains some Town10HD scenes.
- `IDC_VARY_RETRIES=1` and `--variant_tries 5`. Report the share of scenes accepted with a shift.
- Metric-outcome correlations reported both with and without dropped peers.
- The H2 group comparison on at-fault event frames, registered as a confirmatory test.
- The A3 AP-gap test on 20 plain scenes comes before full generation (PLAN_V4).
- Estimate: about 70 GPU-hours and 200 GB. QOS allows at most 2 nodes per user, and A100 waits can be long.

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
