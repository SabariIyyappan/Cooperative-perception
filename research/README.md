# Research notes (private)

## Studies

Three studies, numbered in the order they were run. Code, results and reports use the same names.

| Study | Question | Brief | Code | Results (outside git) | Report | Branch |
|---|---|---|---|---|---|---|
| **S0 `visrecall`** (formerly "RQ1") | Does robust fusion drop objects only one car sees, and does AP hide it? | (pre-v1) | `opencood/tools/visrecall/` | `../../results/visrecall/` | tool `README.md` + dashboard | `rq1-visibility-eval` (old name kept) |
| **S1 `idc`** | Do irreplaceable decision-critical (IDC) objects exist in OPV2V? | `briefs/implementation_v1.md` | `opencood/tools/idc/` | `../../results/idc/` | `reports/REPORT_S1_idc_opv2v_gate.md` | `idc-gate` |
| **S2 `idc_bench`** | A benchmark of staged occlusion conflicts with necessity labels and decision-level metrics | `briefs/implementation_v2.md` | `opencood/tools/idc_bench/` | `../../results/idc_bench/` | `reports/REPORT_S2_idc_bench_G1_pilot.md`, `reports/REPORT_S2_idc_bench_G2_final.md` + [findings page](https://claude.ai/artifact/Nu9eSBgJ1AGT5PK1toAXjK) | `idc-bench` |

Status: S0 and S1 are closed. S2 ran `plans/PLAN_S2_RQ1_RQ4.md` through gate G2, the pooled two-speed S2 set, the
R3 detector audit, E6 impairments and the M1 MDrive check (`reports/REPORT_S2_idc_bench_G2_final.md`). The results
point to an audit framing (concentration + fragility); the paper scope is still to be decided.

**Current work (Dec 2026)** is v3 and v4, the IDC benchmark paper. Start at `STATUS_V4.md`. Briefs
`briefs/implementation_v3.md` and `briefs/implementation_v4.md`; code `opencood/tools/idc_v3/` and `idc_v4/`; reports
`reports/REPORT_V3_*.md` and `REPORT_V4_*.md`; findings pages
[v3](https://claude.ai/artifact/JmfsSuvTDagjM1K59AZ7qc) and [v4](https://claude.ai/artifact/4UzAtg79uHRzQpFACvnYbS).

**Naming note.** The v2 brief's research questions (RQ0 census … RQ4 fragility) belong to S2. The old visibility study
was also called "RQ1" in the v1 brief, SETUP_NOTES and the dashboard. It is now **S0 / visrecall** everywhere except
in the briefs, which are kept verbatim, and the git branch name.

## Folders

| Folder | Content |
|---|---|
| `briefs/` | implementation briefs (v1, v2, verbatim) and machine setup notes |
| `plans/` | step-by-step plans (`PLAN_S2_upto_G1.md`, `PLAN_S2_RQ1_RQ4.md`) |
| `reports/` | one report per study gate (`REPORT_<study>_*.md`) |
| `results/` | small tables, figures and run scripts copied from `../../results/` by `sync_results.sh` |

Large outputs (label pickles, model dumps, generated scenes, datasets) are not tracked. Run `./sync_results.sh`
before committing results.
