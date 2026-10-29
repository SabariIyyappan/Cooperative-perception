# IDC gate tools

Irreplaceable Decision-Critical (IDC) evidence: Level A labels (oracle perception + PDM-Closed-style planner,
evaluated on logged futures) and the audit against S0 (visrecall) detection dumps. Library code is untouched.

| File | Role |
|---|---|
| `idc_config.yaml` | all thresholds (pre-registered primary setting) |
| `DECISIONS.md` | pre-registration and every judgement call / deviation from PDM-Closed |
| `geometry.py` | oriented boxes, SAT overlap, reference path |
| `scene_builder.py` | per-scenario tracks, frame scenes (agents, path, futures) |
| `planner_pdm.py` | PDM-Closed re-implementation (+ IDM-only), GT evaluation |
| `label_idc.py` | classes, counterfactual removal, CNS, Shapley -> label pickle + CSVs |
| `heuristics.py` | distance / TTC / RTL-style baselines |
| `audit_from_visrecall.py` | E6 recall vs pose noise, E7 detection-driven planning |
| `analyze_idc.py`, `plot_idc.py` | E1-E5 tables, figures |
| `tests/` | `python -m unittest opencood.tools.idc.tests.test_idc` |

Reproduce commands and results: `../results/idc/REPORT_S1_idc_opv2v_gate.md` (outside the repo, like S0).
