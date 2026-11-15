# idc_v3: IDC benchmark with constructed scenarios

The brief is `research/briefs/implementation_v3.md`. Design decisions are in `DECISIONS.md`. Results are in
`research/reports/REPORT_V3_P0.md`, `REPORT_V3_G1.md` and `REPORT_V3_G2.md`.

| Path | What it does |
|---|---|
| `label_v3.py`, `geom.py`, `v3_config.yaml` | Planner-free IDC labeler: hidden from the ego, a single peer source, and interaction (path conflict, approach or PET) |
| `metrics_v3.py` | AP, IDC-AP, criticality-weighted AP, IDC, peer-only and per-condition recall, earliness, scene bootstrap and Kendall τ |
| `env_match.py` | Environment statistics against OPV2V |
| `phase0_report.py` | Census and agreement with the v2 labels |
| `construct/` | Constructive generator: `plan.py` (motion and sight test), `build.py` (one scene in CARLA), `accept.py` (acceptance loop), `env.py` (LiDAR overrides, background traffic) |
| `templates/*.yaml` | The 10 core templates: X1 X2 X3 T1 T2 M1 L1 L2 R1 P1 |
| `suite_tools.py` | Combines per-scene caches into suite labels and targets; acceptance summary |
| `tests/` | `python -m unittest opencood.tools.idc_v3.tests.test_label_v3 opencood.tools.idc_v3.tests.test_metrics_v3 opencood.tools.idc_v3.tests.test_construct` |

## Reproducing the pilot

Run from `cav_research/`. Generation uses CARLA 0.9.12 in Docker; `accept.py` starts the container itself.

```bash
# 1. generation: two streams, one CARLA server each; restartable, and accepted or logged attempts are skipped
S=results/idc_v3/P2/stream.sh
$S a 2000 carla912  "X1" 1-10 && $S a 2000 carla912 "X2 X3 T1 T2" 1-5
$S b 3000 carla912b "M1 L1 L2 R1 P1" 1-5
python CoAlign/opencood/tools/idc_v3/suite_tools.py summary --attempts results/idc_v3/P2/gen_*/attempts.csv \
    --out results/idc_v3/G1/acceptance.csv

# 2. audit: stops CARLA, combines labels, runs CoAlign and HEAL plus impairments, then computes metrics.
#    Keep the laptop from sleeping: a suspend leaves the CUDA job hung.
systemd-inhibit --what=sleep:idle:handle-lid-switch bash results/idc_v3/P3/run_audit.sh
#    rerun only the metrics:
bash results/idc_v3/P3/run_metrics.sh
```
