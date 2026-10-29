# S2 plan: IDC benchmark (brief v2), up to gate G1 (T0, E1, E2, E3)

## Context
The v1 gate showed OPV2V contains almost no moments where a peer's view changes the ego's safe decision (2 IDC
instances; objects seen only by a peer sit at a median of 77 m). The new brief (`/home/wencen/cav_research/implementation(1).md`)
keeps the hypothesis and builds the missing situations:
- CARLA conflict scenes, staged from NHTSA pre-crash types and recorded in **OPV2V format**, so existing OpenCOOD
  models run on them zero-shot;
- automatic necessity labels from the v1 labeler;
- decision-level metrics next to AP;
- a census of existing datasets.

This plan covers in detail everything up to **gate G1**: pilot scenes for S1/S2/S5, then a stop for the user's
sign-off. E4–E8 get re-planned after G1, using measured pilot numbers.

## Facts checked on this machine and online (2026-10-24)
- **Docker:** installed, with `nvidia-container-toolkit` 1.15 (GPU through `--gpus all`; verify in E2). The image
  `carlasim/carla:0.9.12` exists. OpenCDA README/docs: "tested at 0.9.11 and 0.9.12", Python ≥ 3.7.
- **Local CARLA:** only old 0.9.8 builds, and `~/.local/share/Trash/files/CARLA_0.9.11.tar.gz` is 0 bytes. Not
  usable. `~/sinadra_home/sinadra/scenario_runner` exists (version unknown) as a behaviour reference.
- **CoAlign box alignment on new data.** S0 (visrecall, formerly "RQ1") ran CoAlign with box alignment because the authors ship
  **precomputed** stage-1 boxes (`stage1_boxes.json`). Their `coalign_precalc` Drive folder holds these for OPV2V
  train/val/test (checked 2026-10-24) and DAIR-V2X, but **not the stage-1 model** that makes them
  (`opv2v_SECOND_uncertainty_late_fusion_…/net_epoch_bestval_at31.pth`, used by
  `opencood/tools/pose_graph_pre_calc.py`). The CoAlign network itself runs on any OPV2V-format data; only the
  alignment step needs boxes for each new frame. To get CoAlign with box alignment on generated scenes, in order of
  preference:
  1. Ask the CoAlign authors for the stage-1 checkpoint (an email from the user or the professor).
  2. Train it ourselves with `opencood/hypes_yaml/opv2v/lidar_only_with_noise/coalign/SECOND_uncertainty.yaml`.
     This needs the OPV2V train split, which is only on the UCLA Box share; the user downloads it in a browser.
  3. Until then, CoAlign without box alignment and ego-only run on the pilot. CoAlign with box alignment is marked
     "pending".
  This does not block G1: the G1 signal check needs one fusion model, and fusion without box alignment is one.
- **Sweep data path:** `run_visrecall_sweep.py` reads `hypes['test_dir']` and asserts `'test'` is in the path. The new
  harness overrides the data path in a copied config, without touching the library.
- **Census data:**
  - OPV2V test: labelled.
  - DeepAccident: official download page links Google Drive zips (val 20 GB, test 20 GB, train 200 GB). The file
    pages resolve. The HF mirror `AlayaNeW/DeepAccident` is empty.
  - V2XSet: Drive folder in the v2x-vit README returns 404.
  - DAIR-V2X: needs an access application.
  - The repo already has `v2xset_basedataset.py` and `dairv2x_basedataset.py`.
- **GitHub:** `SabariIyyappan/Cooperative-perception` is **public**. `gh` is not installed. The top-level
  `cav_research/` folder is not a git repo. Disk has 422 GB free.

## Version control: one repo
- **Single repo:** `SabariIyyappan/Cooperative-perception` tracks all current work. A finished paper later gets its
  own fresh repo.
- **Visibility:** the user makes it **private** before any IDC or benchmark work is pushed (it is public now;
  unpublished ideas risk being scooped). Then add the professor under Settings → Collaborators.
  - On a personal account, a collaborator gets write access; GitHub has no read-only option there.
  - If the professor must be strictly read-only, move the repo into a free GitHub organisation, where a "Read" role
    exists.
- **Branches:**
  - `main`: upstream CoAlign, untouched;
  - `rq1-visibility-eval`: pushed S0 (visrecall) work and fix `de07ffc` (branch keeps its old name);
  - `idc-gate`: v1 code, rebased onto `de07ffc`;
  - `idc-bench`: branched from `idc-gate`.
- **Notes folder:** briefs, gate reports and small results live in the repo under `research/` on the IDC branches:
  `research/briefs/` (implementation v1/v2, SETUP_NOTES), `research/reports/` (GATE_REPORT, GATE_G1,
  DECISIONS/PROGRESS copies) and `research/results/` (CSVs and PNGs only).
  - Large outputs stay outside git in `../results/` and `../data/`, git-ignored: `*.pkl`, `*.pcd`, `*.pth`, datasets.
  - A small `research/sync_results.sh` copies the CSVs, PNGs and reports from `../results/` into `research/results/`
    before a commit.
- Every commit and push is still confirmed first. No Claude co-author line.

## T0: housekeeping
- S0 (visrecall) fix: done (pushed `de07ffc`, dashboard updated). Still to do:
  - corrected CSVs/figures live in `results/visrecall/` (the superseded with-ego numbers were deleted on 2026-10-29;
    `analyze_visrecall.py --include_ego` regenerates them).
- **Agent-body fix in the v1 tools** (brief §5.1): add `exclude_agent_bodies: true` to `opencood/tools/idc/`. Every
  CAV body is dropped from objects used for labels and recall (scene_builder object set, `audit_from_visrecall` "all"
  class). Re-run v1 E1/E6 numbers and record the change in `opencood/tools/idc/DECISIONS.md`.
- Commit v1 on `idc-gate` (after rebase), per the recommendation above.

## E1: census, partial now, finalised before writing (CPU only)
- **OPV2V:** reuse `results/idc/phase1/labels_test.pkl` (re-run with the agent-body fix).
- **DeepAccident val** (20 GB). Download with the Drive `usercontent` method from SETUP_NOTES into
  `data/deepaccident/` (its own folder, untrusted data). Read its format docs (`data.html`, `tutorial.html`) and a
  sample before writing code. New `opencood/tools/idc_bench/adapters/deepaccident.py`:
  - exposes the same attributes `ScenarioData` provides (cav_ids, timestamps, time, lidar_pose, box, valid, speeds,
    speed_limit);
  - plus per-agent point clouds for visibility.
  - Visibility: a generic `idc_bench/visibility.py` reusing `compute_visibility.points_in_box_count` and
    `ray_targets`.
  - Planner and labeler: reused unchanged through `FrameLabeler.label_scene`.
  - Verify frame rate, units and the agent set (4 vehicles + 1 RSU) from the data.
  - Pedestrians are included as objects in the census, reported separately.
- **V2XSet / DAIR-V2X:** added when the user obtains them. Adapters build on `v2xset_basedataset.py` /
  `dairv2x_basedataset.py` conventions, with ego/RSU agent ordering checked.
- **Why proceeding now does not hurt the hypothesis:** G1 depends only on generated scenes. The census is the
  paper's motivation table, needed at writing time.
  - **DAIR-V2X matters most.** It is the only real-world entry and answers "this is just a CARLA artefact", so the
    access application should start now (approval is outside our control).
  - V2XSet is CARLA autopilot like OPV2V, so it is expected to repeat OPV2V's result. It is nice to have.
- Output `results/idc_bench/E1/census.csv`: frames, sole-source objects, distance quantiles, IDC count and events,
  oracle value of cooperation (ego-only vs full at-fault rate and cost).

## E2: toolchain pilot
1. **CARLA server:** `docker pull carlasim/carla:0.9.12`. Run headless:
   `docker run --rm --gpus all --net=host carlasim/carla:0.9.12 ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000`
   (verify flags for 0.9.12). Check which towns the image ships; AdditionalMaps may need mounting.
2. **Client env:** new conda env `opencda` (py3.7, separate from `coalign`). Clone OpenCDA into
   `tools/OpenCDA` (outside the repo, pinned commit in DECISIONS), install per its docs, and install the `carla`
   0.9.12 client.
3. **Sensor setup:** read the LiDAR/camera parameters from OpenCDA's data-dumping config (the one that produced
   OPV2V) and from the OPV2V paper. Never from memory. Cameras off in v1 (disk); LiDAR identical.
4. **Recording:** 3 plain-traffic scenes with OpenCDA's data dumper into `data/idc_bench/pilot_plain/`.
5. **Write `idc_bench/validate_scenes.py`** (brief §6):
   - loader through `IntermediateFusionDataset` with a copied CoAlign config whose `test_dir` points at the new
     data;
   - yaml-vs-loader GT id equality;
   - visibility LiDAR-vs-ray-cast agreement (about 90 % on OPV2V);
   - physics checks: spawn overlaps, speed jumps;
   - dt and km/h checks (v1 tests).
6. **Domain gap:** `idc_bench/run_bench.py` is a thin wrapper reusing `run_visrecall_sweep` functions with a `--data_dir`
   override and the S0 dump format. Run CoAlign zero-shot (no box alignment, unless the stage-1 checkpoint is
   found and `pose_graph_pre_calc.py` is run on the new data) on the plain scenes. Pass: AP within about 5–10
   points of OPV2V test.
7. **Measure** frames per minute and disk per scene, then extrapolate E4.

## E3: pilot scenarios S1, S2, S5 and gate G1
- **Scenario definitions:** `idc_bench/scenarios/{s1_left_turn,s2_crossing,s5_cut_in}.yaml` holding:
  - map/junction selection rule;
  - role spawn rules (ego route, hazard, occluder, peers sampled by traffic position mode);
  - speed and start-offset ranges;
  - benign-twin behaviour.
  All ranges live in `idc_bench/bench_config.yaml` (brief §10).
- **`idc_bench/generate.py`:**
  - Ego and peers are OpenCDA CAVs, recorded with the dumper.
  - The ego drives the fixed route at a scripted speed profile and does **not** react to the hazard, so the
    conflict geometry happens.
  - Hazard and occluder are scripted waypoint followers with the sampled timing. Background comes from the traffic
    manager.
  - A collision sensor truncates the window at physical contact (flagged).
  - The metadata json holds type, parameters, role ids, conflict time, seed and versions.
  - The benign twin uses the same seed, with the hazard stopping or parked.
  - Window: conflict −8 s to +2 s.
- **Labeler changes**, in `idc_bench`, wrapping the v1 classes:
  - route path from metadata overrides the logged path;
  - per time-to-conflict bins (4–3, 3–2, 2–1 s);
  - agent bodies excluded;
  - IDM-only second planner, with label agreement (Cohen's kappa) reported.
  Visibility runs `compute_visibility.py` unchanged (same format).
- **Run:** 20 hazard + 20 benign twins per type, validated, then labelled. CoAlign zero-shot gets AP, IDC-Recall,
  sole-source recall and detection-driven safety (the v1 E7 procedure).
- **Write `results/idc_bench/GATE_G1.md`** with the four G1 rows (IDC in ≥ 30 % of hazard scenes; oracle value of
  cooperation; domain gap; signal). **Stop for sign-off.**

## Reuse (no copies)
- `opencood/tools/idc/`: `scene_builder.ScenarioData`, `planner_pdm.Planner`, `label_idc.FrameLabeler`,
  `heuristics`, `audit_from_visrecall` (E7 detection-driven planning, E6 tables).
- `opencood/tools/visrecall/`: `compute_visibility.py`, `visrecall_utils.match_with_ids/gt_with_ids/seed_dataset_per_index`,
  `run_visrecall_sweep.py` internals, `analyze_visrecall.bootstrap`.

## Tests (`idc_bench/tests/`, unittest like v1)
Brief §11 items 1–4 and 8:
- generated scene loads with the same GT ids as its yaml;
- benign twin equals the hazard scene except the hazard's behaviour;
- metadata conflict time equals the first corridor entry;
- no agent body in labels or recall;
- all v1 tests still pass.
Items 5–7 (earliness flicker, decision agreement = 1 on GT, targeted dropout) come with E5/E6 after G1.

## Risks to watch before G1
- **Docker GPU or headless rendering** fails on Ubuntu 24.04 with driver 580: fall back to the native 0.9.12
  tarball in a folder.
- **OpenCDA install on py3.7:** pin versions; fall back to plain CARLA plus a small OPV2V-format writer.
- **No stage-1 checkpoint:** audit CoAlign without box alignment only, and say so.
- **Domain gap fails:** fix sensors or format before any scenario work (hard rule from the brief).
- **Unattended CARLA runs:** run in the background with logs and a per-scene timeout.

## Verification
- `python -m unittest opencood.tools.idc.tests.test_idc` plus the new `idc_bench` tests pass.
- `validate_scenes.py` reports all §6 checks passed on pilot data.
- S0 numbers in `results/visrecall/` match the dashboard.
- G1 report tables come from the labeler and harness CSVs, not hand-entered.
