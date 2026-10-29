# CoAlign / OpenCOOD setup on wencen-Alienware-m15-R3 (2026-10-11)

Baseline reproduction completed before any research-code changes.

## Machine
- Ubuntu 24.04, kernel 6.17; RTX 2070 Super (8 GB, sm_75); driver 580.126 (CUDA 13.0 capable)
- System CUDA toolkit: 11.8 at /usr/local/cuda-11.8 (nvcc 11.8.89)
- gcc-11 available (gcc-13 is default but incompatible with nvcc 11.8 — use gcc-11 if ever compiling CUDA exts)

## Layout
    /home/wencen/cav_research/
    ├── CoAlign/                      git clone yifanlu0227/CoAlign @ 64d1987 (2024-07-23)
    │   ├── dataset/OPV2V/test/        16 scenarios, 2170 frames
    │   └── opencood/logs/
    │       ├── opv2v_coalign_woba_withnoise_2023_02_10_13_46_05/
    │       │     config.yaml, net_epoch_bestval_at25.pth (50 MB), AP030507.yaml,
    │       │     eval_intermediate_epoch25.yaml  <- our reproduced result
    │       └── coalign_precalc/opv2v/test/stage1_boxes.json  (144 MB)
    └── downloads/                     test.tar.gz.part0{0..3} (20 GB, deletable)

## Environment: conda env `coalign`
Python 3.8.20. Deviations from the repo's docs (which ask for py3.7 + spconv 1.2.1) and why:
- torch 2.0.1+cu118 / torchvision 0.15.2+cu118 — cu118 matches the system toolkit; first torch series with cu118 wheels.
- spconv-cu118 2.3.6 — the repo already branches on spconv v1 vs v2 (`sp_voxel_preprocessor.py`), so v2 works.
- g2o-python 0.0.12 (pypi) instead of building uoip/g2opy from source — exposes the same symbols
  CoAlign uses (SparseOptimizer, BlockSolverSE2, LinearSolverDenseSE2, VertexSE2, EdgeSE2, EdgeSE2PointXY, SE2).
- numpy pinned 1.23.5 — the code still uses `np.int` (removed in numpy 1.24) and numba 0.58 needs <1.26.
- setuptools 59.5.0 — needed by the old `setup.py develop` path.

Install sequence:
    conda create -y -n coalign python=3.8 && conda activate coalign
    pip install setuptools==59.5.0 wheel
    pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
    pip install numpy==1.23.5
    pip install -r requirements.txt
    pip install spconv-cu118 g2o-python
    python opencood/utils/setup.py build_ext --inplace     # Cython box_overlaps
    python setup.py develop   # NOTE: requirements.txt's `git+https://...pypcd` line breaks
                              # install_requires parsing; temporarily replace that line with `pypcd`.

CUDA check: `python -c "import torch; print(torch.cuda.is_available())"` -> True

Not installed (not on the OPV2V PointPillar path, add only if needed):
- `d3d` — only `loss/point_pillar_uncertainty_loss.py`
- `opencood/pcdet_utils` CUDA exts (iou3d_nms etc.) — only matcher*/roi_head/voxel_rcnn/ciassd.
  The OPV2V postprocessor NMS is shapely-based, so nothing to compile.
- `torch_scatter` — only `utils/spconv_utils.py`, used by matcher_v2.

## Data provenance
OPV2V test split pulled from the HuggingFace mirror `gqk/opv2v` (test.tar.gz.part00..03, 21 GB,
plain HTTPS, resumable) rather than Google Drive, which rate-limits. Extracted to dataset/OPV2V/.
Checkpoint + stage1_boxes.json came from Google Drive by file id via
`https://drive.usercontent.google.com/download?id=<id>&export=download` (+ confirm/uuid for >100 MB);
`gdown --folder` stalls after the folder crawl.

## Reproduction result
    conda activate coalign && cd /home/wencen/cav_research/CoAlign
    python opencood/tools/inference.py \
      --model_dir opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05 \
      --fusion_method intermediate --save_vis_interval 500

Config noise: pos_std 0.2 / rot_std 0.2. Box alignment ON (config.yaml has the box_align block
and points at coalign_precalc stage1_boxes.json), 2170 frames.

| IoU | authors AP030507.yaml (sigma=0.2 entry) | ours   |
|-----|----------------------------------------|--------|
| 0.3 | 0.97038                                | 0.97067|
| 0.5 | 0.96297                                | 0.96265|
| 0.7 | 0.90050                                | 0.90133|

The four values in AP030507.yaml are the pos_std sweep [0, 0.2, 0.4, 0.6] produced by
`inference_w_noise.py`; our single run matches the second entry. Reproduction confirmed.

## Notes for S0 (visrecall, formerly "RQ1")
- `opencood/tools/inference_w_noise.py:71` holds `pos_std_list = [0, 0.2, 0.4, 0.6]` — extend to
  [0, 0.1, 0.2, 0.4, 0.8] for the planned sweep.
- GT boxes: `base_postprocessor.generate_gt_bbx` (line 46) takes the union of each agent's
  `params['vehicles']`, dedupes by object id, then range-filters. Per-agent object sets are
  therefore already available for visibility labelling.
  PITFALL: the closing `mask_boxes_outside_range_numpy` drops boxes without updating
  `object_id_list`, so box<->id alignment is lost there. Fix before relying on per-object labels.
- OPV2V's per-agent `vehicles` lists are range/FOV-based, not occlusion-aware — hence the plan to
  derive true per-agent visibility by ray casting.
- `eval_utils.caluclate_tp_fp` does greedy IoU matching with no object identity, so
  per-visibility-class recall needs an eval variant that carries GT ids through.
- The Drive folder is named `..._woba_...` (without box align) but its config.yaml *does* include
  the box_align block. Box alignment is a non-learned inference-time module, so the same weights
  serve both the CoAlign and CoAlign-w/o-BA conditions.
- Still needed for S0: No-Fusion and V2X-ViT OPV2V checkpoints (not in the CoAlign Drive folder;
  either train locally or source them separately).

## S0 / visrecall progress (2026-10-15, then called "RQ1") — plan: ~/.claude/plans/our-research-proposal-rq1-lively-bumblebee.md
Phase A = CoAlign weights in 3 modes (no training): `ego_only` (No Fusion), `fusion_noBA`
(normal fusion), `fusion_BA` (CoAlign). Phase B (later): train standard No-Fusion + V2X-ViT
(needs OPV2V train/validate download).

New code (library untouched), `CoAlign/opencood/tools/visrecall/`:
- `compute_visibility.py` — per object × agent: own-LiDAR points in box (ground margin 0.2 m;
  primary label) + geometric ray cast (10 rays to box, vehicle-box occluders; cross-check).
  Full test split: ~7 min, 8 workers -> `results/visrecall/visibility_opv2v_test.pkl`.
  Finding: CAVs usually appear in peers' `vehicles` lists (are GT objects) -> `is_cav` flag.
- `visrecall_utils.py` — per-index seeding (noise reproducible regardless of workers), GT with ids
  (fixes the generate_gt_bbx id pitfall, asserted equal to library GT every frame),
  id-aware greedy matching (fills result_stat identically), ego-only batch slicing.
- `run_visrecall_sweep.py` — noise σ ∈ {0,0.1,0.2,0.4,0.8}, rot_std(°)=pos_std(m). ~8 min / 2170 frames (est.).
- `analyze_visrecall.py` — classes none / ego_only / peer_only / co_visible (τ=3 pts), recall @ score≥0.2,
  scenario-bootstrap CIs, gap and BA−noBA deltas, lidar-vs-geom label agreement.
- `plot_visrecall.py` — recall-vs-noise per mode + AP row; BA−noBA delta figure.

Verified (50 frames): two runs give identical noisy poses and predictions; ego_only slicing gives
the same detections as max_cav=1 (score diff ≤0.03 from point shuffling); weighted class recall == overall recall.

Run:
    conda activate coalign && cd CoAlign
    python opencood/tools/visrecall/compute_visibility.py --data_dir dataset/OPV2V/test --out ../results/visrecall/visibility_opv2v_test.pkl
    for m in fusion_BA fusion_noBA ego_only; do
      python opencood/tools/visrecall/run_visrecall_sweep.py --model_dir opencood/logs/opv2v_coalign_woba_withnoise_2023_02_10_13_46_05 \
        --mode $m --out_dir ../results/visrecall; done
    python opencood/tools/visrecall/analyze_visrecall.py --results_dir ../results/visrecall [--tau 1|3|10] [--label geom] [--exclude_cav]
    python opencood/tools/visrecall/plot_visrecall.py --results_dir ../results/visrecall --suffix lidar_tau3 --iou 0.7

### Phase A results (2026-10-15), results/visrecall/
CoAlign AP70 vs authors' AP030507.yaml: σ=0 0.913 (0.913), 0.2 0.901 (0.900), 0.4 0.889 (0.889) -> harness reproduces.
Recall @ IoU 0.7, τ=3, 2170 frames. GT split: co-visible 26.2k, ego-only 3.6k, peer-only 2.3k (7%), none 0.6k.
| mode | σ | AP70 | co-visible | ego-only | peer-only |
| fusion_noBA | 0 / 0.8 | 0.915 / 0.755 | 0.963 / 0.831 | 0.906 / 0.891 | 0.770 / 0.422 |
| fusion_BA   | 0 / 0.8 | 0.913 / 0.841 | 0.961 / 0.906 | 0.907 / 0.896 | 0.761 / 0.583 |
| ego_only    | any     | 0.743         | 0.828         | 0.893         | 0.121         |
- Peer-only recall falls 2-3x faster than co-visible as noise grows; the AP drop is about half the peer-only drop (7% of GT).
- BA-noBA: peer-only -0.009 [-0.017,-0.002] at σ=0 (small but significant), then +0.10..+0.19 at σ≥0.2.
  Box alignment helps singly-observed objects most under noise; it does not suppress them.
- Ego-only objects are unaffected by fusion or noise (~0.90).
- Robust across τ=1/10, geometric labels, and with CAV objects excluded (strongest effect there:
  noBA peer-only 0.628 -> 0.096, BA 0.614 -> 0.349 at σ=0.8).
- Geometric ray cast labels ~930 LiDAR-peer-only objects as co-visible (no static occluders) -> LiDAR label is the right primary.
Caveat: fusion_noBA is CoAlign's network minus BA, not an independently trained fusion model -> Phase B.

### Correction (2026-10-24): ego body in GT
The library GT contains the ego's own body (peers list it in `vehicles`); 917 of the 2,276 peer-only objects
above were the ego body. `analyze_visrecall.py` now drops it by default (`--include_ego` = old numbers). Corrected
recall @ IoU 0.7, σ 0 / 0.8: peer-only noBA 0.655 / 0.097, BA 0.639 / 0.366; co-visible noBA 0.961 / 0.824,
BA 0.960 / 0.903; peer-only = 1,359 objects (4.4 %). BA − noBA on peer-only: −0.015 at σ = 0, +0.06..+0.32
at σ ≥ 0.1. The table above is the first-version (with-ego) result.
