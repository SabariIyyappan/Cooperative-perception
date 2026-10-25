# -*- coding: utf-8 -*-
"""
IDC stage 10: figures for the gate report.

  fig_e3_lorenz.png       share of positive CNS vs share of objects (shared vs ego-visible)
  fig_e6_ap_vs_idc_<iou>  AP, all-object recall, sole-source recall and IDC-Recall vs pose noise
  fig_cases/<...>.png     BEV of IDC / irrelevant cases: ego path, both plans, the object

Usage:
  python opencood/tools/idc/plot_idc.py --phase1 ../results/idc/phase1 --phase2 ../results/idc/phase2 \
      [--cases 10 --data_dir dataset/OPV2V/test]
"""

import argparse
import csv
import os
import pickle
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from opencood.tools.idc.geometry import box_corners

MODES = {'fusion_BA': ('CoAlign (BA)', '#1f77b4'), 'fusion_noBA': ('Fusion w/o BA', '#ff7f0e'),
         'ego_only': ('Ego only', '#7f7f7f')}


def lorenz(phase1):
    path = os.path.join(phase1, 'e3_lorenz.pkl')
    if not os.path.isfile(path):
        return
    with open(path, 'rb') as f:
        curves = pickle.load(f)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for name, color in (('shared', '#1f77b4'), ('ego_visible', '#7f7f7f')):
        if name in curves and len(curves[name][0]):
            frac, cum = curves[name]
            ax.plot(np.r_[0, frac] * 100, np.r_[0, cum] * 100, color=color,
                    label='shared (sole + multi)' if name == 'shared' else 'ego-visible (null)')
    ax.plot([0, 100], [0, 100], ':', color='#bbbbbb', lw=1)
    ax.axvline(5, color='#d62728', lw=0.8, ls='--')
    ax.set_xlabel('objects, sorted by CNS (%)')
    ax.set_ylabel('share of positive CNS (%)')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(phase1, 'fig_e3_lorenz.png'), dpi=180)
    plt.close(fig)


def ap_vs_idc(phase2, iou, tag=''):
    path = os.path.join(phase2, f'e6_recall{tag}.csv')
    if not os.path.isfile(path):
        return
    d = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            if float(r['iou']) != iou or r['metric'] not in ('AP', 'recall'):
                continue
            k = 'AP' if r['metric'] == 'AP' else r['cls']
            d[(r['mode'], k)][float(r['noise'])] = (float(r['value']), r['ci_lo'], r['ci_hi'])
    panels = (('AP', f'AP@{iou}'), ('all', 'recall, all objects'), ('sole_source', 'recall, sole-source'),
              ('idc', 'IDC-Recall'))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, (k, title) in zip(axes, panels):
        if all(np.isnan(v[0]) for m in MODES for v in d.get((m, k), {}).values()):
            ax.text(0.5, 0.5, 'no instances inside\nthe detection range', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#666666')
        for mode, (lab, col) in MODES.items():
            if (mode, k) not in d:
                continue
            xs = sorted(d[(mode, k)])
            ys = [d[(mode, k)][x][0] for x in xs]
            lo = [float(d[(mode, k)][x][1] or 'nan') for x in xs]
            hi = [float(d[(mode, k)][x][2] or 'nan') for x in xs]
            ax.plot(xs, ys, 'o-', color=col, label=lab, ms=3)
            ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('pose noise σ (m, °)')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('value')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(phase2, f'fig_e6_ap_vs_idc_iou{iou}{tag}.png'), dpi=180)
    plt.close(fig)


def cases(phase1, data_dir, n):
    from opencood.tools.idc.label_idc import FrameLabeler
    from opencood.tools.idc.planner_pdm import gt_observation
    from opencood.tools.idc.scene_builder import ScenarioData
    with open(os.path.join(phase1, 'labels_test.pkl'), 'rb') as f:
        L = pickle.load(f)
    cfg, frames = L['meta']['cfg'], L['frames']
    rng = np.random.default_rng(cfg['seed'])
    idc = [(k, r['id']) for k, fr in frames.items() for r in fr['objects'] if r['idc']]
    irr = [(k, r['id']) for k, fr in frames.items() for r in fr['objects']
           if r['coop_irrelevant'] and r['cls'] == 'sole_source' and not r['is_cav']]
    out = os.path.join(phase1, 'fig_cases')
    os.makedirs(out, exist_ok=True)
    lab = FrameLabeler(cfg)
    sds = {}
    for kind, pool in (('idc', idc), ('irrelevant', irr)):
        if not pool:
            continue
        pick = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        for p in pick:
            (s, ts), oid = pool[p]
            if s not in sds:
                sds[s] = ScenarioData(os.path.join(data_dir, s), cfg)
            sd = sds[s]
            sc = sd.build_frame(sd.timestamps.index(ts), K=lab.K)
            prep = lab.planner.prepare(sc)
            j = int(np.where(sc['objects']['ids'] == oid)[0][0])
            rec = frames[(s, ts)]
            known = np.array([r['known_full'] for r in rec['objects']])
            full = lab.planner.plan(prep, known)
            m = known.copy()
            m[j] = False
            wo = lab.planner.plan(prep, m)
            gt = gt_observation(sc)
            H = lab.H
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(sc['path'].xy[:, 0], sc['path'].xy[:, 1], '-', color='#cccccc', lw=6, zorder=0)
            for i, gid in enumerate(gt['ids']):
                ok = gt['valid'][i, :H + 1]
                if not ok.any():
                    continue
                col = '#d62728' if gid == oid else ('#1f77b4' if gid in sc['objects']['ids'][known] else '#999999')
                tr = gt['boxes'][i, :H + 1][ok]
                ax.plot(tr[:, 0], tr[:, 1], '-', color=col, lw=0.8)
                c = box_corners(tr[0])
                ax.fill(c[:, 0], c[:, 1], color=col, alpha=0.5)
            for pl, col, lab_ in ((full, '#2ca02c', f"with o: {full['decision']}"),
                                  (wo, '#9467bd', f"without o: {wo['decision']}")):
                b = pl['box'][:H + 1]
                ax.plot(b[:, 0], b[:, 1], '.', color=col, ms=3, label=lab_)
                c = box_corners(b[-1])
                ax.fill(c[:, 0], c[:, 1], color=col, alpha=0.3)
            e = sc['ego']['box']
            ax.set_xlim(e[0] - 45, e[0] + 45)
            ax.set_ylim(e[1] - 45, e[1] + 45)
            ax.set_aspect('equal')
            r = next(r for r in rec['objects'] if r['id'] == oid)
            ax.set_title(f'{kind}: {s} {ts} obj {oid}\nsrc={r["S"]} ttc_wo={r["ttc_wo"]:.1f} '
                         f'coll_wo={r["coll_wo"]} cns={r["cns"]:.2f}', fontsize=8)
            ax.legend(frameon=False, fontsize=7, loc='lower left')
            fig.tight_layout()
            fig.savefig(os.path.join(out, f'{kind}_{s}_{ts}_{oid}.png'), dpi=130)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase1', required=True)
    ap.add_argument('--phase2', default=None)
    ap.add_argument('--cases', type=int, default=0)
    ap.add_argument('--data_dir', default=None)
    args = ap.parse_args()
    lorenz(args.phase1)
    if args.phase2:
        for iou in (0.5, 0.7):
            ap_vs_idc(args.phase2, iou)
    if args.cases and args.data_dir:
        cases(args.phase1, args.data_dir, args.cases)


if __name__ == '__main__':
    main()
