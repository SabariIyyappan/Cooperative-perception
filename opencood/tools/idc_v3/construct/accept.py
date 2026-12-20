# -*- coding: utf-8 -*-
"""
Accept/reject loop for constructed scenes (brief §4.2 step 7, §4.5). Runs in the `coalign` env; each scene is
recorded by construct/build.py in the `opencda` env (subprocess), then checked here:

  validation   idc_bench.validate_scenes.check_scene (format, timing, teleports, spawn overlaps, LiDAR, GT)
  labels       visibility (visrecall.compute_visibility) + planner-free labels (idc_v3.label_v3)
  condition    the conflict vehicle's label over the critical frames (T_CONF-4 s .. T_CONF-1 s): the majority
               condition must equal the target. C1 additionally needs >= min_c1_window_frames consecutive C1 frames;
               C5 needs the conflict vehicle never to interact (no C0-C3 frame)
  background   no traffic-manager car overlaps a scripted role at any frame
Accepted scenes move to --suite; rejected ones are deleted. Every attempt is a row in <log_dir>/attempts.csv; the
visibility and labels of accepted scenes are cached in <log_dir>/cache/<scene>.pkl.

A matched set: C1 is tried with up to --layout_tries layout seeds; the first accepted seed is reused for C2-C5,
each with up to --variant_tries peer/variant draws. Conditions not applicable to a template are logged as n/a.
Between scenes the CPU is allowed to cool (CARLA is paused then; no client is connected), CARLA is restarted if it
died, and generation stops when the disk would fall below --min_free_gb.

Usage:
  python opencood/tools/idc_v3/construct/accept.py --templates X1 --sets 1-10 \
      --suite ../data/idc_v3/pilot_suite --staging ../data/idc_v3/staging --log_dir ../results/idc_v3/P1/gen
"""

import argparse
import csv
import os
import pickle
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

from opencood.tools.idc.geometry import obb_overlap
from opencood.tools.idc_bench.bench_scene import BenchScenario
from opencood.tools.idc_bench.pcd_to_binary import convert as pcd_convert, files as pcd_files
from opencood.tools.idc_bench.validate_scenes import check_scene
from opencood.tools.idc_v3.label_v3 import job_scene, load_cfg

CARLA = {'name': 'carla912', 'port': 2000}
STATE = {'recorded': True}
from opencood.tools.visrecall.compute_visibility import process_scenario

HERE = os.path.dirname(os.path.abspath(__file__))
OPENCDA_PY = os.path.expanduser('~/miniconda3/envs/opencda/bin/python')
COND = ['C1', 'C2', 'C3', 'C4', 'C5']
T_CONF = 11.0
TEMPLATE_BASE = {'X1': 10000, 'X2': 20000, 'X3': 30000, 'T1': 40000, 'T2': 50000, 'M1': 60000, 'L1': 70000,
                 'L2': 80000, 'R1': 90000, 'P1': 100000}
LOG_COLS = ['time', 'template', 'matched_set', 'condition', 'layout_seed', 'variant_try', 'rc', 'decision', 'reason',
            'labelled', 'c1_run', 'window_counts', 'seq', 'town', 'occ_share', 'peer_modes', 'wall_s', 'size_mb']


# ---------------------------------------------------------------------------------------------- system
def cpu_temp():
    for h in os.listdir('/sys/class/hwmon'):
        p = os.path.join('/sys/class/hwmon', h)
        try:
            if open(os.path.join(p, 'name')).read().strip() == 'coretemp':
                return int(open(os.path.join(p, 'temp1_input')).read()) / 1000.0
        except OSError:
            continue
    return 0.0


def mean_temp(seconds=60):
    xs = []
    for _ in range(int(seconds / 5)):
        xs.append(cpu_temp())
        time.sleep(5)
    return float(np.mean(xs))


def cool_wait(start=97.0, resume=88.0, max_wait_s=300):
    m = mean_temp(30)
    if m < start:
        return
    print('%s cool_wait cpu=%.0f, pausing CARLA' % (time.strftime('%T'), m), flush=True)
    subprocess.call(['docker', 'pause', CARLA['name']], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while m > resume and time.time() - t0 < max_wait_s:    # an idle baseline above `resume` cannot be waited out
        m = mean_temp(60)
    subprocess.call(['docker', 'unpause', CARLA['name']], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print('%s cool_wait resumed cpu=%.0f' % (time.strftime('%T'), m), flush=True)


def carla_up(restart=False):
    name, port = CARLA['name'], CARLA['port']
    up = subprocess.run(['docker', 'ps', '--filter', 'name=^%s$' % name, '--format', '{{.Status}}'],
                        capture_output=True, text=True).stdout
    if restart and 'Up' in up:
        subprocess.call(['docker', 'stop', name], stdout=subprocess.DEVNULL)
        time.sleep(5)
        up = ''
    if 'Paused' in up:
        subprocess.call(['docker', 'unpause', name], stdout=subprocess.DEVNULL)
    if 'Up' not in up:
        subprocess.call(['docker', 'run', '-d', '--rm', '--name', name, '--gpus', 'all', '--net=host',
                         'carlasim/carla:0.9.12', '/bin/bash', './CarlaUE4.sh', '-RenderOffScreen', '-nosound',
                         '-carla-rpc-port=%d' % port], stdout=subprocess.DEVNULL)
        time.sleep(45)


def dir_mb(d):
    tot = 0
    for root, _, files in os.walk(d):
        for f in files:
            tot += os.path.getsize(os.path.join(root, f))
    return tot / 2 ** 20


# ---------------------------------------------------------------------------------------------- evaluation
def longest_run(seq, value, gap=1):
    """Longest run of `value`, bridging interruptions of at most `gap` frames (single-frame LiDAR flicker; the
    bridged frames are not counted)."""
    best, cur, miss = 0, 0, 0
    for x in seq:
        if x == value:
            cur, miss = cur + 1, 0
        else:
            miss += 1
            if miss > gap:
                cur = 0
        best = max(best, cur)
    return best


def evaluate(scene_dir, cfg):
    """Validation, visibility, labels and the condition decision for one recorded scene."""
    meta = yaml.safe_load(open(os.path.join(scene_dir, 'scenario_meta.yaml')))
    vis = process_scenario((scene_dir, cfg['max_cav'], 0.2, 150.0))
    val = check_scene(scene_dir, vis)
    frames, _, _ = job_scene(('bench', scene_dir, vis, cfg))
    target = meta['target_condition']
    vid = int(meta['roles']['conflict'])
    seq, times = [], []
    for key in sorted(frames, key=lambda k: int(k[1])):
        fr = frames[key]
        r = next((o for o in fr['objects'] if o['id'] == vid), None)
        seq.append(r['cond'] if r else 'absent')
        times.append(int(key[1]) * 0.05)
    # longest run of each condition within the approach (T_CONF-6 s .. T_CONF-0.5 s)
    near = [c for c, t in zip(seq, times) if T_CONF - 6.0 <= t <= T_CONF - 0.5]
    runs = {c: longest_run(near, c) for c in sorted(set(near))}
    cand = {c: n for c, n in runs.items() if c in ('C0', 'C1', 'C2', 'C3', 'C4')}   # 'bg' does not compete
    labelled = max(cand, key=cand.get) if cand else 'bg'
    c1_run = longest_run(seq, 'C1')
    interacts = any(c in ('C0', 'C1', 'C2', 'C3') for c in seq)
    code = {'C0': '0', 'C1': '1', 'C2': '2', 'C3': '3', 'C4': '4', 'bg': '.', 'absent': '_', 'cav': 'c'}
    out = {'seq': ''.join(code.get(c, '?') for c in seq), 'labelled': labelled, 'c1_run': c1_run,
           'window_counts': runs, 'validation': val,
           'vis': vis, 'labels': frames}
    problems = [p for p in val['problems'] if 'points per frame' not in p] if not val.get('pass') else []
    if problems:
        out['decision'], out['reason'] = 'reject', 'validation: ' + '; '.join(problems)
        return out
    bg = background_collision(scene_dir, meta, cfg)
    if bg:
        out['decision'], out['reason'] = 'reject', 'background collision ' + bg
        return out
    if target == 'C5':
        ok = not interacts
        reason = 'conflict vehicle interacts' if not ok else ''
    elif target == 'C3':
        # the ego sees V for most of the approach and V never has an IDC stretch
        ok = labelled == 'C3' and runs.get('C3', 0) >= 10 and c1_run < 5
        reason = '' if ok else 'C3 run %d (longest %s), C1 run %d' % (runs.get('C3', 0), labelled, c1_run)
    else:
        # C1 / C2 / C4: the target condition holds for >= 1.5 s (V becoming visible later is expected)
        need = cfg['min_c1_window_frames']
        ok = runs.get(target, 0) >= need and (target == 'C1' or c1_run < 5)
        reason = '' if ok else 'target %s run %d (need %d), longest %s, C1 run %d' % (
            target, runs.get(target, 0), need, labelled, c1_run)
    out['decision'], out['reason'] = ('accept' if ok else 'reject'), reason
    return out


def background_collision(scene_dir, meta, cfg):
    sd = BenchScenario(scene_dir, cfg)
    r = meta['roles']
    scripted = [int(r['ego']), int(r['conflict'])] + [int(o['id']) for o in r['occluder']] + \
               [int(p['id']) for p in r['peers']]
    bg = [int(b) for b in r['background']]
    si = [sd.id_index[i] for i in scripted if i in sd.id_index]
    bi = [sd.id_index[i] for i in bg if i in sd.id_index]
    if not si or not bi:
        return ''
    for ti in range(len(sd.timestamps)):
        a = sd.box[si, ti][sd.valid[si, ti]]
        b = sd.box[bi, ti][sd.valid[bi, ti]]
        if len(a) and len(b) and obb_overlap(a[:, None], b[None]).any():
            return 'at %s' % sd.timestamps[ti]
    return ''


# ---------------------------------------------------------------------------------------------- loop
TOWNS = []                                                  # --towns; empty: build.py draws the town (v3 pilot)


def pick_town(seed):
    """Town of a layout seed, so every condition of a matched set gets the same one."""
    return random.Random(seed * 17 + 5).choice(TOWNS)


def build(template, seed, cond, mset, vtry, staging, timeout=1200):
    cmd = [OPENCDA_PY, os.path.join(HERE, 'build.py'), '--template', template, '--layout_seed', str(seed),
           '--condition', cond, '--matched_set', str(mset), '--variant_try', str(vtry), '--out_root', staging,
           '--port', str(CARLA['port'])]
    if TOWNS:
        cmd += ['--town', pick_town(seed)]
    t = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        rc, out = -9, 'timeout'
    plan = {}
    for line in out.splitlines():
        if line.startswith('PLAN '):
            import json
            plan = json.loads(line[5:])
    return rc, out, plan, time.time() - t


def log_row(path, row):
    new = not os.path.isfile(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in LOG_COLS})


PREV = {}                                                   # (template, set, cond, seed, try) -> decision


def try_scene(args, cfg, template, mset, cond, seed, vtry, log):
    name = '%s_m%03d_%s' % (template, mset, cond)
    final = os.path.join(args.suite, name)
    if os.path.isfile(os.path.join(final, 'scenario_meta.yaml')):
        return 'exists'
    prev = PREV.get((template, str(mset), cond, str(seed), str(vtry)))
    if prev in ('reject', 'nolayout', 'n/a', 'nopeer'):       # same seed and draw already tried: deterministic, skip
        return prev
    if shutil.disk_usage(args.suite).free / 2 ** 30 < args.min_free_gb:
        raise SystemExit('disk below %d GB free: stopping' % args.min_free_gb)
    carla_up()
    if STATE['recorded']:                                   # cool only after a scene was actually recorded
        cool_wait()
    stage = os.path.join(args.staging, name)
    shutil.rmtree(stage, ignore_errors=True)
    rc, out, plan, wall = build(template, seed, cond, mset, vtry, args.staging)
    STATE['recorded'] = rc == 0
    row = {'time': time.strftime('%F %T'), 'template': template, 'matched_set': mset, 'condition': cond,
           'layout_seed': seed, 'variant_try': vtry, 'rc': rc, 'town': plan.get('town', ''),
           'occ_share': round(plan.get('occ_share', {}).get('share', float('nan')), 3) if plan.get('occ_share') else '',
           'peer_modes': '|'.join(plan.get('peer_modes', [])), 'wall_s': round(wall)}
    if rc != 0:
        row['decision'] = {3: 'nolayout', 4: 'n/a', 5: 'nopeer', 6: 'n/a'}.get(rc, 'error')
        row['reason'] = out.strip().splitlines()[-1][:200] if out.strip() else ''
        if rc not in (3, 4, 5, 6):
            print(out[-2000:], flush=True)
            carla_up(restart=True)
        shutil.rmtree(stage, ignore_errors=True)
        log_row(log, row)
        return row['decision']
    for f in pcd_files([stage]):                            # binary PCD (3x smaller, faster to read), verified
        pcd_convert(f)                                      # value by value by the v2 tool
    ev = evaluate(stage, cfg)
    row.update({'decision': ev['decision'], 'reason': ev['reason'], 'labelled': ev['labelled'],
                'c1_run': ev['c1_run'], 'window_counts': ev['window_counts'], 'seq': ev['seq'], 'size_mb': round(dir_mb(stage))})
    if ev['decision'] == 'accept':
        os.makedirs(args.suite, exist_ok=True)
        shutil.move(stage, final)
        os.makedirs(os.path.join(args.log_dir, 'cache'), exist_ok=True)
        with open(os.path.join(args.log_dir, 'cache', name + '.pkl'), 'wb') as f:
            pickle.dump({'vis': ev['vis'], 'labels': ev['labels'], 'validation': ev['validation']}, f)
    elif args.keep_rejected:
        dst = os.path.join(args.staging, 'rejected', '%s_s%d_t%d' % (name, seed, vtry))
        shutil.rmtree(dst, ignore_errors=True)
        shutil.move(stage, dst)
    else:
        shutil.rmtree(stage, ignore_errors=True)
    log_row(log, row)
    print('%s %s seed %d try %d: %s %s' % (time.strftime('%T'), name, seed, vtry, ev['decision'], ev['reason']),
          flush=True)
    return ev['decision']


def parse_sets(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--templates', nargs='+', required=True)
    ap.add_argument('--sets', required=True, help='e.g. 1-10')
    ap.add_argument('--conditions', nargs='+', default=COND)
    ap.add_argument('--suite', required=True)
    ap.add_argument('--staging', required=True)
    ap.add_argument('--log_dir', required=True)
    ap.add_argument('--layout_tries', type=int, default=6)
    ap.add_argument('--variant_tries', type=int, default=3)
    ap.add_argument('--min_free_gb', type=float, default=40.0)
    ap.add_argument('--keep_rejected', action='store_true', help='keep rejected scenes in <staging>/rejected (debug)')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--carla_name', default='carla912')
    ap.add_argument('--towns', nargs='+', default=[], help='draw the town from these (default: build.py draws it)')
    args = ap.parse_args()
    TOWNS[:] = args.towns
    CARLA.update(name=args.carla_name, port=args.port)
    cfg = load_cfg()
    for d in (args.suite, args.staging, args.log_dir):
        os.makedirs(d, exist_ok=True)
    log = os.path.join(args.log_dir, 'attempts.csv')
    if os.path.isfile(log):                                 # resume: remember earlier outcomes per attempt
        for r in csv.DictReader(open(log)):
            PREV[(r['template'], r['matched_set'], r['condition'], r['layout_seed'], r['variant_try'])] = r['decision']
    for template in args.templates:
        for mset in parse_sets(args.sets):
            base = TEMPLATE_BASE[template] + 100 * mset
            seed = None
            c1_name = os.path.join(args.suite, '%s_m%03d_C1' % (template, mset), 'scenario_meta.yaml')
            if os.path.isfile(c1_name):
                seed = int(yaml.safe_load(open(c1_name))['layout_seed'])
            else:
                for k in range(args.layout_tries):
                    d = try_scene(args, cfg, template, mset, 'C1', base + k, 0, log)
                    if d in ('accept', 'exists'):
                        seed = base + k
                        break
            if seed is None:
                print('%s set %d: no accepted C1 after %d layouts' % (template, mset, args.layout_tries), flush=True)
                continue
            for cond in [c for c in args.conditions if c != 'C1']:
                for vt in range(args.variant_tries):
                    d = try_scene(args, cfg, template, mset, cond, seed, vt, log)
                    if d in ('accept', 'exists', 'n/a'):
                        break                               # 'nopeer' and 'reject' retry with another draw


if __name__ == '__main__':
    main()
