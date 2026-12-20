# -*- coding: utf-8 -*-
"""
OPV2V environment settings for v3 recording (brief §1), applied on top of the v2 idc_bench modules without
editing them. Runs in the `opencda` env (CARLA 0.9.12 client).

  setup()        puts idc_bench on sys.path (v2 modules import each other by plain name), applies the v3 LiDAR
                 overrides from v3_config.yaml to recorder.LIDAR_ATTRS, returns (recorder, generate, scenarios)
  plain          CLI: OPV2V-like plain traffic with the v3 LiDAR (calibration and env-match scenes)

Usage:
  python opencood/tools/idc_v3/construct/env.py plain --town Town05 --seed 1 --seconds 5 --out_root ../data/idc_v3/plain
"""

import argparse
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
BENCH = os.path.join(os.path.dirname(V3), 'idc_bench')


def v3_config():
    with open(os.path.join(V3, 'v3_config.yaml')) as f:
        return yaml.safe_load(f)


def setup(lidar_overrides=None):
    if BENCH not in sys.path:
        sys.path.insert(0, BENCH)
    import recorder
    import generate
    import scenarios
    ov = dict(v3_config().get('lidar_overrides', {}))
    ov.update(lidar_overrides or {})
    recorder.LIDAR_ATTRS.update(ov)
    return recorder, generate, scenarios


def spawn_background_near(world, rng, n, center, r_min, r_max, exclude, avoid=None, pool=None):
    """
    OPV2V-car-set background vehicles on spawn points r_min..r_max from `center` (carla.Location), at least 8 m from
    every actor in `exclude`; avoid(location) -> True rejects a point (e.g. on a scripted role's path).
    Falls back to waypoints on driving lanes when the map has too few spawn points nearby.
    Call after a world tick: freshly spawned actors report location (0, 0, 0) until then.
    """
    import carla
    _, generate, _ = setup()
    lib = world.get_blueprint_library()
    bl = [lib.find(b) for b in (pool or generate.OPV2V_CAR_BPS)]
    cand = [p for p in world.get_map().get_spawn_points() if r_min <= p.location.distance(center) <= r_max]
    if len(cand) < n:
        for w in world.get_map().generate_waypoints(12.0):
            if w.lane_type == carla.LaneType.Driving and r_min <= w.transform.location.distance(center) <= r_max:
                tf = w.transform
                tf.location.z += 0.5
                cand.append(tf)
    rng.shuffle(cand)
    out, placed = [], [e.get_location() for e in exclude]
    for p in cand:
        if len(out) >= n:
            break
        if any(p.location.distance(q) < 8.0 for q in placed) or (avoid is not None and avoid(p.location)):
            continue
        bp = rng.choice(bl)
        if bp.has_attribute('color'):
            bp.set_attribute('color', rng.choice(bp.get_attribute('color').recommended_values))
        v = world.try_spawn_actor(bp, p)
        if v is not None:
            out.append(v)
            placed.append(p.location)
    return out


def run_plain(args):
    """generate.run_plain with OPV2V-like background density around the connected cars (v3)."""
    import random
    import time
    import carla
    recorder, generate, _ = setup()
    cfg = v3_config()['background']
    rng = random.Random(args.seed)
    client, world = generate.connect(args.host, args.port, args.town)
    if args.port != 2000:                                   # own traffic-manager port, as in build.py
        _tm = client.get_trafficmanager
        client.get_trafficmanager = lambda port=None, _tm=_tm: _tm(port or args.port + 6000)
    name = 'plain_%s_seed%04d' % (args.town, args.seed)
    out = os.path.join(args.out_root, name)
    if os.path.isfile(os.path.join(out, 'scenario_meta.yaml')):
        print('exists, skipping', name)
        return
    os.makedirs(out, exist_ok=True)
    rec = recorder.Recorder(client, out, seed=args.seed)
    actors = []
    try:
        n_cav = rng.randint(2, 5)
        cavs = generate.spawn_cavs(world, rng, n_cav)
        actors += cavs
        world.tick()            # actor locations read as (0, 0, 0) until the first tick after spawning
        n_bg = rng.randint(*(args.bg_n or cfg['n']))
        near = []
        if args.bg_close:                                   # A3 test: this many of them within 40 m of the ego
            near = spawn_background_near(world, rng, min(args.bg_close, n_bg), cavs[0].get_location(),
                                         cfg['near_r_m'][0], 40.0, cavs)
            actors += near
            world.tick()
        bg = spawn_background_near(world, rng, n_bg - len(near), cavs[0].get_location(), cfg['near_r_m'][0],
                                   cfg['near_r_m'][1], cavs + near)
        actors += bg
        bg = near + bg
        generate.configure_tm(rec.tm, cavs + bg)
        for c in cavs:
            rec.add_vehicle_agent(c)
        t0 = time.time()
        for _ in range(60 + int(args.seconds / 0.05)):
            rec.tick()
        meta = {'type': 'plain', 'generator': 'idc_v3', 'town': args.town, 'seed': args.seed, 'n_cav': n_cav,
                'cav_ids': [c.id for c in cavs], 'n_background': len(bg), 'n_background_target': n_bg, 'n_background_close': len(near),
                'lidar': dict(recorder.LIDAR_ATTRS),
                'carla_server': client.get_server_version(), 'carla_client': client.get_client_version(),
                'saved_frames': len(rec.saved), 'wall_s': round(time.time() - t0, 1)}
        rec.finish(meta)
        print('saved', len(rec.saved), 'frames ->', out, 'in %.0fs' % (time.time() - t0), flush=True)
    finally:
        rec.close()
        client.apply_batch([carla.command.DestroyActor(a) for a in actors])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plain')
    p.add_argument('--town', default='Town05')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--seconds', type=float, default=15.0)
    p.add_argument('--out_root', required=True)
    p.add_argument('--host', default='localhost')
    p.add_argument('--port', type=int, default=2000)
    p.add_argument('--lidar', nargs='*', default=[], help='key=value LiDAR attribute overrides (calibration)')
    p.add_argument('--bg_n', type=int, nargs=2, default=None, help='background count range (default: v3_config)')
    p.add_argument('--bg_close', type=int, default=0, help='spawn this many of the background cars within 40 m')
    args = ap.parse_args()
    ov = {k: yaml.safe_load(v) for k, v in (kv.split('=', 1) for kv in args.lidar)}
    recorder, generate, _ = setup(ov)
    print('LiDAR', recorder.LIDAR_ATTRS, flush=True)
    run_plain(args)


if __name__ == '__main__':
    main()
