# -*- coding: utf-8 -*-
"""
Scene generator (runs in the `opencda` env against a CARLA 0.9.12 server).

  plain     OPV2V-like traffic: 2-5 connected cars near each other on autopilot plus background traffic.
            Used for the E2 loader and domain-gap checks.
  scenario  a staged conflict from scenarios/<type>.yaml (see scenarios.py), with its benign twin.

Every scene is written by recorder.Recorder in OPV2V format under <out_root>/<scene name>/ with
scenario_meta.yaml (type, all sampled parameters, role ids, seed, versions) and gt_actors.yaml.

Usage:
  python opencood/tools/idc_bench/generate.py plain --town Town05 --seed 1 --out_root ../data/idc_bench/pilot_plain
"""

import argparse
import os
import random
import sys
import time

import carla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recorder import Recorder  # noqa: E402

CAV_BP = 'vehicle.lincoln.mkz_2017'     # OPV2V CAV body (half extent 2.45 x 1.06) (CAV_HALF_EXTENT in compute_visibility)


def connect(host, port, town):
    client = carla.Client(host, port)
    client.set_timeout(60.0)
    world = client.get_world()
    if not world.get_map().name.endswith(town):
        world = client.load_world(town)
    return client, world


def check_agent_order(cav_ids):
    """The OpenCOOD loader takes the first folder in string order as ego."""
    s = [str(i) for i in cav_ids]
    return sorted(s) == s


def spawn_cavs(world, rng, n, max_spread=60.0, tries=200):
    """
    n connected cars on spawn points within max_spread of the first one and on the same road (OPV2V's
    connected cars share a road; peers behind buildings would differ from it); ego spawned first.
    """
    bl = world.get_blueprint_library()
    cmap = world.get_map()
    sp = cmap.get_spawn_points()
    road = {i: cmap.get_waypoint(p.location).road_id for i, p in enumerate(sp)}
    for _ in range(tries):
        i0 = rng.randrange(len(sp))
        first = sp[i0]
        near = [p for i, p in enumerate(sp) if road[i] == road[i0] and
                8.0 < p.location.distance(first.location) < max_spread]
        if len(near) < n - 1:
            continue
        picks = [first] + rng.sample(near, n - 1)
        cars = []
        for p in picks:
            v = world.try_spawn_actor(bl.find(CAV_BP), p)
            if v is None:
                break
            cars.append(v)
        if len(cars) == n and check_agent_order([c.id for c in cars]):
            return cars
        for c in cars:
            c.destroy()
    raise RuntimeError('could not place connected cars')


# OpenCDA sim_api.car_blueprint_filter for CARLA 0.9.11 (the OPV2V era), in 0.9.12 names; the 2020 models,
# trucks, vans and emergency vehicles added later are excluded so the vehicle set matches OPV2V's
OPV2V_CAR_BPS = ['vehicle.audi.a2', 'vehicle.audi.tt', 'vehicle.dodge.charger_police', 'vehicle.jeep.wrangler_rubicon',
                 'vehicle.chevrolet.impala', 'vehicle.mini.cooper_s', 'vehicle.audi.etron', 'vehicle.mercedes.coupe',
                 'vehicle.bmw.grandtourer', 'vehicle.toyota.prius', 'vehicle.citroen.c3', 'vehicle.ford.mustang',
                 'vehicle.tesla.model3', 'vehicle.lincoln.mkz_2017', 'vehicle.seat.leon', 'vehicle.nissan.patrol',
                 'vehicle.nissan.micra']


def spawn_background(world, rng, n, exclude):
    lib = world.get_blueprint_library()
    bl = [lib.find(b) for b in OPV2V_CAR_BPS]
    sp = [p for p in world.get_map().get_spawn_points()
          if all(p.location.distance(e.get_location()) > 8.0 for e in exclude)]
    rng.shuffle(sp)
    out = []
    for p in sp[:n]:
        bp = rng.choice(bl)
        if bp.has_attribute('color'):
            bp.set_attribute('color', rng.choice(bp.get_attribute('color').recommended_values))
        v = world.try_spawn_actor(bp, p)
        if v is not None:
            out.append(v)
    return out


def configure_tm(tm, vehicles):
    """OpenCDA's carla_traffic_manager defaults used for OPV2V: speed -10 %, lights ignored, lane changes on."""
    tm.set_global_distance_to_leading_vehicle(2.5)
    tm.global_percentage_speed_difference(-10)
    for v in vehicles:
        v.set_autopilot(True, tm.get_port())
        tm.ignore_lights_percentage(v, 100)
        tm.auto_lane_change(v, True)


def run_plain(args):
    rng = random.Random(args.seed)
    client, world = connect(args.host, args.port, args.town)
    name = 'plain_%s_seed%04d' % (args.town, args.seed)
    out = os.path.join(args.out_root, name)
    os.makedirs(out, exist_ok=True)
    rec = Recorder(client, out, seed=args.seed)
    actors = []
    try:
        n_cav = rng.randint(2, 5)
        cavs = spawn_cavs(world, rng, n_cav)
        actors += cavs
        bg = spawn_background(world, rng, rng.randint(30, 60), cavs)
        actors += bg
        tm_port = rec.tm.get_port()
        configure_tm(rec.tm, cavs + bg)
        for c in cavs:
            rec.add_vehicle_agent(c)
        t0 = time.time()
        n_ticks = 60 + int(args.seconds / 0.05)
        for _ in range(n_ticks):
            rec.tick()
        meta = {'type': 'plain', 'town': args.town, 'seed': args.seed, 'n_cav': n_cav,
                'cav_ids': [c.id for c in cavs], 'n_background': len(bg),
                'carla_server': client.get_server_version(), 'carla_client': client.get_client_version(),
                'saved_frames': len(rec.saved), 'wall_s': round(time.time() - t0, 1)}
        rec.finish(meta)
        print('saved', len(rec.saved), 'frames ->', out, 'in %.0fs' % (time.time() - t0))
    finally:
        rec.close()
        client.apply_batch([carla.command.DestroyActor(a) for a in actors])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd')
    p = sub.add_parser('plain')
    p.add_argument('--town', default='Town05')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--seconds', type=float, default=15.0)
    p.add_argument('--out_root', required=True)
    for q in (p,):
        q.add_argument('--host', default='localhost')
        q.add_argument('--port', type=int, default=2000)
    args = ap.parse_args()
    if args.cmd == 'plain':
        run_plain(args)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
