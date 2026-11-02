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
import math
import os
import random
import sys
import time

import carla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recorder import Recorder  # noqa: E402
from scenarios import OCCLUDER_BPS  # noqa: E402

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

# ======================================================================== staged scenarios
def _bp(world, rng, name=None, pool=None):
    lib = world.get_blueprint_library()
    bp = lib.find(name) if name else lib.find(rng.choice(pool))
    if bp.has_attribute('color'):
        bp.set_attribute('color', rng.choice(bp.get_attribute('color').recommended_values))
    return bp


def _neighbour(wp, side):
    nb = wp.get_left_lane() if side == 'left' else wp.get_right_lane()
    if nb is None or nb.lane_id * wp.lane_id <= 0:
        return None
    if nb.lane_type not in (carla.LaneType.Driving, carla.LaneType.Parking, carla.LaneType.Shoulder):
        return None
    return nb


def build_junction_layout(world, rng, spec, P, t_conf, twin):
    """S1 / S2: returns dict of role specs (routes, kinematics) or None if the layout is infeasible."""
    from scenarios import Route, junction_pairs, make_route, walk
    cands = junction_pairs(world.get_map(), spec['layout'])
    if not cands:
        return None
    a, b, conf, jid = rng.choice(cands)
    ve, vh = P['ego_speed'], P['hazard_speed']
    t_h = t_conf + P['offset_s']
    ego_route = make_route(a, before=ve * t_conf + 25.0, after=40.0)
    haz_route = make_route(b, before=vh * t_h + 25.0, after=40.0)
    se_c, de = ego_route.project(conf)
    sh_c, dh = haz_route.project(conf)
    if de > 1.0 or dh > 1.0:
        return None
    se0, sh0 = se_c - ve * t_conf, sh_c - vh * t_h
    if se0 < 0 or sh0 < 0:
        return None
    sh_entry, _ = haz_route.project([b[0].transform.location.x, b[0].transform.location.y])
    roles = {
        'ego': dict(route=ego_route, s0=se0, v=ve, bp=CAV_BP, cav=True),
        'hazard': dict(route=haz_route, s0=sh0, v=vh, pool=True,
                       s_stop=(sh_entry - P['benign_stop_before_m']) if twin else None),
    }
    # occluder: stationary truck/van in a lane next to the hazard's incoming lane, near the junction
    if rng.random() < spec['occluder_prob']:
        side = 'left' if spec['layout'] == 'left_turn' else rng.choice(['right', 'left'])
        back = rng.uniform(4.0, 14.0) if spec['layout'] == 'crossing' else rng.uniform(2.0, 6.0)
        prev = b[0].previous(back)
        nb = _neighbour(prev[0], side) if prev else None
        if nb is not None:
            occ_route = make_route((nb, nb), before=0.0, after=1.0)
            roles['occluder'] = dict(route=occ_route, s0=0.0, v=0.0,
                                     bp=rng.choice(spec.get('occluder_bps', OCCLUDER_BPS)))
    # peers, sampled from traffic positions
    peers = []
    for k in range(P['n_peers']):
        mode = rng.choice(spec['peer_modes'])
        gap = rng.uniform(12.0, 30.0)
        if mode == 'follow_ego':
            peers.append(dict(mode=mode, route=ego_route, s0=se0 - gap, v=ve))
        elif mode == 'behind_hazard':
            peers.append(dict(mode=mode, route=haz_route, s0=sh0 - gap, v=vh,
                              s_stop=(sh_entry - P['benign_stop_before_m'] - gap) if twin else None))
        elif mode == 'cross_far':
            # tuning round (DECISIONS 10): moving car on the hazard's road from the far side of the junction,
            # stopping at the line; its lane is the opposite lane of the hazard's exit road
            opp = b[1].get_left_lane()
            if opp is None or opp.lane_id * b[1].lane_id > 0 or opp.lane_type != carla.LaneType.Driving:
                continue
            back = walk(opp, gap + 30.0, forward=False)
            if len(back) < 2:
                continue
            r = Route([w.transform for w in back])
            s_line, _ = r.project([opp.transform.location.x, opp.transform.location.y])
            peers.append(dict(mode=mode, route=r, s0=max(s_line - gap - vh * t_conf * 0.5, 0.0),
                              v=vh * rng.uniform(0.6, 1.0), s_stop=s_line - 2.0))
        else:                                              # waiting at another approach of the junction
            def approach(c):
                pr = c[0].previous(2.0)
                return pr[0].road_id if pr else None
            used = {approach(a), approach(b)}
            others = []
            for c in world.get_map().get_waypoint(carla.Location(x=float(conf[0]), y=float(conf[1]))) \
                    .get_junction().get_waypoints(carla.LaneType.Driving):
                if approach(c) in used:
                    continue
                prev = c[0].previous(rng.uniform(3.0, 15.0))
                if not prev:
                    continue
                xy = [prev[0].transform.location.x, prev[0].transform.location.y]
                if ego_route.project(xy)[1] < 4.0 or haz_route.project(xy)[1] < 4.0:
                    continue                               # never on (or next to) the ego / hazard path
                others.append(prev[0])
            if not others:
                continue
            w = rng.choice(others)
            peers.append(dict(mode=mode, route=make_route((w, w), before=0.0, after=1.0), s0=0.0, v=0.0))
    peers = [p for p in peers if p['s0'] >= 0]             # a follower that would start before the route: dropped
    roles['peers'] = peers
    roles['conflict_xy'] = [float(conf[0]), float(conf[1])]
    roles['junction_id'] = jid
    return roles


def build_highway_layout(world, rng, spec, P, t_conf, twin):
    """S5 cut-in: ego and lead truck in one lane, hazard alongside the truck in the adjacent lane."""
    from scenarios import highway_pairs, Route, walk
    cands = highway_pairs(world.get_map())
    if not cands:
        return None
    wp, nb, side = rng.choice(cands)
    ve = P['ego_speed']
    vh = ve - P['hazard_slower_mps']
    L = ve * (t_conf + 3.0) + 80.0
    ego_back = walk(wp, ve * t_conf + 30.0, forward=False)
    ego_route = Route([w.transform for w in ego_back[:-1] + walk(wp, L)])
    # lane offset of the neighbour relative to the ego lane (CARLA +y right)
    lat = (1 if side == 'right' else -1) * wp.lane_width
    s_wp, _ = ego_route.project([wp.transform.location.x, wp.transform.location.y])
    se0 = s_wp - ve * t_conf
    if se0 < 0:
        return None
    ego_len = 4.9
    t_lc = P['lane_change_s']
    t_c0 = t_conf - t_lc / 2                    # lane change starts here; centre crosses the boundary at t_conf
    if spec.get('geometry', 'lead_truck') == 'adjacent_truck':
        # tuning round (DECISIONS 10): at the conflict time the truck drives in the adjacent lane slightly ahead
        # of the ego, between the ego and the hazard, and the hazard drives just ahead of the truck in that lane
        # and cuts into the ego's lane. Truck and hazard share the hazard's speed (no rear-end between them); the
        # faster ego approaches from behind with the hazard hidden by the truck.
        truck_c0 = se0 + (ve - vh) * t_conf + P['truck_ahead_m']
        sh0 = truck_c0 + 4.0 + P['hazard_gap_m'] + ego_len / 2
        truck_v = vh
    else:
        truck_c0 = se0 + ego_len / 2 + P['truck_gap_m'] + 4.0
        sh0 = truck_c0 + P['hazard_offset_m']
        truck_v = ve
    def lateral(t, lat=lat, t_c0=t_c0, t_lc=t_lc, twin=twin):
        if twin or t <= t_c0:
            return lat
        f = min((t - t_c0) / t_lc, 1.0)
        return lat * (1 - (3 * f ** 2 - 2 * f ** 3))
    roles = {
        'ego': dict(route=ego_route, s0=se0, v=ve, bp=CAV_BP, cav=True),
        'occluder': dict(route=ego_route, s0=truck_c0, v=truck_v, bp='vehicle.carlamotors.carlacola',
                         lateral=(lambda t, lat=lat: lat) if spec.get('geometry') == 'adjacent_truck' else None),
        'hazard': dict(route=ego_route, s0=sh0, v=vh, pool=True, lateral=lateral),
    }
    peers = []
    for k in range(P['n_peers']):
        mode = rng.choice(spec['peer_modes'])
        gap = rng.uniform(12.0, 30.0)
        if mode == 'follow_ego':
            peers.append(dict(mode=mode, route=ego_route, s0=se0 - gap, v=ve))
        elif mode == 'adjacent_behind':
            peers.append(dict(mode=mode, route=ego_route, s0=sh0 - gap, v=vh, lateral=(lambda t, lat=lat: lat)))
        else:
            peers.append(dict(mode=mode, route=ego_route, s0=truck_c0 + gap, v=ve))
    peers = [p for p in peers if p['s0'] >= 0]
    roles['peers'] = peers
    c = ego_route.pose(sh0 + vh * t_conf, lat / 2)     # hazard centre on the lane boundary at t_conf
    roles['conflict_xy'] = [c.location.x, c.location.y]
    return roles


def run_scenario(args):
    import yaml as _yaml
    from scenarios import Kinematic, sample_params, OPV2V_CAR_BPS as POOL
    here = os.path.dirname(os.path.abspath(__file__))
    spec = _yaml.safe_load(open(os.path.join(here, 'scenarios', args.type + '.yaml')))
    bench = _yaml.safe_load(open(os.path.join(here, 'bench_config.yaml')))
    for twin in ((False, True) if args.twin else (False,)):
        rng = random.Random(args.seed)
        town = rng.choice(spec['towns'])
        P = sample_params(rng, {k: v for k, v in spec.items() if k not in ('type', 'layout', 'towns', 'peer_modes', 'geometry',
                                                                   'occluder_bps')})
        P.update({'benign_stop_before_m': bench['benign_stop_before_m']})
        client, world = connect(args.host, args.port, town)
        name = '%s_seed%04d%s' % (spec['type'], args.seed, '_benign' if twin else '')
        out = os.path.join(args.out_root, name)
        if os.path.isfile(os.path.join(out, 'scenario_meta.yaml')):
            print('exists, skipping', name)
            continue
        t_conf = bench['warmup_s'] + bench['window_before_conflict_s']
        t_end = t_conf + bench['window_after_conflict_s']
        build = build_highway_layout if spec['layout'] == 'highway' else build_junction_layout
        roles = None
        for _ in range(30):
            roles = build(world, rng, spec, P, t_conf, twin)
            if roles is not None:
                break
        if roles is None:
            print('no feasible layout for', name)
            return
        os.makedirs(out, exist_ok=True)
        rec = Recorder(client, out, seed=args.seed)
        movers, actors = [], []
        try:
            skipped = []

            def spawn(role, d, bp=None, optional=False):
                bpo = _bp(world, rng, name=bp or d.get('bp'), pool=POOL if d.get('pool') or not (bp or d.get('bp')) else None)
                k = Kinematic(world, bpo, d['route'], d['s0'], d['v'], s_stop=d.get('s_stop'),
                              a_stop=bench['benign_decel_mps2'], lateral=d.get('lateral'), role=role)
                if k.actor is None:
                    if optional:
                        skipped.append(role)
                        return None
                    raise RuntimeError('spawn failed: ' + role)
                movers.append(k)
                actors.append(k.actor)
                return k
            # drop peers whose start is within 6 m of an already placed role (spawn overlaps)
            def start_xy(d):
                tf = d['route'].pose(d['s0'], d['lateral'](0.0) if d.get('lateral') else 0.0)
                return (tf.location.x, tf.location.y)
            placed = [start_xy(roles[r]) for r in ('ego', 'hazard', 'occluder') if r in roles]
            kept = []
            for p in roles['peers']:
                xy = start_xy(p)
                if all(math.hypot(xy[0] - q[0], xy[1] - q[1]) > 6.0 for q in placed):
                    kept.append(p)
                    placed.append(xy)
                else:
                    skipped.append('peer_' + p['mode'] + ' (overlap)')
            roles['peers'] = kept
            ego = spawn('ego', roles['ego'])
            peer_k = [spawn('peer_' + p['mode'], dict(p, bp=CAV_BP), optional=True) for p in roles['peers']]
            peer_k = [k for k in peer_k if k is not None]
            if not peer_k:
                raise RuntimeError('no peer could be spawned')
            cav_ids = [ego.actor.id] + [p.actor.id for p in peer_k]
            if not check_agent_order(cav_ids):
                raise RuntimeError('agent id order %s' % cav_ids)
            haz = spawn('hazard', roles['hazard'])
            occ = spawn('occluder', roles['occluder']) if 'occluder' in roles else None
            conf = carla.Location(x=roles['conflict_xy'][0], y=roles['conflict_xy'][1])
            sp = [p for p in world.get_map().get_spawn_points() if p.location.distance(conf) > 50.0]
            rng.shuffle(sp)
            bg = []
            for p in sp[:P['n_background']]:
                v = world.try_spawn_actor(_bp(world, rng, pool=POOL), p)
                if v is not None:
                    bg.append(v)
            actors += bg
            configure_tm(rec.tm, bg)
            for k in [ego] + peer_k:
                rec.add_vehicle_agent(k.actor)

            def before_tick(count):
                # set_transform is asynchronous and sometimes landed one tick late (recorded 1.5x steps);
                # apply all poses synchronously before the tick
                t = (count + 1) * bench['fixed_delta_s']
                cmds = []
                for k in movers:
                    tf, v = k.target(t)
                    cmds.append(carla.command.ApplyTransform(k.actor, tf))
                    rec.speed_override[k.actor.id] = 3.6 * v
                client.apply_batch_sync(cmds, False)

            t0 = time.time()
            for _ in range(int(round(t_end / bench['fixed_delta_s']))):
                rec.tick(before_tick)
            meta = {
                'type': spec['type'], 'benign_twin': twin, 'seed': args.seed, 'town': town,
                'params': {k: (float(v) if isinstance(v, float) else v) for k, v in P.items()},
                'conflict_time_s': t_conf, 'conflict_count': int(round(t_conf / bench['fixed_delta_s'])),
                'conflict_xy': roles['conflict_xy'], 'junction_id': roles.get('junction_id'),
                'roles': {'ego': ego.actor.id, 'hazard': haz.actor.id,
                          'occluder': occ.actor.id if occ else None,
                          'peers': [{'id': k.actor.id, 'mode': k.role[5:]} for k in peer_k],
                          'background': [v.id for v in bg]},
                'skipped_roles': skipped, 'cav_ids': cav_ids, 'ego_route_xy': roles['ego']['route'].as_list(),
                'hazard_route_xy': roles['hazard']['route'].as_list(),
                'carla_server': client.get_server_version(), 'carla_client': client.get_client_version(),
                'saved_frames': len(rec.saved), 'wall_s': round(time.time() - t0, 1),
            }
            rec.finish(meta)
            print('saved', len(rec.saved), 'frames ->', out, 'in %.0fs' % (time.time() - t0), flush=True)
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
    s = sub.add_parser('scenario')
    spec_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scenarios')
    s.add_argument('--type', required=True, choices=sorted(f[:-5] for f in os.listdir(spec_dir) if f.endswith('.yaml')))
    s.add_argument('--seed', type=int, default=1)
    s.add_argument('--twin', action='store_true', help='also record the benign twin')
    s.add_argument('--out_root', required=True)
    for q in (p, s):
        q.add_argument('--host', default='localhost')
        q.add_argument('--port', type=int, default=2000)
    args = ap.parse_args()
    if args.cmd == 'plain':
        run_plain(args)
    elif args.cmd == 'scenario':
        run_scenario(args)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
