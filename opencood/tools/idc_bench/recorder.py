# -*- coding: utf-8 -*-
"""
CARLA recorder that writes OPV2V-format scenes (runs in the `opencda` env: Python 3.7 + carla 0.9.12).

Reproduces OpenCDA's data dumping (opencda/core/common/data_dumper.py, perception_manager.py):
  - world in synchronous mode at fixed_delta_seconds = 0.05 (20 Hz)
  - per connected agent: sensor.lidar.ray_cast and sensor.lidar.ray_cast_semantic with OpenCDA's default
    LiDAR attributes, mounted at (x=-0.5, z=1.9); RSUs get the same LiDAR at a fixed world pose
  - every 2nd tick after the first 60 ticks: <scenario>/<agent id>/<count:06d>.yaml and .pcd
  - yaml keys: vehicles (location, center, angle [roll, yaw, pitch], extent, speed km/h, bp_id, color),
    predicted_ego_pos (= true pose, no localization noise), true_ego_pos, ego_speed (km/h), lidar_pose
  - `vehicles` of an agent = vehicles within 120 m whose ids are hit by that agent's semantic LiDAR
    (OpenCDA's filter_vehicle_out_sensor), excluding the agent itself
  - pcd: ASCII, FIELDS x y z rgb, intensity in the red byte (what open3d writes and opencood.pcd_to_np reads)
Extra files the OpenCOOD loader ignores (files, not folders, at the scenario level):
  - gt_actors.yaml   every vehicle's state at every saved timestamp (not sensor-filtered), for the labeler
  - scenario_meta.yaml  written by the caller (generate.py)
"""

import math
import os
import queue
import struct

import carla
import numpy as np
import yaml

# OpenCDA default.yaml vehicle lidar, except channels and points_per_second, which are measured from OPV2V
# point clouds (64 elevation rings +2..-25 deg, 0.354 deg azimuth step -> 64 x 1016 x 20 Hz = 1.3M points/s;
# OpenCDA's current default of 32 channels / 1M gives 34.7k instead of OPV2V's ~57k points per frame)
LIDAR_ATTRS = {
    'channels': 64, 'range': 120, 'points_per_second': 1300000, 'rotation_frequency': 20,
    'upper_fov': 2, 'lower_fov': -25, 'dropoff_general_rate': 0.3, 'dropoff_intensity_limit': 0.7,
    'dropoff_zero_intensity': 0.4, 'noise_stddev': 0.02,
}
SEMANTIC_KEYS = ('channels', 'range', 'points_per_second', 'rotation_frequency', 'upper_fov', 'lower_fov')
LIDAR_MOUNT = carla.Transform(carla.Location(x=-0.5, z=1.9))
FIXED_DELTA = 0.05
WARMUP_TICKS = 60
LIST_RANGE = 120.0
VEHICLE_TAG = 10


def kmh(actor):
    v = actor.get_velocity()
    return 3.6 * math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)


def pose6(tf):
    return [tf.location.x, tf.location.y, tf.location.z, tf.rotation.roll, tf.rotation.yaw, tf.rotation.pitch]


def write_pcd(path, pts):
    """pts (N, 4) xyz + intensity in the sensor frame -> open3d-style ASCII pcd."""
    inten = np.clip(np.round(pts[:, 3] * 255.0), 0, 255).astype(np.uint32)
    packed = (inten << 16).astype('<u4').tobytes()
    rgb = np.frombuffer(packed, dtype='<f4')
    n = len(pts)
    header = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\n'
              'TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\n'
              'DATA ascii' % (n, n))
    np.savetxt(path, np.c_[pts[:, :3].astype(np.float64), rgb.astype(np.float64)],
               fmt=['%.8g', '%.8g', '%.8g', '%.10g'], header=header, comments='')


class Agent(object):
    """A connected vehicle or RSU with a LiDAR and a semantic LiDAR."""

    def __init__(self, world, parent=None, rsu_transform=None, agent_id=None):
        bl = world.get_blueprint_library()
        self.parent = parent
        self.id = parent.id if parent is not None else agent_id
        self.queues = {}
        self.sensors = []
        for kind in ('sensor.lidar.ray_cast', 'sensor.lidar.ray_cast_semantic'):
            bp = bl.find(kind)
            for k, v in LIDAR_ATTRS.items():
                if kind.endswith('semantic') and k not in SEMANTIC_KEYS:
                    continue
                bp.set_attribute(k, str(v))
            if parent is not None:
                s = world.spawn_actor(bp, LIDAR_MOUNT, attach_to=parent)
            else:
                s = world.spawn_actor(bp, rsu_transform)
            q = queue.Queue()
            s.listen(q.put)
            self.queues[kind] = q
            self.sensors.append(s)
        self.lidar, self.semantic = self.sensors

    def read(self, frame, timeout=10.0):
        out = {}
        for kind, q in self.queues.items():
            while True:
                d = q.get(timeout=timeout)
                if d.frame == frame:
                    break
            out[kind] = d
        return out

    def destroy(self):
        for s in self.sensors:
            s.stop()
            s.destroy()


class Recorder(object):
    def __init__(self, client, out_dir, seed=303):
        self.client = client
        self.world = client.get_world()
        self.out_dir = out_dir
        self.agents = []
        self.count = 0
        self.saved = []
        self.gt = {}
        self.speed_override = {}        # actor id -> km/h for kinematically driven actors
        settings = self.world.get_settings()
        self.orig_settings = carla.WorldSettings(settings.synchronous_mode, settings.no_rendering_mode,
                                                 settings.fixed_delta_seconds or 0.0)
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        self.world.apply_settings(settings)
        self.tm = client.get_trafficmanager()
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(seed)

    def add_vehicle_agent(self, vehicle):
        a = Agent(self.world, parent=vehicle)
        self.agents.append(a)
        return a

    def add_rsu(self, transform, agent_id):
        a = Agent(self.world, rsu_transform=transform, agent_id=agent_id)
        self.agents.append(a)
        return a

    def vehicle_entry(self, v):
        tf = v.get_transform()
        bb = v.bounding_box
        attrs = v.attributes
        sp = self.speed_override.get(v.id, None)
        return {'bp_id': v.type_id, 'color': attrs.get('color', ''),
                'location': [tf.location.x, tf.location.y, tf.location.z],
                'center': [bb.location.x, bb.location.y, bb.location.z],
                'angle': [tf.rotation.roll, tf.rotation.yaw, tf.rotation.pitch],
                'extent': [bb.extent.x, bb.extent.y, bb.extent.z],
                'speed': float(sp if sp is not None else kmh(v))}

    def tick(self, before_tick=None):
        """Advance one step; save every 2nd step after warm-up. Returns True if this step was saved."""
        if before_tick is not None:
            before_tick(self.count)
        frame = self.world.tick()
        self.count += 1
        data = [a.read(frame) for a in self.agents]
        if self.count < WARMUP_TICKS or self.count % 2 != 0:
            return False
        ts = '%06d' % self.count
        vehicles = list(self.world.get_actors().filter('vehicle.*'))
        entries = {v.id: self.vehicle_entry(v) for v in vehicles}
        self.gt[ts] = entries
        for a, d in zip(self.agents, data):
            folder = os.path.join(self.out_dir, str(a.id))
            if not os.path.isdir(folder):
                os.makedirs(folder)
            sem = d['sensor.lidar.ray_cast_semantic']
            raw = np.frombuffer(sem.raw_data, dtype=np.dtype([('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                                                               ('cos', 'f4'), ('idx', 'u4'), ('tag', 'u4')]))
            hit = set(np.unique(raw['idx'][raw['tag'] == VEHICLE_TAG]).tolist())
            lt = a.lidar.get_transform()
            listed = {}
            for v in vehicles:
                if v.id == a.id or v.id not in hit:
                    continue
                if v.get_location().distance(lt.location) >= LIST_RANGE:
                    continue
                listed[v.id] = entries[v.id]
            if a.parent is not None:
                ego_tf = a.parent.get_transform()
                ego_spd = self.speed_override.get(a.id, None)
                ego_spd = float(ego_spd if ego_spd is not None else kmh(a.parent))
            else:
                ego_tf, ego_spd = lt, 0.0
            doc = {'vehicles': listed, 'predicted_ego_pos': pose6(ego_tf), 'true_ego_pos': pose6(ego_tf),
                   'ego_speed': ego_spd, 'lidar_pose': pose6(lt)}
            with open(os.path.join(folder, ts + '.yaml'), 'w') as f:
                yaml.safe_dump(doc, f, default_flow_style=None)
            pts = np.frombuffer(d['sensor.lidar.ray_cast'].raw_data, dtype=np.float32).reshape(-1, 4)
            write_pcd(os.path.join(folder, ts + '.pcd'), pts)
        self.saved.append(ts)
        return True

    def finish(self, meta=None):
        with open(os.path.join(self.out_dir, 'gt_actors.yaml'), 'w') as f:
            yaml.safe_dump(self.gt, f, default_flow_style=None)
        if meta is not None:
            with open(os.path.join(self.out_dir, 'scenario_meta.yaml'), 'w') as f:
                yaml.safe_dump(meta, f, default_flow_style=None)

    def close(self):
        for a in self.agents:
            a.destroy()
        self.agents = []
        self.tm.set_synchronous_mode(False)
        self.world.apply_settings(self.orig_settings)
