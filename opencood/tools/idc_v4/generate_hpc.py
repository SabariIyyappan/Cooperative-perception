# -*- coding: utf-8 -*-
"""
idc_v3/construct/accept.py on the SJSU HPC (no docker): same loop, seeds, checks and outputs. Only the system parts are
replaced, without editing accept.py:

  carla_up    the CARLA server is a child process (Apptainer image) of this job, on this job's port
  cool_wait   no-op (laptop cooling)
  build       build.py runs in the Python 3.7 container. A crash (any exit code build.py does not define) restarts
              CARLA, clears the crashed scene's staging folder and repeats the same attempt once, so that a server crash does not change which seed is used

Run one process per GPU, each with its own --port (at least 10 apart), --staging and --log_dir; --suite is shared, and
two processes must not be given the same (template, set). Arguments are those of accept.py, plus:
  --check DIR    no generation: run the acceptance step on the recorded scenes in DIR (copied to --staging first)
                 and pickle the results to <log_dir>/check.pkl
"""

import atexit
import os
import pickle
import shutil
import signal
import socket
import subprocess
import sys
import time

from opencood.tools.idc_v3.construct import accept

HOME = os.path.expanduser('~')
SIF = os.path.join(HOME, 'containers')
OK_RC = (0, 3, 4, 5, 6)                                     # exit codes defined by build.py
SERVER = {'proc': None}


def listening(port):
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(('127.0.0.1', port)) == 0


def carla_down():
    p = SERVER['proc']
    if p is not None and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    SERVER['proc'] = None
    port = accept.CARLA['port']
    subprocess.call(['pkill', '-KILL', '-u', str(os.getuid()), '-f', 'carla-rpc-port=%d' % port])  # strays of this port
    for _ in range(30):                                     # the old server can hold the port for a while
        if not listening(port):
            break
        time.sleep(2)


def carla_up(restart=False):
    port = accept.CARLA['port']
    p = SERVER['proc']
    if p is not None and p.poll() is None and not restart:
        return
    carla_down()
    for attempt in range(3):
        saved = os.path.join(HOME, 'carla_saved', str(port))
        os.makedirs(saved, exist_ok=True)
        if listening(port):                                 # carla_down waited 60 s already
            raise SystemExit('port %d is already in use on this node' % port)
        log = open(os.path.join(saved, 'server.log'), 'a')
        SERVER['proc'] = subprocess.Popen(
            ['apptainer', 'exec', '--nv', '-B', saved + ':/home/carla/CarlaUE4/Saved',
             os.path.join(SIF, 'carla_0.9.12.sif'), '/home/carla/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping',
             'CarlaUE4', '-RenderOffScreen', '-nosound', '-carla-rpc-port=%d' % port],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(60):
            time.sleep(2)
            if SERVER['proc'].poll() is not None:
                break
            if listening(port):
                time.sleep(5)
                return
        print('CARLA did not start (attempt %d)' % (attempt + 1), flush=True)
        carla_down()
    raise SystemExit('CARLA does not start on %s' % socket.gethostname())


_build = accept.build


def build(*a, **k):
    res = _build(*a, **k)
    if res[0] not in OK_RC:
        print('build %s failed with code %s: restarting CARLA, same attempt once more\n%s' %
              (a[:5], res[0], res[1][-1500:]), flush=True)
        carla_up(restart=True)
        template, _, cond, mset, _, staging = a[:6]         # the crashed run's files must not mix with the rerun
        shutil.rmtree(os.path.join(staging, '%s_m%03d_%s' % (template, mset, cond)), ignore_errors=True)
        res = _build(*a, **k)
    return res


def install():
    wrapper = os.path.join(HOME, 'containers', 'opencda_python.sh')
    with open(wrapper + '.%d' % os.getpid(), 'w') as f:
        f.write('#!/bin/bash\nexec apptainer exec -B $HOME $HOME/containers/py37.sif '
                'env PYTHONPATH=$HOME/py37_site python "$@"\n')
    os.chmod(wrapper + '.%d' % os.getpid(), 0o755)
    os.replace(wrapper + '.%d' % os.getpid(), wrapper)
    accept.OPENCDA_PY = wrapper
    accept.carla_up, accept.cool_wait, accept.build = carla_up, (lambda *a, **k: None), build
    atexit.register(carla_down)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # scancel / time limit: stop the server too


def check(src, staging, log_dir):
    cfg, out = accept.load_cfg(), {}
    for name in sorted(os.listdir(src)):
        stage = os.path.join(staging, name)
        shutil.copytree(os.path.join(src, name), stage)
        for f in accept.pcd_files([stage]):
            accept.pcd_convert(f)
        out[name] = accept.evaluate(stage, cfg)
        print(name, out[name]['decision'], out[name]['labelled'], out[name]['c1_run'], out[name]['seq'], flush=True)
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'check.pkl'), 'wb') as f:
        pickle.dump(out, f)


if __name__ == '__main__':
    if '--check' in sys.argv:
        arg = lambda k: sys.argv[sys.argv.index(k) + 1]
        check(arg('--check'), arg('--staging'), arg('--log_dir'))
    else:
        install()
        accept.main()
