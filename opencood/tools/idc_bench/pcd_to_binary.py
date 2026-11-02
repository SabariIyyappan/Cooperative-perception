# -*- coding: utf-8 -*-
"""
Rewrite ASCII PCD files (as written by the recorder: FIELDS x y z rgb, all float32) as binary PCD, in place, about
3x smaller. Each file is written to a temporary name, read back and compared value by value (float32 bits) with
the ASCII source, and only then renamed over it. Files already binary are skipped.

Usage:
  python opencood/tools/idc_bench/pcd_to_binary.py --roots ../data/idc_bench/pilot_s ../data/idc_bench/tuned --workers 3
  python opencood/tools/idc_bench/pcd_to_binary.py --roots <scene dir> --check_open3d     # one-off equivalence check
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np


def read_header(f):
    header = []
    while True:
        line = f.readline()
        header.append(line)
        if line.startswith(b'DATA'):
            return header


def convert(path):
    with open(path, 'rb') as f:
        header = read_header(f)
        if header[-1].split()[1] != b'ascii':
            return 'skip'
        h = {l.split()[0]: l.split()[1:] for l in header if not l.startswith(b'#')}
        assert h[b'TYPE'] == [b'F'] * len(h[b'FIELDS']) and h[b'SIZE'] == [b'4'] * len(h[b'FIELDS']), path
        n, k = int(h[b'POINTS'][0]), len(h[b'FIELDS'])
        pts = np.fromstring(f.read().decode('ascii'), dtype=np.float32, sep=' ')
    assert pts.size == n * k, (path, pts.size, n * k)
    tmp = path + '.bin_tmp'
    with open(tmp, 'wb') as f:
        f.write(b''.join(header[:-1]) + b'DATA binary\n')
        f.write(pts.astype('<f4').tobytes())
    with open(tmp, 'rb') as f:
        read_header(f)
        back = np.frombuffer(f.read(), dtype='<f4')
    if back.size != pts.size or not np.array_equal(back.view(np.uint32), pts.view(np.uint32)):
        os.unlink(tmp)
        raise RuntimeError(f'round trip mismatch: {path}')
    os.replace(tmp, path)
    return 'ok'


def files(roots):
    for r in roots:
        for d, _, fs in os.walk(r):
            for x in sorted(fs):
                if x.endswith('.pcd'):
                    yield os.path.join(d, x)


def check_open3d(root):
    """Convert copies of a few files and compare CoAlign's reader (open3d) on ASCII vs binary."""
    import shutil
    import tempfile
    from opencood.utils.pcd_utils import pcd_to_np
    worst = 0.0
    for p in list(files([root]))[:5]:
        tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(p))
        shutil.copy(p, tmp)
        a = pcd_to_np(tmp)
        convert(tmp)
        b = pcd_to_np(tmp)
        assert a.shape == b.shape, (a.shape, b.shape)
        worst = max(worst, float(np.abs(a - b).max()))
        shutil.rmtree(os.path.dirname(tmp))
    print(f'open3d ASCII vs binary, max abs difference over 5 files: {worst}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--roots', nargs='+', required=True)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--check_open3d', action='store_true')
    args = ap.parse_args()
    if args.check_open3d:
        check_open3d(args.roots[0])
        return
    todo = list(files(args.roots))
    done = {'ok': 0, 'skip': 0}
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(convert, todo, chunksize=16)):
            done[r] += 1
            if i % 5000 == 0:
                print(f'{i}/{len(todo)} {done}', flush=True)
    print('done', done)


if __name__ == '__main__':
    main()
