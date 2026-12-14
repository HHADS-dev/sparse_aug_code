"""mmdet3d / SparseFusion infos for an augmented dataset and their check against r1.

Runs ext/seepersea_build_infos_aligned.py on the dataset root (same FOV crop, intensity
/255, far clip 100 m as r1), renames seepersea_aligned_infos_* -> seepersea_aligned_<tag>_infos_*, then checks: same
frames / order / metainfo / keys as r1; every r1 instance unchanged and first; the appended instances are the copies
of copies.csv (ship, cam_visibility 2, num_lidar_pts = copies.csv n); FOV point files of frames without copies
byte-identical to r1's; no numpy._core in the pickles (SparseFusion's numpy 1 env). No GT database: configs read r1's.
Run: python sparse_aug/build_infos.py [--tree DIR --tag r1sparse]
"""
import argparse
import filecmp
import os
import os.path as osp
import pickle
import subprocess
import sys

import pandas as pd

import common as C

ROOT = osp.join(C.DATA_ROOT, 'data_r1/SeePerSea_aligned_r1_sparse')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', default=ROOT)
    ap.add_argument('--tag', default='r1sparse', help='info file names seepersea_aligned_<tag>_infos_*.pkl')
    a = ap.parse_args()
    ROOT_, tag = a.tree, a.tag
    out = osp.join(ROOT_, 'mmdet3d')
    assert not osp.exists(out), out
    subprocess.run([sys.executable, osp.join(C.PKG, 'ext', 'seepersea_build_infos_aligned.py'),
                    '--root', ROOT_, '--out', 'mmdet3d', '--jobs', '8'], check=True)
    for s in ('train', 'test'):
        os.rename(osp.join(out, f'seepersea_aligned_infos_{s}.pkl'), osp.join(out, f'seepersea_aligned_{tag}_infos_{s}.pkl'))
    R = osp.join(C.R1, 'mmdet3d')
    cp = pd.read_csv(osp.join(ROOT_, 'copies.csv'))
    bad = {}

    def inc(k):
        bad[k] = bad.get(k, 0) + 1
    for s in ('train', 'test'):
        f = osp.join(out, f'seepersea_aligned_{tag}_infos_{s}.pkl')
        assert b'numpy._core' not in open(f, 'rb').read(), f
        a = pickle.load(open(f, 'rb'))
        b = pickle.load(open(osp.join(R, f'seepersea_aligned_r1_infos_{s}.pkl'), 'rb'))
        if a['metainfo'] != b['metainfo']:
            inc('metainfo')
        assert [x['sample_idx'] for x in a['data_list']] == [x['sample_idx'] for x in b['data_list']]
        for x, y in zip(a['data_list'], b['data_list']):
            nb = len(y['instances'])
            if x['instances'][:nb] != y['instances']:
                inc('orig_instances_' + s)
            c = cp[cp.gid == x['sample_idx']].sort_values('copy')
            extra = x['instances'][nb:]
            if len(extra) != len(c):
                inc('n_copies_' + s)
            for e, r in zip(extra, c.itertuples()):
                if e['num_lidar_pts'] != r.n or e['cam_visibility'] != 2 or e['category'] != getattr(r, 'cat', 'ship'):
                    inc('copy_instance')
            same = filecmp.cmp(osp.join(out, x['lidar_points']['lidar_path']),
                               osp.join(R, y['lidar_points']['lidar_path']), shallow=False)
            if (len(c) == 0) != same:
                inc('points_' + s)
            kx = {k: v for k, v in x.items() if k not in ('instances', 'num_points')}
            ky = {k: v for k, v in y.items() if k not in ('instances', 'num_points')}
            if kx != ky:
                inc('keys_' + s)
        print(s, len(a['data_list']), 'frames, boxes', sum(len(x['instances']) for x in a['data_list']), 'r1',
              sum(len(x['instances']) for x in b['data_list']))
    print('problems:', bad)
    assert not bad


if __name__ == '__main__':
    main()
