"""Dataset variant with sparse ship / buoy copies in the r1 train frames (cell sampling, ships and
buoys; no SIGNAL model via --set SIGNAL_MODEL=false).

Same 4,721 frames, same order and layout as data_r1/SeePerSea_aligned_r1 (input of seepersea_build_infos_aligned.py):
  points/<gid>.bin      train frames that received copies: the frame's raw cloud (os_sensor, raw SIGNAL) with scene
                        returns behind a copy removed (never points of a labelled object) and the copy points appended;
                        every other frame (all test frames, train frames without a source in their sequence or where
                        no copy fitted): byte-identical copy of the release file
  label_aligned/<gid>.txt  the r1 lines unchanged, then one "<ship|buoy> x y zb dx dy dz yaw" line per copy (r1 rule
                        of its class on the point-tight raw box, A frame)
  calib_aligned/, frames.csv, ImageSets/  copied from r1;  image, calib -> symlinks to release_labels (as r1)
  copies.csv            one row per copy (frame, label line, class, source, range, points, cell, ...)
  quota.csv             per sequence x class x cell: real count, target added, placed
  settings.json         parameters, seed, factors, T, inputs

Cell sampling: cells = centre range bin (R_EDGES) x counted-point bin
(P_BINS, the ship point bins of the r1 tables, also used for buoys so the ship:buoy ratio per cell is kept). For each
train sequence, class and cell the quota of added copies is round((FACTOR[point bin] - 1) x real count) (real = r1
train instances with >= 1 counted point), so every cell grows by its point bin's factor and the range / class
composition of each sequence is kept. Copies come from the same sequence only (water plane, rig height), and only move
outward, so classes / sequences without sources and cells no source of the sequence can reach get none (quota.csv
columns sources / reachable).
Per train frame of a sequence: k = stochastic round(remaining quota / remaining frames), at most --kmax. Per copy: class
and cell drawn in proportion to the sequence's remaining quota, then up to --attempts source draws (individual uniform
among the class's source individuals of the sequence, then one of its boxes; sources that cannot reach the cell are
skipped without a draw), each a full make_sample on the frame (target = the range window where the r^-2 count
prediction puts the source in the cell, else the cell's whole range bin, range_only); a placed copy counts
for the cell it actually lands in (its r1 box range and counted points) and is kept only if that cell still has quota.
Copies already placed are part of the scene for the next.

Run: python sparse_aug/make_dataset.py --out DIR [--seed 0] [--only GID ...] [--set PARAM=value ...]   (out must not exist)
Report setting: --out DIR --set SIGNAL_MODEL=false
"""
import argparse
import json
import os
import os.path as osp
import shutil

import numpy as np
import pandas as pd

import augment as A
import common as C

OUT = osp.join(C.DATA_ROOT, 'data_r1/SeePerSea_aligned_r1_sparse')
R_EDGES = (0, 20, 40, 60, 80, 100)
P_BINS = (('pts 1-5', 1, 5), ('pts 6-10', 6, 10), ('pts 11-20', 11, 20), ('pts 21+', 21, 10 ** 9))
FACTOR = {'pts 1-5': 3.0, 'pts 6-10': 2.0, 'pts 11-20': 2.0, 'pts 21+': 1.3}    # growth factor per point bin
# copies.csv columns, written as a header even when no copy was placed
COLS = ['gid', 'seq', 'cat', 'k_target', 'copy', 'label_line', 'attempts', 'src', 'src_gid', 'src_obj', 'ind', 'n0',
        'r0', 'r', 'n', 'bin', 'rbin', 'cell_target', 'rings', 'L', 'W', 'H', 'plane', 'limited', 'capped', 'dz_plane',
        'n_occluded', 'n_bg_removed'] + ['box_' + c_ for c_ in C.BOX]


def cell_of(r, n):
    """(range bin index, point bin name) or None (0 points / beyond the last range edge)."""
    ri = int(np.searchsorted(R_EDGES, r, side='right')) - 1
    pb = next((b for b, lo, hi in P_BINS if lo <= n <= hi), None)
    return (ri, pb) if 0 <= ri < len(R_EDGES) - 1 and pb else None


def target_of(cell):
    ri, pb = cell
    lo, hi = next((lo, hi) for b, lo, hi in P_BINS if b == pb)
    return dict(r_lo=R_EDGES[ri], r_hi=R_EDGES[ri + 1], n_lo=lo, n_hi=hi)


def range_only(t):
    """The cell's range bin alone (any point count): the r^-N_EXP count prediction is only a guide; without the SIGNAL
    model counts fall faster than r^-2 (cover < COVER_MIN cells drop, occlusion), so cells it calls unreachable are
    still reached."""
    return dict(t, n_lo=1, n_hi=10 ** 9)


def real_counts(train):
    """{(seq, cat, cell): count} of the r1 train ships / buoys with >= 1 counted point."""
    out = {}
    for x in C.infos_train().values():
        if int(x['sample_idx']) not in train:
            continue
        for e in x['instances']:
            if e['category'] in ('ship', 'buoy') and e['num_lidar_pts'] > 0:
                c = cell_of(np.hypot(*e['bbox_3d'][:2]), e['num_lidar_pts'])
                if c:
                    k = (x['sequence'], e['category'], c)
                    out[k] = out.get(k, 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kmax', type=int, default=6, help='copies per frame at most')
    ap.add_argument('--attempts', type=int, default=20, help='make_sample draws per copy')
    ap.add_argument('--only', type=int, nargs='*', default=None, help='test run: these train gids only')
    ap.add_argument('--set', nargs='*', default=[], help='augment.PARAMS overrides, e.g. SIGNAL_MODEL=false')
    ap.add_argument('--link', action='store_true', help='frames without copies: symlink to the release '
                    'cloud instead of a byte copy; calib_aligned = symlink to r1 (local build trees only)')
    a = ap.parse_args()
    assert not osp.exists(a.out), a.out
    P = dict(A.PARAMS)
    for kv in a.set:
        P.update([A.parse_override(kv)])
    P = A.set_threshold(P)
    G = C.OusterGrid()
    F = C.frames()
    B = C.r1_boxes()
    B = B[B.part == 'train']
    WP = A.load_planes()
    by_seq = {}                                   # seq -> cat -> individual -> [sources]
    for s in A.load_bank() + A.load_bank_buoy():
        by_seq.setdefault(s['seq'], {}).setdefault(s.get('cat', 'ship'), {}).setdefault(s['ind'], []).append(s)
    train = C.split_ids('train')
    tr = set(train)
    real = real_counts(tr)
    rq = np.random.default_rng([a.seed, 11])
    quota = {}
    for k, v in sorted(real.items()):
        q = (FACTOR[k[2][1]] - 1) * v
        quota[k] = int(np.floor(q) + (rq.random() < q - np.floor(q)))
    target_added = dict(quota)
    # a cell is reachable when some source of the sequence and class has a range window for it (outward moves only:
    # big boats near the sensor never get as sparse as small boats at the same range); others are left out
    reach = {k: any(A.target_window(s, range_only(target_of(k[2])), P) is not None
                    for ss in by_seq.get(k[0], {}).get(k[1], {}).values() for s in ss) for k in quota}
    left = {k: v for k, v in quota.items() if reach[k]}
    frames_left = pd.Series([F.loc[g, 'session'] for g in train
                             if a.only is None or g in a.only]).value_counts().to_dict()

    os.makedirs(osp.join(a.out, 'points'))
    os.makedirs(osp.join(a.out, 'label_aligned'))
    for d in ('image', 'calib'):
        os.symlink(osp.join(C.REL, d), osp.join(a.out, d))
    if a.link:
        os.symlink(osp.join(C.R1, 'calib_aligned'), osp.join(a.out, 'calib_aligned'))
    else:
        shutil.copytree(osp.join(C.R1, 'calib_aligned'), osp.join(a.out, 'calib_aligned'))
    shutil.copytree(osp.join(C.R1, 'ImageSets'), osp.join(a.out, 'ImageSets'))
    shutil.copy2(osp.join(C.R1, 'frames.csv'), osp.join(a.out, 'frames.csv'))

    rows, fails = [], {}
    for gid in [int(g) for g in F.index]:
        stem = '%06d' % gid
        src_pts = osp.join(C.POINTS, stem + '.bin')
        src_lab = osp.join(C.R1, 'label_aligned', stem + '.txt')
        seq = F.loc[gid, 'session']
        todo = gid in tr and (a.only is None or gid in a.only)
        lines = open(src_lab).read()
        placed = 0
        if todo:
            rk = np.random.default_rng([a.seed, gid])
            cells = [k for k, v in left.items() if k[0] == seq and v > 0]
            m = sum(left[k] for k in cells) / max(frames_left[seq], 1)
            frames_left[seq] -= 1
            k_t = min(a.kmax, int(np.floor(m) + (rk.random() < m - np.floor(m))))
            scene = A.Scene(gid, F, B, G, WP, P) if k_t else None
            n_lab = len([ln for ln in lines.splitlines() if ln.strip()])
            for j in range(k_t):
                cells = [k for k, v in left.items() if k[0] == seq and v > 0]
                if not cells:
                    break
                w = np.array([left[k] for k in cells], float)
                cell_k = cells[int(rk.choice(len(cells), p=w / w.sum()))]
                cat, cell = cell_k[1], cell_k[2]
                tgt = target_of(cell)
                pool = by_seq[seq][cat]
                inds = sorted(pool)
                for att in range(a.attempts):
                    for _ in range(20):                # skip sources that cannot reach the cell (no draw spent)
                        ind = inds[int(rk.integers(len(inds)))]
                        src = pool[ind][int(rk.integers(len(pool[ind])))]
                        # predicted window if there is one, else the cell's range bin (range_only)
                        use = tgt if A.target_window(src, tgt, P) is not None else range_only(tgt)
                        if A.target_window(src, use, P) is not None:
                            break
                    else:
                        fails['unreachable_cell'] = fails.get('unreachable_cell', 0) + 1
                        break
                    rec = A.make_sample(src, 0, a.seed, G, WP, P, scene=scene, mode='copy', keep_cloud=True,
                                        key=[a.seed, gid, j, att], target=use)
                    if not rec.get('fail'):
                        got = cell_of(rec['r'], rec['n'])
                        if got is None or left.get((seq, cat, got), 0) <= 0:
                            rec['fail'] = 'cell_full'
                    if rec.get('fail'):
                        fails[rec['fail']] = fails.get(rec['fail'], 0) + 1
                        continue
                    left[(seq, cat, got)] -= 1
                    scene.add(rec)
                    b = rec['box']
                    lines += cat + ' ' + ' '.join('%.6f' % v for v in b) + '\n'
                    rows.append(dict(gid=gid, seq=seq, cat=cat, k_target=k_t, copy=j, label_line=n_lab + placed,
                                     attempts=att + 1, src=src['src'], src_gid=src['gid'], src_obj=src['obj'],
                                     ind=src['ind'], n0=src['n'], r0=src['r'], r=rec['r'], n=rec['n'], bin=got[1],
                                     rbin='%d-%d' % (R_EDGES[got[0]], R_EDGES[got[0] + 1]),
                                     cell_target='%d-%d %s' % (tgt['r_lo'], tgt['r_hi'], cell[1]),
                                     rings=rec.get('rings'), L=b[3], W=b[4], H=b[5], plane=rec['plane'],
                                     limited=rec['limited'], capped=rec['capped'], dz_plane=rec['dz_plane'],
                                     n_occluded=rec.get('n_occluded', 0), n_bg_removed=rec.get('n_bg_removed', 0),
                                     **{'box_' + c_: float(v) for c_, v in zip(C.BOX, b)}))
                    placed += 1
                    break
        if placed:
            scene.cloud.astype(np.float32).tofile(osp.join(a.out, 'points', stem + '.bin'))
        elif a.link:
            os.symlink(src_pts, osp.join(a.out, 'points', stem + '.bin'))
        else:
            shutil.copyfile(src_pts, osp.join(a.out, 'points', stem + '.bin'))
        open(osp.join(a.out, 'label_aligned', stem + '.txt'), 'w').write(lines)
    cp = pd.DataFrame(rows, columns=COLS)
    assert not rows or list(rows[0]) == COLS, 'COLS out of date'
    cp.to_csv(osp.join(a.out, 'copies.csv'), index=False)
    q = pd.DataFrame([dict(seq=k[0], cat=k[1], rbin='%d-%d' % (R_EDGES[k[2][0]], R_EDGES[k[2][0] + 1]), bin=k[2][1],
                           real=real[k], target_added=target_added[k],
                           placed=target_added[k] - left.get(k, target_added[k]),
                           sources=len(by_seq.get(k[0], {}).get(k[1], {})) > 0, reachable=reach[k])
                      for k in sorted(real)])
    q.to_csv(osp.join(a.out, 'quota.csv'), index=False)
    C.save_json(dict(tool=osp.abspath(__file__), base='data_r1/SeePerSea_aligned_r1', seed=a.seed, kmax=a.kmax,
                     attempts=a.attempts, sampling='cells', r_edges=list(R_EDGES), p_bins=[list(b) for b in P_BINS],
                     factor=FACTOR, params={k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()},
                     threshold=json.load(open(osp.join(C.OUT, 'threshold.json'))), copies=len(cp),
                     copies_by_cat=cp.cat.value_counts().to_dict() if len(cp) else {},
                     frames_with_copies=int(cp.gid.nunique()) if len(cp) else 0, failed_attempts=fails,
                     target_added=int(q.target_added.sum()),
                     target_reachable=int(q[q.reachable].target_added.sum()), placed=int(q.placed.sum()), only=a.only,
                     train_list=C.TRAIN_LIST, label_out=C.OUT, n_train_labelled=len(train)),
                osp.join(a.out, 'settings.json'))
    print('copies %d (%s) in %d frames; target %d; failed attempts %s' % (
        len(cp), cp.cat.value_counts().to_dict() if len(cp) else {}, cp.gid.nunique() if len(cp) else 0,
        q.target_added.sum(), fails))
    q['target_reachable'] = np.where(q.reachable, q.target_added, 0)
    print(q.groupby(['cat', 'bin', 'rbin'])[['real', 'target_added', 'target_reachable', 'placed']].sum().to_string())


if __name__ == '__main__':
    main()
