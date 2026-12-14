"""Checks of an augmented dataset tree against r1, and the share of train ships per point bin before / after.

- every test frame: points and label byte-identical to r1;
- every frame: the first label lines equal r1's label file; frames.csv / ImageSets / calib_aligned identical;
- every train frame: each original r1 box keeps exactly its r1 num_lidar_pts (FOV crop count) in the new cloud, and
  every original point inside an original raw label box (+5 cm) is still present;
- every copy: its recount in the new cloud equals copies.csv n, cam_visibility 2;
- every copy: its label line equals copies.csv, its box overlaps no other label box (BEV); no cell
  (ring, col) of a frame with copies holds two returns of which one is a copy's; copy boxes holding release points are
  reported (info), not failed;
- appended label lines and copies.csv rows match one to one (line numbers, count, category = the
  copies.csv cat, ship when the column is missing);
  train frames without copies have byte-identical points; no copy return inside the camera FOV lies outside every label
  box, except r1 isolated strays (no other copy point within ISO_KF = 1.5 m in xy; info copy_r1_strays);
- any failure -> exit status 1 (after check.md is written);
- ship counts per point bin (1-5 / 6-10 / 11-20 / 21+; plus 0) before (r1 train) and after (+ copies).
Writes <tree>/check.md and prints it.  Run: python sparse_aug/check_dataset.py [--tree DIR]
"""
import argparse
import filecmp
import os.path as osp

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import make_dataset as M
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', default=M.OUT)
    a = ap.parse_args()
    t = a.tree
    F = C.frames()
    I = C.infos_train()
    B = C.r1_boxes()
    tr = set(C.split_ids('train'))
    cp = pd.read_csv(osp.join(t, 'copies.csv')) if osp.getsize(osp.join(t, 'copies.csv')) > 1 else pd.DataFrame()
    assert filecmp.cmp(osp.join(t, 'frames.csv'), osp.join(C.R1, 'frames.csv'), shallow=False)
    for p in ('train', 'test'):
        assert filecmp.cmp(osp.join(t, 'ImageSets', p + '.txt'), osp.join(C.R1, 'ImageSets', p + '.txt'), shallow=False)
    bad = dict(test_bytes=0, label_prefix=0, orig_count=0, orig_points=0, copy_count=0, copy_vis=0, calib=0,
               dup_cell=0, copy_label=0, copy_overlap=0, label_registry=0, nocopy_bytes=0, copy_points_unlabelled=0)
    info = dict(copy_boxes_with_release_points=0, copy_r1_strays=0)     # reported, not a failure (scene points may lie in a copy box)
    G = C.OusterGrid()
    after_n = []
    for gid in F.index:
        stem = '%06d' % gid
        if not filecmp.cmp(osp.join(t, 'calib_aligned', stem + '.txt'), osp.join(C.R1, 'calib_aligned', stem + '.txt'),
                           shallow=False):
            bad['calib'] += 1
        lab0 = open(osp.join(C.R1, 'label_aligned', stem + '.txt')).read()
        lab = open(osp.join(t, 'label_aligned', stem + '.txt')).read()
        if not lab.startswith(lab0):
            bad['label_prefix'] += 1
        # appended label lines <-> copies.csv rows, one to one, all 'ship'
        lines0 = [ln for ln in lab0.splitlines() if ln.strip()]
        lines = [ln for ln in lab.splitlines() if ln.strip()]
        mine = cp[cp.gid == gid] if len(cp) else pd.DataFrame(columns=['label_line'])
        cats = dict(zip(mine.label_line.astype(int), mine['cat'] if 'cat' in mine else ['ship'] * len(mine)))
        if (sorted(mine.label_line.astype(int)) != list(range(len(lines0), len(lines)))
                or any(lines[i].split()[0] != cats.get(i) for i in range(len(lines0), len(lines)))):
            bad['label_registry'] += 1
        if gid not in tr:
            if not (filecmp.cmp(osp.join(t, 'points', stem + '.bin'), osp.join(C.POINTS, stem + '.bin'), shallow=False)
                    and lab == lab0):
                bad['test_bytes'] += 1
            continue
        if not len(mine):
            bad['nocopy_bytes'] += int(not filecmp.cmp(osp.join(t, 'points', stem + '.bin'),
                                                       osp.join(C.POINTS, stem + '.bin'), shallow=False))
        new = np.fromfile(osp.join(t, 'points', stem + '.bin'), np.float32).reshape(-1, 4).astype(float)
        old = C.read_cloud(gid)
        R = C.rot(F, gid)
        p2, l2c, l2ca = C.calib(gid)
        qA = new[:, :3] @ R.T
        fov = C.fov_mask(new, p2, l2c)
        g = B[B.gid == gid]
        newset = set(map(tuple, new.astype(np.float32).tolist()))
        oldset = set(map(tuple, old.astype(np.float32).tolist()))
        for r, inst in zip(g.itertuples(), I[gid]['instances']):
            box = np.array([getattr(r, k) for k in C.BOX])
            if int((fov & C.count_mask(qA, box)).sum()) != inst['num_lidar_pts']:
                bad['orig_count'] += 1
            c, Rb, d = C.raw_box_pose(r)
            om = C.in_obox(old, c, Rb, d, tol=C.T2.RAW_TOL)
            if not all(tuple(v) in newset for v in old[om].astype(np.float32).tolist()):
                bad['orig_points'] += 1
        if len(cp) and (cp.gid == gid).any():
            labs = np.array([[float(x) for x in ln.split()[1:8]] for ln in lab.splitlines() if ln.strip()])
            ring, col, _ = G.ring_col(new)
            u, inv, cnt = np.unique(ring * G.W + col, return_inverse=True, return_counts=True)
            is_new = np.array([tuple(v) not in oldset for v in new.astype(np.float32).tolist()])
            bad['dup_cell'] += len(np.unique(inv[(cnt[inv] > 1) & is_new]))    # cells with 2+ returns, one a copy's
            q32 = qA.astype(np.float32)
            inany = np.zeros(len(new), bool)
            for b in labs:
                inany |= C.V2.points_in_box_mask(q32, [b[0], b[1], b[2] + b[5] / 2], b[3:6], b[6])
            un = is_new & fov & ~inany                                           # copy returns in no label box
            if un.any():   # r1 isolated strays (no other copy point within T2.ISO_KF in xy) may stay out (r1 rule)
                nk = cKDTree(qA[is_new, :2]).query(qA[un, :2], k=2)[0][:, 1]
                stray = nk > C.T2.ISO_KF
                info['copy_r1_strays'] += int(stray.sum())
                bad['copy_points_unlabelled'] += int((~stray).sum())
            for r in cp[cp.gid == gid].itertuples():
                box = np.array([getattr(r, 'box_' + k) for k in C.BOX])
                n = int((fov & C.count_mask(qA, box)).sum())
                if getattr(r, 'cat', 'ship') == 'ship':
                    after_n.append(n)            # the bin table below is about ships
                bad['copy_count'] += int(n != r.n)
                bad['copy_vis'] += int(C.visibility(box, p2, l2ca) != 2)
                bad['copy_label'] += int(r.label_line >= len(labs) or not np.allclose(labs[r.label_line], box, atol=1e-5))
                bad['copy_overlap'] += int(any(M.A.bev_overlap(box, labs[j]) for j in range(len(labs))
                                               if j != r.label_line))
                inb = C.V2.points_in_box_mask(qA.astype(np.float32), [box[0], box[1], box[2] + box[5] / 2], box[3:6],
                                              box[6])
                info['copy_boxes_with_release_points'] += int((inb & ~is_new).any())
    # bins: all train ships (any visibility), and fully visible ones
    rows = []
    real = [(i['num_lidar_pts'], i['cam_visibility']) for x in I.values() for i in x['instances']
            if i['category'] == 'ship']
    rn = pd.DataFrame(real, columns=['n', 'vis'])
    an = pd.DataFrame({'n': after_n, 'vis': 2})
    order = ['pts 0'] + [b for b, _, _ in C.PT_BINS_SHIP]
    for name, sub in (('all train ships', lambda d: d), ('fully visible', lambda d: d[d.vis == 2])):
        b0 = sub(rn).n.map(C.pt_bin).value_counts().reindex(order).fillna(0).astype(int)
        b1 = b0 + sub(an).n.map(C.pt_bin).value_counts().reindex(order).fillna(0).astype(int)
        for k in order:
            rows.append(dict(set=name, bin=k, before=b0[k], before_share=b0[k] / b0.sum(), after=b1[k],
                             after_share=b1[k] / b1.sum(), added=b1[k] - b0[k]))
    sh = pd.DataFrame(rows)
    md = ['# check of %s' % t, '', 'failures: %s' % bad, '', 'info: %s' % info, '',
          'copies %d in %d train frames (of %d)' % (len(cp), cp.gid.nunique() if len(cp) else 0, len(tr)), '',
          '| set | bin | before | before share | after | after share | added |', '|---|---|---|---|---|---|---|']
    md += ['| %s | %s | %d | %.1f %% | %d | %.1f %% | %d |' % (r.set, r.bin, r.before, 100 * r.before_share, r.after,
                                                              100 * r.after_share, r.added) for r in sh.itertuples()]
    if len(cp):
        md += ['', 'copies per frame: %s' % cp.groupby('gid').size().value_counts().sort_index().to_dict(),
               'copies by sequence: %s' % cp.seq.value_counts().to_dict(),
               'copy range median %.1f m; individuals %d; plane %s; limited %d' % (
                   cp.r.median(), cp.ind.nunique(), cp.plane.value_counts().to_dict(), int(cp.limited.sum()))]
    open(osp.join(t, 'check.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    if any(bad.values()):
        raise SystemExit('check failed: %s' % {k: v for k, v in bad.items() if v})


if __name__ == '__main__':
    main()
