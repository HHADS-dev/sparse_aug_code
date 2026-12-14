"""Pilot GT "t2": one point-tight rule meant for both real data and the simulator.

tight(pts, yaw, margin): in the gravity-aligned frame, the object's points rotated into the box axes at yaw; box =
min-max extent per axis + 2 x margin, centred on the extent. Rev. 3: margin 0.10 m (ships, other) /
0.03 m (buoys), buoy sides at least the raw label's; height = max(raw label height, point z-span +
2 margin), centred on the object points (rule B;
n_z_out = object points outside it in z, 0 by construction); t2b far push = 0.10 x ship length. Same as
threepp_harbour/export_seepersea.tight_box except the fixed margin replaces its 5 mm pad / 0.10 m minimum / one-point
cube (the simulator would switch to this rule too).
Real data: yaw = e1 yaw (the R-rotated label heading); object points = full-360 keyframe points inside the raw label
box (consistent with the annotator's box; earlier pilots used the e1 box), minus isolated stray points (isolated()). No point -> rotate only (R-rotated raw centre, raw sides, e1 yaw;
such GT is ignored in eval anyway).
Writes ../out/t2_<seq>.csv (gid, obj, cat, src, n_obj_pts, t2_x ... t2_yaw, t2_method, t2b_x ... t2b_yaw).
t2b: t2, and for ships the far corner pushed FAR_W further along the line of sight (far_widen;
t2b_grow_L / t2b_grow_W = growth along the length / width). Run: python -I tight_t2.py
"""
import os
import os.path as osp
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA_ROOT = os.environ.get('SEEPERSEA_ROOT') or '.'
AL = DATA_ROOT + '/dataset_audit/release_labels/aligned/runs'
DATA = DATA_ROOT + '/data_e1/SeePerSea_aligned_e1'
OUT = osp.join(osp.dirname(osp.abspath(__file__)), '..', 'out')
SEQS = [a for a in sys.argv[1:] if not a.startswith('--')] or ['barbados-202302220530-1815', 'barbados-202302220530-430']
MARGIN = 0.10   # m per side (ships, other)
MARGIN_BUOY = 0.03   # m per side for buoys (smaller; buoy boxes are 0.2-0.4 m)
RAW_TOL = 0.05   # m: a point this close outside a raw-label face still counts as inside
ISO_KF, ISO_SWEEP = 1.5, 0.5   # isolated keyframe point: no keyframe point within 1.5 m and no sweep point within 0.5 m
FAR_W = 0.50    # rev. 1-2 fixed push (kept for reference)
FAR_FRAC = 0.10  # t2b: far-corner push = FAR_FRAC x ship length (raw label's longer side);
                 # 0.10 matches the old 0.5 m at the ~5 m median ship
F = pd.read_csv(osp.join(DATA, 'frames.csv')).set_index('global_id')
RC = ['r00', 'r01', 'r02', 'r10', 'r11', 'r12', 'r20', 'r21', 'r22']


def tight(pts, yaw, margin=MARGIN, pts_z=None):
    """(x, y, z_bottom, dx, dy, dz, yaw) around pts (N >= 1, aligned frame) at yaw; z extent from pts_z when given
    (stray points are cut in xy only, z keeps every object point)."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    q = pts @ Rz                                    # into the box axes
    lo, hi = q.min(0) - margin, q.max(0) + margin
    if pts_z is not None:
        lo[2], hi[2] = pts_z[:, 2].min() - margin, pts_z[:, 2].max() + margin
    ctr = Rz @ ((lo + hi) / 2)
    d = hi - lo
    return (ctr[0], ctr[1], ctr[2] - d[2] / 2, d[0], d[1], d[2], yaw)


def far_widen(b, extra=FAR_W):
    """t2b: push the far corner of the box extra metres further along the line of sight (sensor ->
    box centre, BEV): each of the two far faces moves by extra x |line-of-sight component| along its axis, so
    broadside -> width + extra, bow / stern on -> length + extra, 45 deg -> both + 0.71 extra (the diagonal).
    Continuous in the viewing angle. Centre moves extra / 2 along the line of sight. Returns (box, (ex, ey))."""
    x, y, zb, dx, dy, dz, yaw = b
    c, s = np.cos(yaw), np.sin(yaw)
    rng = np.hypot(x, y)
    ux, uy = (c * x + s * y) / rng, (-s * x + c * y) / rng   # unit line of sight (away from the sensor), box frame
    ex, ey = extra * abs(ux), extra * abs(uy)
    cx, cy = ux * extra / 2, uy * extra / 2                  # centre shift in the box frame = half of each growth
    return (x + c * cx - s * cy, y + s * cx + c * cy, zb, dx + ex, dy + ey, dz, yaw), (ex, ey)


def isolated(k, sweep_tree):
    """Keyframe points with no other keyframe point within ISO_KF and no neighbour-sweep point (j14 window, +-0.5 s)
    within ISO_SWEEP, distances in the xy plane only (a point alone in z, e.g. a mast tip, is not cut):
    stray returns that would stretch a min-max box. sweep_tree is a 2-d tree of the sweep points' x, y."""
    if len(k) < 2:
        return np.zeros(len(k), bool)
    k = k[:, :2]
    nk = cKDTree(k).query(k, k=2)[0][:, 1]
    ns = sweep_tree.query(k)[0] if sweep_tree is not None else np.full(len(k), np.inf)
    return (nk > ISO_KF) & (ns > ISO_SWEEP)


def in_box(p, x, y, zb, dx, dy, dz, yaw, tol=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    lx, ly = c * (p[:, 0] - x) + s * (p[:, 1] - y), -s * (p[:, 0] - x) + c * (p[:, 1] - y)
    return ((np.abs(lx) <= dx / 2 + tol) & (np.abs(ly) <= dy / 2 + tol) & (p[:, 2] >= zb - tol)
            & (p[:, 2] <= zb + dz + tol))


if __name__ == '__main__':
    for seq in SEQS:
        e = pd.read_csv(osp.join(AL, f'e1_{seq}', 'boxes_aligned.csv'))
        out, cloud = [], {}
        for r in e.itertuples():
            gid = int(r.gid)
            R = F.loc[gid, RC].values.astype(float).reshape(3, 3)
            if gid not in cloud:
                p = np.fromfile(osp.join(DATA, 'points', '%06d.bin' % gid), np.float32).reshape(-1, 4)[:, :3]
                p = p.astype(float)[np.isfinite(p).all(1) & (np.abs(p) < 300).all(1)]
                dp = f'{AL}/j14_{seq}/points_dump/{gid:06d}.npz'
                sw = np.load(dp) if osp.exists(dp) else None
                sw = sw['pts'][~sw['kf']].astype(float) if sw is not None else np.zeros((0, 3))
                cloud[gid] = (p @ R.T, cKDTree(sw[:, :2]) if len(sw) else None, p)
            q, swt, praw = cloud[gid]
            # object points = those inside the raw label box (annotator's call on clutter / neighbours),
            # tested in the raw sensor frame where it was drawn; the e1 box is no longer used to pick points
            # RAW_TOL: the raw labels are point-tight, so many object points sit exactly on a face
            # (barbados-0222-740 gid 8096: 3 of 5 catamaran points on the faces were lost to float rounding)
            m = in_box(praw, r.rel_x, r.rel_y, r.rel_zc - r.rel_dz / 2, r.rel_dx, r.rel_dy, r.rel_dz, r.rel_yaw,
                       tol=RAW_TOL)
            m_e1 = in_box(q, r.x, r.y, r.zb, r.dx, r.dy, r.dz, r.yaw)
            cr = R @ np.array([r.rel_x, r.rel_y, r.rel_zc])        # R-rotated raw-label centre
            mg = MARGIN_BUOY if r.cat == 'buoy' else MARGIN
            if m.any():
                k = q[m]
                iso = isolated(k, swt)
                if iso.all():
                    iso[:] = False                  # nothing left: keep them all (1-2 point targets)
                t2, method = tight(k[~iso], r.yaw, margin=mg, pts_z=k), 'tight'
                # height = max(raw label height, point z-span + 2 margin), centred on the points
                lo, hi = k[:, 2].min(), k[:, 2].max()
                dz = max(r.rel_dz, hi - lo + 2 * mg)
                t2 = t2[:2] + ((lo + hi) / 2 - dz / 2,) + t2[3:5] + (dz, t2[6])
                if r.cat == 'buoy':
                    # buoy xy sides at least the raw label's sides (1-2 point buoys shrank to 0.06-0.22 m),
                    # grown symmetrically about the point-tight centre
                    hx = R @ np.array([np.cos(r.rel_yaw), np.sin(r.rel_yaw), 0.0])
                    dd = abs((np.arctan2(hx[1], hx[0]) - r.yaw + np.pi / 2) % np.pi - np.pi / 2)
                    rx, ry = (r.rel_dx, r.rel_dy) if dd < np.pi / 4 else (r.rel_dy, r.rel_dx)
                    t2 = t2[:3] + (max(t2[3], rx), max(t2[4], ry)) + t2[5:]
            else:
                hx = R @ np.array([np.cos(r.rel_yaw), np.sin(r.rel_yaw), 0.0])
                dd = abs((np.arctan2(hx[1], hx[0]) - r.yaw + np.pi / 2) % np.pi - np.pi / 2)
                sx, sy = (r.rel_dx, r.rel_dy) if dd < np.pi / 4 else (r.rel_dy, r.rel_dx)
                t2, method = (cr[0], cr[1], cr[2] - r.rel_dz / 2, sx, sy, r.rel_dz, r.yaw), 'rotate_only'
            t2b, ax = far_widen(t2, FAR_FRAC * max(r.rel_dx, r.rel_dy)) if r.cat == 'ship' else (t2, (0.0, 0.0))
            kz = q[m]
            z_out = int(((kz[:, 2] < t2[2]) | (kz[:, 2] > t2[2] + t2[5])).sum()) if m.any() else 0
            out.append(dict(**{f't2b_{k}': float(v) for k, v in zip(('x', 'y', 'zb', 'dx', 'dy', 'dz', 'yaw'), t2b)},
                            t2b_grow_L=ax[0], t2b_grow_W=ax[1],
                            gid=gid, obj=r.obj, cat=r.cat, src=r.src, n_obj_pts=int(m.sum()), n_e1_pts=int(m_e1.sum()), n_iso=int(iso.sum()) if m.any() else 0, tilt=r.tilt,
                            raw_L=max(r.rel_dx, r.rel_dy), raw_W=min(r.rel_dx, r.rel_dy), raw_H=r.rel_dz,
                            e1_x=r.x, e1_y=r.y, e1_L=r.dx, e1_W=r.dy, e1_H=r.dz,
                            **{f't2_{k}': float(v) for k, v in zip(('x', 'y', 'zb', 'dx', 'dy', 'dz', 'yaw'), t2)},
                            t2_method=method, n_z_out=z_out))
        o = pd.DataFrame(out)
        o.to_csv(osp.join(OUT, f't2_{seq}.csv'), index=False)
        o['shift'] = np.hypot(o.t2_x - o.e1_x, o.t2_y - o.e1_y)
        print('\n' + seq, o.t2_method.value_counts().to_dict())
        print(o.groupby(['cat']).agg(n=('obj', 'size'), pts=('n_obj_pts', 'median'),
                                     raw=('raw_L', 'median'), e1=('e1_L', 'median'), t2=('t2_dx', 'median'),
                                     rawW=('raw_W', 'median'), e1W=('e1_W', 'median'), t2W=('t2_dy', 'median'),
                                     rawH=('raw_H', 'median'), e1H=('e1_H', 'median'), t2H=('t2_dz', 'median'),
                                     centre_shift=('shift', 'median')).round(2).to_string())
