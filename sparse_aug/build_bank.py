"""Step 1 (source bank) + the real-ship reference table + per-sequence water planes. Train split only.

Per train frame (fixed_s2_240 train.txt) and r1 box:
  object points  = raw-cloud points (S frame) inside the raw label box + RAW_TOL (as tight_t2 / r1);
  counted points = FOV-crop points (velodyne_reduced crop, far clip 100 m) in A, beyond the ego radius, inside the
                   r1 box (= num_lidar_pts of the r1 infos; checked equal here);
  stats of every train ship -> work/real_ships_train.csv (n, range, rings / columns occupied, z-span of the counted
  points, r1 L / W / H, median SIGNAL, visibility, approximate individual id).
Source bank (step 1): class ship, n >= --min-pts, cam_visibility == 2 (fully inside the image, i.e. not
FOV-truncated), range >= --min-range (SIGNAL is suppressed below ~5 m, so 1/r^2 scaling would be wrong there).
Per source: object points (S xyz, raw SIGNAL, ring, col), neighbour-sweep points in the raw box (A, for the r1 stray
cut), raw label box, e1 box, r1 box, seq, gid, obj, range, n -> work/bank.pkl.
Buoy sources (ships and buoys copied up per cell alike): class buoy, n >= --min-pts-buoy, same visibility /
range gates, same fields, src = BUOY_SRC0 + index, own approximate individual ids -> work/bank.pkl 'bank_buoy' ('bank'
stays the ship bank, unchanged).
Water planes (step 3): per train sequence, robust plane z = a x + b y + c (A frame) through near-boat water returns
(non-object, 3-20 m, below the sensor; fit_water_plane). Sequences that fail the gate (water_ok) get the prior slope
= median of the measured slopes, with the spread of the measured slopes as its uncertainty -> work/water_planes.csv.
Only slope differences are used by the move (the offset c cancels).

Run: python sparse_aug/build_bank.py [--min-pts 21] [--min-range 5]
"""
import argparse
import os.path as osp
import pickle

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import common as C

BUOY_SRC0 = 100000      # buoy source ids, apart from the ship ids (0 ..)
BUSAN_C0_FULL = -2.503815   # busan-3530 fit_c of the full train set (water_planes.csv)


def link_individuals(ships, gap=5, dist=3.0):
    """Approximate individual ids (annotation ids are not track ids): within a sequence, in gid order, a box joins
    the track whose last box is <= gap frames back and <= dist m away (BEV, A frame), else starts a new one."""
    ids = np.full(len(ships), -1)
    nxt = 0
    for seq, g in ships.groupby('seq'):
        order = sorted(g.gid.unique())
        pos = {gid: i for i, gid in enumerate(order)}
        tracks = []                                   # [frame index, x, y, id]
        for gid in order:
            rows = g[g.gid == gid]
            fi = pos[gid]
            used = set()
            for ix, r in rows.iterrows():
                best, bd = None, dist
                for t in tracks:
                    if fi - t[0] <= gap and t[3] not in used:
                        d = np.hypot(r.x - t[1], r.y - t[2])
                        if d < bd:
                            best, bd = t, d
                if best is None:
                    best = [fi, r.x, r.y, nxt]
                    tracks.append(best)
                    nxt += 1
                best[0], best[1], best[2] = fi, r.x, r.y
                used.add(best[3])
                ids[ships.index.get_loc(ix)] = best[3]
    return ids


def fit_water_plane(Q, rmode=12.0, band=0.35, iters=6):
    """Robust plane z = a x + b y + c through near-boat water returns. Q: (N, 3) A-frame non-object points at
    --water-rmin..--water-rmax with z < 0 (water is below the sensor; farther non-object returns are mostly unlabelled
    moored boats, quays and shore, checked on z-vs-range plots). Start: mode of z (0.1 m bins, -4..0 m) of the points
    within rmode, keep |z - mode| < band, least squares plane, then keep |z - plane| < band and refit (iters).
    Returns dict(a, b, c, n_in, mad, sectors (of 12 azimuth sectors with >= 30 inliers), r10, r90) or None."""
    rr = np.hypot(Q[:, 0], Q[:, 1])
    if (rr <= rmode).sum() < 100:
        return None
    h, e = np.histogram(Q[rr <= rmode, 2], bins=np.arange(-4.0, 0.01, 0.1))
    z0 = e[np.argmax(h)] + 0.05
    X = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]
    m = np.abs(Q[:, 2] - z0) < band
    for _ in range(iters):
        if m.sum() < 30:
            return None
        beta = np.linalg.lstsq(X[m], Q[m, 2], rcond=None)[0]
        res = Q[:, 2] - X @ beta
        m = np.abs(res) < band
    az = np.degrees(np.arctan2(Q[m, 1], Q[m, 0]))
    sect = int((np.histogram(az, bins=12, range=(-180, 180))[0] >= 30).sum())
    r10, r90 = np.percentile(rr[m], [10, 90])
    return dict(a=beta[0], b=beta[1], c=beta[2], n_in=int(m.sum()), mad=float(np.median(np.abs(res[m]))),
                sectors=sect, r10=float(r10), r90=float(r90))


def water_ok(f, min_in=200, min_sect=5, max_mad=0.16, c_rng=(-3.0, -0.5), max_r10=10.0):
    """Quality gate for a measured water plane: enough inliers spread in azimuth, thin band, water level below the
    sensor by 0.5-3 m (catamarans ~0.8-1 m, Busan ship ~2.5 m) and the inliers near the boat (not a quay base)."""
    return (f is not None and f['n_in'] >= min_in and f['sectors'] >= min_sect and f['mad'] <= max_mad
            and c_rng[0] <= f['c'] <= c_rng[1] and f['r10'] <= max_r10)


def plane_fit_boxes(z, x, y):
    """Huber plane through box-bottom evidence (buoys); returns (a, b, c, MAD) or None."""
    if len(z) < 30:
        return None
    X = np.c_[x, y, np.ones(len(z))]
    beta = np.linalg.lstsq(X, z, rcond=None)[0]
    for _ in range(20):
        r = z - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-3
        w = np.minimum(1, 1.5 * s / np.maximum(np.abs(r), 1e-9))
        beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], z * np.sqrt(w), rcond=None)[0]
    return (*beta, float(np.median(np.abs(z - X @ beta))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-pts', type=int, default=21)
    ap.add_argument('--min-range', type=float, default=5.0)
    ap.add_argument('--min-pts-buoy', type=int, default=6, help='buoy sources: counted points >= this')
    ap.add_argument('--water-rmin', type=float, default=3.0)
    ap.add_argument('--water-rmax', type=float, default=20.0)
    ap.add_argument('--nonobj-tol', type=float, default=1.0, help='m around every raw / r1 box = not water')
    ap.add_argument('--boot', type=int, default=200, help='frame bootstrap draws for the plane slope sd')
    a = ap.parse_args()

    G = C.OusterGrid()
    F = C.frames()
    B = C.r1_boxes()
    B = B[B.part == 'train']
    I = C.infos_train()
    rows, bank, water, buoyz = [], [], {}, []
    brows, bbank = [], []
    for gid in sorted(I):
        info = I[gid]
        seq = info['sequence']
        R = C.rot(F, gid)
        p = C.read_cloud(gid)
        qA = p[:, :3] @ R.T
        p2, l2c, l2ca = C.calib(gid)
        fov = C.fov_mask(p, p2, l2c)
        ring, col, _ = G.ring_col(p)
        g = B[B.gid == gid]
        sw = C.sweeps(seq, gid)
        swt = cKDTree(sw[:, :2]) if len(sw) else None
        nonobj = np.ones(len(p), bool)
        for r, inst in zip(g.itertuples(), info['instances']):
            c, Rb, dims = C.raw_box_pose(r)
            om = C.in_obox(p, c, Rb, dims, tol=C.T2.RAW_TOL)
            nonobj &= ~C.in_obox(p, c, Rb, dims, tol=a.nonobj_tol)
            box = np.array([getattr(r, k) for k in C.BOX])
            cm = fov & C.count_mask(qA, box)
            n = int(cm.sum())
            assert n == inst['num_lidar_pts'], (gid, r.obj, n, inst['num_lidar_pts'])
            if r.cat == 'buoy' and om.any():
                buoyz.append((seq, gid, qA[om, 0].mean(), qA[om, 1].mean(), qA[om, 2].min(), np.hypot(r.x, r.y)))
            if r.cat == 'buoy' and n >= a.min_pts_buoy and inst['cam_visibility'] == 2 and \
                    np.hypot(r.x, r.y) >= a.min_range:
                inb = C.in_obox(sw @ R, c, Rb, dims, tol=0.5) if len(sw) else np.zeros(0, bool)
                bbank.append(dict(
                    src=BUOY_SRC0 + len(bbank), cat='buoy', seq=seq, site=info['site'], gid=gid, obj=int(r.obj), n=n,
                    r=float(np.hypot(r.x, r.y)), pS=p[om, :3].copy(), sig=p[om, 3].copy(), ring=ring[om].copy(),
                    col=col[om].copy(), sweepA=sw[inb].copy(), R=R, raw=dict(c=c, yaw=float(r.rel_yaw), dims=dims),
                    e1=np.array([getattr(r, 'pre_r1_' + k) for k in C.BOX]), r1=box, raw_dims=dims, L=r.dx, W=r.dy,
                    H=r.dz))
            if r.cat == 'buoy':
                brows.append(dict(seq=seq, gid=gid, obj=r.obj, x=r.x, y=r.y))
            if r.cat != 'ship':
                continue
            rng = float(np.hypot(r.x, r.y))
            zs = qA[cm, 2]
            rows.append(dict(seq=seq, site=info['site'], gid=gid, obj=r.obj, n=n, n_obj=int(om.sum()), r=rng,
                             x=r.x, y=r.y, yaw=r.yaw, L=r.dx, W=r.dy, H=r.dz, vis=inst['cam_visibility'],
                             rings=len(np.unique(ring[cm])), cols=len(np.unique(col[cm])),
                             zspan=float(zs.max() - zs.min()) if n else np.nan,
                             sig_med=float(np.median(p[cm, 3])) if n else np.nan,
                             zlow_obj=float(qA[om, 2].min()) if om.any() else np.nan,
                             **(dict(zlow=float(zs.min()), zlow_x=float(qA[cm, 0][np.argmin(zs)]),
                                     zlow_y=float(qA[cm, 1][np.argmin(zs)])) if n else {})))
            if n >= a.min_pts and inst['cam_visibility'] == 2 and rng >= a.min_range:
                inb = C.in_obox(sw @ R, c, Rb, dims, tol=0.5) if len(sw) else np.zeros(0, bool)
                bank.append(dict(
                    src=len(bank), seq=seq, site=info['site'], gid=gid, obj=int(r.obj), n=n, r=rng,
                    pS=p[om, :3].copy(), sig=p[om, 3].copy(), ring=ring[om].copy(), col=col[om].copy(),
                    sweepA=sw[inb].copy(), R=R,
                    raw=dict(c=c, yaw=float(r.rel_yaw), dims=dims),
                    e1=np.array([getattr(r, 'pre_r1_' + k) for k in C.BOX]),
                    r1=box, raw_dims=dims, L=r.dx, W=r.dy, H=r.dz))
        rr = np.hypot(qA[:, 0], qA[:, 1])
        k = nonobj & (rr >= a.water_rmin) & (rr <= a.water_rmax) & (qA[:, 2] < 0)
        water.setdefault(seq, []).append(qA[k])
    real = pd.DataFrame(rows)
    real['ind'] = link_individuals(real.rename(columns={}))
    # bank sources inherit the individual id
    key = {(r.gid, r.obj): r.ind for r in real.itertuples()}
    for s in bank:
        s['ind'] = int(key[(s['gid'], s['obj'])])
    br = pd.DataFrame(brows)
    br['ind'] = link_individuals(br) + 10 ** 6         # buoy individuals, apart from the ship ids
    bkey = {(r.gid, r.obj): r.ind for r in br.itertuples()}
    for s in bbank:
        s['ind'] = int(bkey[(s['gid'], s['obj'])])
    real.to_csv(osp.join(C.OUT, 'real_ships_train.csv'), index=False)
    pickle.dump(dict(bank=bank, bank_buoy=bbank, args=vars(a)), open(osp.join(C.OUT, 'bank.pkl'), 'wb'))

    # ---- water planes: measured where the gate passes, else the prior (median slope of the measured planes)
    rng = np.random.default_rng(0)
    bz = pd.DataFrame(buoyz, columns=['seq', 'gid', 'x', 'y', 'zlow', 'r'])
    wp = []
    for seq, parts in sorted(water.items()):
        Q = np.concatenate(parts)
        f = fit_water_plane(Q)
        row = dict(seq=seq, n_frames=len(parts), n_cand=len(Q), measured=water_ok(f))
        if f is not None:
            row.update({'fit_' + k: v for k, v in f.items()})
            sl = []
            for _ in range(a.boot):
                idx = rng.integers(len(parts), size=len(parts))
                fb = fit_water_plane(np.concatenate([parts[i] for i in idx]))
                if fb is not None:
                    sl.append((fb['a'], fb['b']))
            sl = np.array(sl)
            row['fit_slope_sd_deg'] = float(np.degrees(np.sqrt(sl.var(0).sum()))) if len(sl) > 10 else np.nan
        g = bz[(bz.seq == seq) & (bz.r <= 60)]
        fb = plane_fit_boxes(g.zlow.values, g.x.values, g.y.values)
        if fb is not None:       # comparison only: buoy lowest points rise with range (lowest visible return)
            row.update(buoy_n=len(g), buoy_tilt_deg=float(np.degrees(np.arctan(np.hypot(fb[0], fb[1])))),
                       buoy_dir_deg=float(np.degrees(np.arctan2(fb[1], fb[0]))))
        wp.append(row)
    wp = pd.DataFrame(wp)
    meas = wp[wp.measured]
    pa, pb = float(meas.fit_a.median()), float(meas.fit_b.median())
    # prior uncertainty: spread of the measured slope vectors around the prior (rms, deg)
    prior_sd = float(np.degrees(np.sqrt(np.mean((meas.fit_a - pa) ** 2 + (meas.fit_b - pb) ** 2))))
    wp['source'] = np.where(wp.measured, 'measured', 'prior')
    wp['a'] = np.where(wp.measured, wp.fit_a, pa)
    wp['b'] = np.where(wp.measured, wp.fit_b, pb)
    wp['slope_sd_deg'] = np.where(wp.measured, wp.get('fit_slope_sd_deg'), prior_sd)
    # water level at the sensor (only used for the clutter height cut and the plane-relative bottom statistic):
    # measured fit, else the site's: Busan = the near-boat fit of busan-3530 (gated out only for its 2 sectors),
    # catamarans = median of the measured fits
    cat_c0 = float(meas.fit_c.median())
    bus = wp[wp.seq == 'busan-20221102-3530']
    bus_c0 = float(bus.fit_c.iloc[0]) if len(bus) and np.isfinite(bus.fit_c.iloc[0]) else np.nan
    bus_src = 'busan-3530 fit'
    if not np.isfinite(bus_c0) and C.TRAIN_LIST:
        # label-fraction subsets: busan-3530 often has too few near-water returns in the subset. Then the
        # median fit offset of the subset's other Busan sequences; if none, the full-train busan-3530 fit (rig height
        # above water, only used for the land-clutter height cut) -- a full-train value, flagged in c0_source
        bf = wp[wp.seq.str.startswith('busan') & np.isfinite(wp.get('fit_c', np.nan))]
        if len(bf):
            bus_c0, bus_src = float(bf.fit_c.median()), 'subset busan median fit'
        else:
            bus_c0, bus_src = BUSAN_C0_FULL, 'FULL-TRAIN busan-3530 fit (fallback)'
    wp['c0'] = np.where(wp.measured, wp.fit_c, np.where(wp.seq.str.startswith('busan'), bus_c0, cat_c0))
    wp['c0_source'] = np.where(wp.measured, 'measured', np.where(wp.seq.str.startswith('busan'), bus_src,
                                                                   'catamaran median'))
    wp['tilt_deg'] = np.degrees(np.arctan(np.hypot(wp.a, wp.b)))
    wp['dir_deg'] = np.degrees(np.arctan2(wp.b, wp.a))
    wp.to_csv(osp.join(C.OUT, 'water_planes.csv'), index=False)
    print('prior slope a %.4f b %.4f = %.2f deg toward %.1f deg, sd %.2f deg (from %d measured sequences)'
          % (pa, pb, np.degrees(np.arctan(np.hypot(pa, pb))), np.degrees(np.arctan2(pb, pa)), prior_sd, len(meas)))
    pd.set_option('display.width', 250)
    print(wp[['seq', 'source', 'c0', 'fit_n_in', 'fit_sectors', 'fit_mad', 'fit_c', 'fit_r10', 'tilt_deg', 'dir_deg',
              'slope_sd_deg', 'buoy_n', 'buoy_tilt_deg', 'buoy_dir_deg']].round(3).to_string())
    src = pd.DataFrame([{k: s[k] for k in ('src', 'seq', 'gid', 'obj', 'n', 'r', 'L', 'W', 'H', 'ind')} for s in bank])
    src.to_csv(osp.join(C.OUT, 'bank_sources.csv'), index=False)
    print('\nreal train ships', len(real), 'sources', len(bank), 'individuals', src.ind.nunique())
    print('buoy sources', len(bbank), 'individuals', len({s['ind'] for s in bbank}),
          pd.Series([s['seq'] for s in bbank]).value_counts().to_dict())
    print(src.groupby('seq').agg(n=('src', 'size'), ind=('ind', 'nunique'), r=('r', 'median'), pts=('n', 'median'),
                                 L=('L', 'median')).round(1).to_string())


if __name__ == '__main__':
    main()
