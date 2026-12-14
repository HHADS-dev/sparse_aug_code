"""Level-1 sparse-ship augmentation: move a dense real ship farther and resample it on the Ouster grid (steps 2-7)
plus the in-place dropout control. Each step is a function with its parameters in PARAMS (CLI overrides).

  2 draw_new_range   target point bin uniform over BINS, n_t uniform in the bin, r' = r0 (n0 / n_t)^(1 / N_EXP),
                     capped at R_MAX, outward only (r' >= r0 + MIN_STEP)
  3 move_matrix      rigid move in the gravity-aligned frame A: rotation about the vertical axis through the sensor
                     by dtheta (copy mode: new bearing inside the camera FOV; plus a sub-column phase), translation
                     along the line of sight to r', and dz = w(dest) - w(src) from the sequence water plane
                     (work/water_planes.csv) so the target keeps its height above the water; no scaling. Sequences
                     without a measured plane (PRIOR_MODE 'limit'): displacement capped at DZ_SD_MAX / tan(PRIOR_SD_DEG)
  4 resample         back to the sensor frame S, nearest (ring, col) cell per point from the real beam table, one point
                     per cell (closest to the beam centre), direction snapped onto the beam centre at its own range
  5 signal_dropout   s' = s (r0_i / r'_i)^SIG_EXP per point; keep with P = 1 / (1 + exp(-(ln s' - ln T) / SOFT_W))
                     (T, SOFT_W from the lower edge of real SIGNAL: signal_floor.py -> threshold.json)
  6 rebox            moved raw label box selects the target's points; RAW_BOX 'pointtight' (default) redraws
                     the raw box around them as annotators drew sparse ships ('inherit' = keep the dense raw box);
                     r1 rule (tight_t2 + make_r1_gt) on the points inside it; 0 points -> discard. Only the target's
                     own points are used (scene points are counted in n, never fit the box), and the final box is
                     tested for collision / land again
  7 place            collision (BEV, COLLIDE_MARGIN), land stand-in (non-object clutter clusters, LAND_*), occlusion
                     (cells of the target hit nearer by the scene), background removal (scene points behind the
                     target in its pre-dropout cells); --mode copy (keep the original, new bearing) or replace
  frame_output / object_output: a placed sample (make_sample keep_cloud=True) as a whole augmented frame (points +
                     r1 boxes) or as a standalone object sample
  control            in-place random subset of the same source's object points down to the augmented count, r1 rule

Run (after build_bank.py and signal_floor.py):
  python augment.py --mode copy --draws 3 --seed 0          -> work/samples_copy.pkl, work/samples_copy.csv
  python augment.py --mode replace --draws 3 --seed 0       -> work/samples_replace.*
"""
import argparse
import json
import os.path as osp
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import common as C

PARAMS = dict(
    BINS=((1, 5), (6, 10), (11, 20)),  # target point bins (ships), drawn uniformly
    N_EXP=2.0,             # n ~ r^-N_EXP for the new range (real ships: n ~ r^-2.0 Lperp, R^2 0.88)
    R_MAX=95.0,            # cap on the new centre range (training input far clip is 100 m camera depth)
    MIN_STEP=1.0,          # m; only ever move outward
    SIG_EXP=2.0,           # SIGNAL ~ r^-SIG_EXP (measured slope -1.6 .. -2.0 for ships)
    T=None,                # noise threshold (photon counts); None -> threshold.json (signal_floor.py)
    SOFT_W=None,           # width of the soft threshold in ln(signal); None -> work/threshold.json
    AZ_PHASE=True,         # random sub-column azimuth phase (uniform over one column)
    ELEV_JITTER_DEG=0.0,   # optional +-half-range elevation jitter (sensor pitch noise); 0 = off
    FOV_HALF_DEG=30.0,     # bearing proposals around the camera axis; full visibility checked by projection
    TRIES=20,              # bearing proposals per copy sample
    COLLIDE_MARGIN=1.0,    # m added around every box in the BEV overlap test
    LAND_DIST=5.0,         # m: no clutter point closer than this to the new box (BEV)
    LAND_ZMIN=0.5,         # m above the water plane: lower non-object returns are water / mirror, not clutter
    LAND_EPS=1.5, LAND_MINPTS=5,  # clutter = non-object point with >= LAND_MINPTS neighbours within LAND_EPS (BEV)
    SECTOR_MARGIN_DEG=1.0,  # line-of-sight test: clutter nearer than the target inside its bearing sector +- this
    MAX_OCCLUDED=0.5,      # max share of the target's cells hidden by nearer scene points
    NONOBJ_TOL=1.0,        # m around raw boxes: not clutter
    PRIOR_MODE='limit',    # sequences without a measured water plane: 'limit' = cap the displacement so the
                           # 1-sigma height error stays <= DZ_SD_MAX; 'prior' = move along the prior plane anyway
    PRIOR_SD_DEG=1.5,      # slope uncertainty assumed there (measured planes spread 0.7 deg around the prior, but
                           # barbados-0223-1570 real far ships sit ~2 deg below the prior plane)
    DZ_SD_MAX=0.5,         # m
    FOOTPRINT=True,        # step 4 with the beam footprint: signal = footprint-weighted coverage of the
                           # source surface; False = nearest-cell resampling (first version)
    BEAM_DIV_DEG=0.18,     # Ouster OS1 Rev D datasheet (HW 840-102145-D, FW v2.0, rev. 2/11/2021): divergence FWHM
    BEAM_DIAM=0.0095,      # same datasheet: beam diameter exiting the sensor (m)
    SWEEP_CONT=True,       # a side is also continuous when the +-0.5 s neighbour sweeps of the
                           # source put a target point near the neighbouring cell (missing keyframe return != edge)
    RAW_BOX='pointtight',  # step 6 raw label box of the moved target: 'pointtight' = drawn like the annotators drew
                           # real sparse ships, 'inherit' = the dense source's raw box moved rigidly
    SIGNAL_MODEL=True,     # step 5: True = SIGNAL dropout with T / SOFT_W; False ("no intensity" version) =
                           # geometry only: keep a cell when cover >= COVER_MIN (footprint mode; nearest-cell: keep all)
    COVER_MIN=0.5,         # = the cover at which the target hides the background behind it (fpm in make_sample)
    FILL_VERTICAL=False,   # ship sources: an open vertical patch side (no source point in
                           # the adjacent ring) reaches half the spacing to that ring like a continuous side, instead of
                           # half a footprint; the lower side never below the lowest source return (waterline proxy).
                           # Off = the report setting. Without it a sparse source ring is a ribbon one footprint tall and the
                           # moved copy breaks into scattered points
)
# annotator raw-box convention for ships, measured on train raw labels vs the points inside them (s = r x 0.0123 rad,
# one beam spacing): 1 point -> cube of side s (all 120 cases, ratio 0.998); 2-3 points -> height 0.2 m if the
# z-extent is < 0.2 (85-93 %), else z-extent + s (median 1.03 s), xy sides extent + 0.7 s (median); >= 4 points ->
# point-tight (median pad 0.01-0.02 m, minimum side 0.1 m)
# Buoys (train raw labels): same convention (1 point: cube of side s; 2-3: dz 0.2 m in 75 %, xy pad 0.53 s
# vs 0.72 s for ships; 4-6: point-tight), so buoy copies use it too.
RAW_S = 0.0123


# ------------------------------------------------------------------ geometry helpers

def bev_corners(b):
    x, y, _, dx, dy, _, yaw = b[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    loc = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]]) / 2
    return loc @ np.array([[c, s], [-s, c]]) + [x, y]


def bev_overlap(b1, b2, margin=0.0):
    """Separating-axis test of two BEV rectangles, each grown by margin per side."""
    g = lambda b: np.r_[b[:3], b[3] + 2 * margin, b[4] + 2 * margin, b[5:7]]
    p, q = bev_corners(g(b1)), bev_corners(g(b2))
    for poly in (p, q):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            ax = np.array([-e[1], e[0]])
            a, b = p @ ax, q @ ax
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def dist_to_box(pts, b):
    x, y, _, dx, dy, _, yaw = b[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    lx = c * (pts[:, 0] - x) + s * (pts[:, 1] - y)
    ly = -s * (pts[:, 0] - x) + c * (pts[:, 1] - y)
    return np.hypot(np.maximum(np.abs(lx) - dx / 2, 0), np.maximum(np.abs(ly) - dy / 2, 0))


def plane_z(wp, x, y):
    return wp['a'] * x + wp['b'] * y


# ------------------------------------------------------------------ step 2

def draw_new_range(src, rng, P):
    """Target bin index, target count n_t and new centre range r' (None if it would not move outward)."""
    k = int(rng.integers(len(P['BINS'])))
    lo, hi = P['BINS'][k]
    n_t = rng.uniform(lo - 0.5, hi + 0.5)
    r_new = src['r'] * (src['n'] / n_t) ** (1.0 / P['N_EXP'])
    capped = r_new > P['R_MAX']
    r_new = min(r_new, P['R_MAX'])
    ok = r_new >= src['r'] + P['MIN_STEP']
    return dict(bin_target=k, n_target=n_t, r_new=r_new, capped=bool(capped), outward=bool(ok))


def target_window(src, target, P):
    """(cell sampling) centre ranges r' at which the source is expected to land in the target cell:
    target = dict(r_lo, r_hi, n_lo, n_hi); expected count n0 (r0 / r')^N_EXP in [n_lo, n_hi], r' in [r_lo, r_hi),
    outward by MIN_STEP, <= R_MAX. Returns (lo, hi) or None."""
    r0, n0, e = src['r'], src['n'], 1.0 / P['N_EXP']
    lo = max(target['r_lo'], r0 + P['MIN_STEP'], r0 * (n0 / min(target['n_hi'] + 0.5, n0)) ** e)
    hi = min(target['r_hi'], P['R_MAX'], r0 * (n0 / max(target['n_lo'] - 0.5, 0.5)) ** e)
    return (lo, hi) if lo < hi else None


def draw_target_range(src, target, rng, P):
    """draw_new_range for a target cell: r' uniform in target_window (None -> not reachable)."""
    w = target_window(src, target, P)
    if w is None:
        return None
    r_new = rng.uniform(*w)
    return dict(bin_target=-1, n_target=src['n'] * (src['r'] / r_new) ** P['N_EXP'], r_new=r_new, capped=False,
                outward=True)


# ------------------------------------------------------------------ step 3

def move_matrix(src, r_new, dtheta, wp):
    """A-frame rigid move: rotate about z through the sensor by dtheta, translate along the line of sight to r',
    lift by the water-plane difference. Returns (Rm 3x3, t 3, info)."""
    cx, cy = src['r1'][0], src['r1'][1]
    Rm = C.rz(dtheta)
    c_rot = Rm[:2, :2] @ np.array([cx, cy])
    u = c_rot / np.linalg.norm(c_rot)
    t_xy = (r_new - src['r']) * u
    d = c_rot + t_xy
    dz = plane_z(wp, d[0], d[1]) - plane_z(wp, cx, cy)
    # 1-sigma height error of dz from the slope uncertainty, along the displacement src -> dest
    dz_sd = np.tan(np.radians(wp['slope_sd_deg'])) * np.hypot(d[0] - cx, d[1] - cy)
    return Rm, np.r_[t_xy, dz], dict(dz_plane=float(dz), dz_sd=float(dz_sd), dest_x=float(d[0]), dest_y=float(d[1]))


def elev_jitter(theta, eps):
    """Rotation about the horizontal axis perpendicular to bearing theta (through the sensor) by eps."""
    k = np.array([-np.sin(theta), np.cos(theta), 0.0])
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(eps) * K + (1 - np.cos(eps)) * K @ K


def apply_move(src, Rm, t, R_dst):
    """Moved target: S-frame points of the destination frame, A-frame sweeps, raw box pose in S, e1 / r1 boxes."""
    R = src['R']
    qA = src['pS'] @ R.T @ Rm.T + t
    pS = qA @ R_dst                                            # A -> S of the destination frame
    sw = src['sweepA'] @ Rm.T + t if len(src['sweepA']) else src['sweepA']
    raw = src['raw']
    c = R_dst.T @ (Rm @ (R @ raw['c']) + t)
    Rb = R_dst.T @ Rm @ R @ C.rz(raw['yaw'])
    dth = np.arctan2(Rm[1, 0], Rm[0, 0])
    r1 = src['r1'].copy()
    r1[:2] = Rm[:2, :2] @ r1[:2] + t[:2]
    r1[2] += t[2]
    r1[6] = (r1[6] + dth + np.pi) % (2 * np.pi) - np.pi
    return dict(pS=pS, qA=qA, sweepA=sw, raw_c=c, raw_R=Rb, raw_dims=raw['dims'], e1_yaw=src['e1'][6] + dth,
                r1_rigid=r1)


# ------------------------------------------------------------------ step 4

def resample(pS, G):
    """One point per (ring, col) cell (closest to the beam centre), snapped onto the beam centre.
    Returns (index of the kept source point, snapped S points, ring, col)."""
    ring, col, colf, phi, dcol, valid = G.cells(pS)
    dist = np.hypot(dcol * 2 * np.pi / G.W * np.cos(phi), phi - G.alt[ring])
    idx = np.flatnonzero(valid)
    if not len(idx):                                           # whole target outside the vertical fan
        z = np.zeros(0, int)
        return z, np.zeros((0, 3)), z, z
    key = ring[idx] * G.W + col[idx]
    o = np.lexsort((dist[idx], key))
    first = np.r_[True, key[o][1:] != key[o][:-1]]
    keep = idx[o][first]
    snapped, _ = G.snap(pS[keep], ring[keep], col[keep])
    return keep, snapped, ring[keep], col[keep]


def _hu(d):
    """Horizontal (left of d) and up unit vectors perpendicular to unit directions d (n, 3)."""
    h = np.c_[-d[:, 1], d[:, 0], np.zeros(len(d))]
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    return h, np.cross(d, h)


def patch_geometry(src, G, P):
    """Surface patch each source point stands for, in metres in the plane across its line of sight (cached in src):
    towards a side whose neighbouring source cell (same ring next column / adjacent ring same destaggered column) also
    holds a source point of the target at a similar range -- or (SWEEP_CONT) a point of the +-0.5 s neighbour sweeps lies
    within half the neighbour distance of that cell at a similar range -- the patch reaches half the cell spacing; on an
    open side it reaches half the beam footprint at the source range (the structure produced a return there, its true
    extent is unknown). Returns (cx, hw, cy, hh): centre offset and half size along h and along u.
    FILL_VERTICAL (ships only): an open vertical side reaches half the spacing to the adjacent ring as well (lower side
    capped at the lowest source return); half a footprint stays where there is no adjacent ring or at the lowest return.
    Cached in src per footprint setting (BEAM_DIAM, BEAM_DIV_DEG, SWEEP_CONT, FILL_VERTICAL)."""
    pkey = (P['BEAM_DIAM'], P['BEAM_DIV_DEG'], bool(P.get('SWEEP_CONT')), bool(P.get('FILL_VERTICAL')))
    if src.get('patch_key') == pkey:
        return src['patch']
    p = src['pS']
    rng = np.linalg.norm(p, axis=1)
    d = p / rng[:, None]
    h, u = _hu(d)
    ring, col = src['ring'], src['col']
    occ = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(ring, col))}
    fp = (P['BEAM_DIAM'] + rng * np.radians(P['BEAM_DIV_DEG'])) / 2          # half footprint (FWHM) at r0
    tol = 0.3 + 2 * rng * np.tan(np.radians(0.69))   # continuous surface: <= 0.3 m + 2 ring spacings in range
    ext = np.zeros((len(p), 4))                       # +h, -h, +u, -u
    vfill = np.zeros((len(p), 2))                     # +u, -u: half the distance to the adjacent ring (FILL_VERTICAL)
    dcol = (col + G.shift[ring]) % G.W
    same = np.ones(len(p), bool)
    nbrs = [(ring, (col + 1) % G.W, same), (ring, (col - 1) % G.W, same)]
    for dr in (-1, 1):
        rr = np.clip(ring + dr, 0, G.H - 1)
        nbrs.append((rr, (dcol - G.shift[rr]) % G.W, rr != ring))     # no neighbour beyond the top / bottom ring
    sw = src['sweepA'] @ src['R'] if (P.get('SWEEP_CONT') and len(src['sweepA'])) else np.zeros((0, 3))
    swt = cKDTree(sw) if len(sw) else None
    sw_rng = np.linalg.norm(sw, axis=1)
    for nr, nc, valid in nbrs:
        o, dd = G.beam(nr, nc)
        cell = G.to_sensor(o + np.linalg.norm(G.to_lidar(p) - G.beam(ring, col)[0], axis=1)[:, None] * dd)
        delta = cell - p
        j = np.array([occ.get((int(a), int(b)), -1) for a, b in zip(nr, nc)])
        cont = (j >= 0) & (np.abs(rng[np.maximum(j, 0)] - rng) <= tol)
        if swt is not None:
            k = min(4, len(sw))
            dist, idx = swt.query(cell, k=k)
            dist, idx = dist.reshape(len(p), k), idx.reshape(len(p), k)
            near = (dist <= 0.5 * np.linalg.norm(delta, axis=1)[:, None]) & \
                (np.abs(sw_rng[idx] - rng[:, None]) <= tol[:, None])
            cont |= near.any(1)
        for axis, vec in ((0, h), (2, u)):
            comp = (delta * vec).sum(1)
            side = np.where(comp >= 0, axis, axis + 1)
            half = np.abs(comp) / 2
            # only the axis this neighbour lies along: horizontal neighbours fill h, vertical ones fill u
            along = np.abs(comp) >= 0.5 * np.linalg.norm(delta, axis=1)
            take = along & valid & cont
            ext[take, side[take]] = np.maximum(ext[take, side[take]], half[take])
            if axis == 2:                              # adjacent-ring distance, continuous or not (FILL_VERTICAL)
                tv = along & valid
                vfill[tv, side[tv] - 2] = np.maximum(vfill[tv, side[tv] - 2], half[tv])
    if P.get('FILL_VERTICAL') and src.get('cat', 'ship') == 'ship':
        fill = vfill.copy()
        fill[:, 1] = np.minimum(fill[:, 1], np.maximum(p[:, 2] - p[:, 2].min(), 0.0))   # not below the waterline proxy
        ext[:, 2:4] = np.where(ext[:, 2:4] > 0, ext[:, 2:4], fill)
    ext = np.where(ext > 0, ext, fp[:, None])
    patch = ((ext[:, 0] - ext[:, 1]) / 2, (ext[:, 0] + ext[:, 1]) / 2, (ext[:, 2] - ext[:, 3]) / 2,
             (ext[:, 2] + ext[:, 3]) / 2)
    src['patch'], src['patch_key'] = patch, pkey
    return patch


def footprint_resample(pS, src, G, P, group_tol=0.5, min_cover=1e-3):
    """Step 4 with the beam footprint: every cell whose beam passes near the moved target gets the Gaussian
    footprint (FWHM = BEAM_DIAM + range x BEAM_DIV_DEG) integrated over the moved source patches; a depth group = the
    patches within group_tol m (along the beam) of an anchor patch, its signal = sum of coverage x source SIGNAL x
    (r0 / r')^SIG_EXP; the return is the group with the largest signal (single strongest return; chosen by
    signal, not by the best-covered patch), its point on the beam centre at its anchor patch's range.
    Returns (S points, ring, col, beam range, signal before dropout, coverage of that group)."""
    from scipy.special import ndtr
    cx, hw, cy, hh = patch_geometry(src, G, P)
    r0 = np.linalg.norm(src['pS'], axis=1)
    rng = np.linalg.norm(pS, axis=1)
    d = pS / rng[:, None]
    h, u = _hu(d)
    cen = pS + cx[:, None] * h + cy[:, None] * u
    ring, col, _, _, _, valid = G.cells(cen)
    if not valid.any():
        z = np.zeros(0, int)
        return np.zeros((0, 3)), z, z, np.zeros(0), np.zeros(0), np.zeros(0)
    dcol = (col + G.shift[ring]) % G.W
    cand = set()
    for dr in (-1, 0, 1):
        rr = np.clip(ring + dr, 0, G.H - 1)
        base = (dcol - G.shift[rr]) % G.W
        for dc in (-2, -1, 0, 1, 2):
            cand.update(zip(rr.tolist(), ((base + dc) % G.W).tolist()))
    cr, cc = np.array(sorted(cand)).T
    o, db = G.beam(cr, cc)
    oS, dS = G.to_sensor(o), db @ G.Rls.T                      # beam origin / direction in S
    hb, ub = _hu(dS)
    v = cen[None, :, :] - oS[:, None, :]                       # (cells, patches, 3)
    along = (v * dS[:, None, :]).sum(2)
    x = (v * hb[:, None, :]).sum(2)
    y = (v * ub[:, None, :]).sum(2)
    sig = (P['BEAM_DIAM'] + np.maximum(along, 0) * np.radians(P['BEAM_DIV_DEG'])) / 2.3548
    w = ((ndtr((x + hw) / sig) - ndtr((x - hw) / sig)) * (ndtr((y + hh) / sig) - ndtr((y - hh) / sig)))
    w[along <= 0] = 0
    s_src = src['sig'][None, :] * (r0[None, :] / np.maximum(along, 1e-3)) ** P['SIG_EXP']
    ws = w * s_src
    ab, cover, s_new = np.zeros(len(cr)), np.zeros(len(cr)), np.zeros(len(cr))
    for i in range(len(cr)):
        j = np.flatnonzero(w[i] > 0)
        if not len(j):
            continue
        o_ = np.argsort(along[i, j])
        a, cw, cs = along[i, j][o_], np.r_[0, np.cumsum(w[i, j][o_])], np.r_[0, np.cumsum(ws[i, j][o_])]
        lo, hi = np.searchsorted(a, a - group_tol, 'left'), np.searchsorted(a, a + group_tol, 'right')
        g = np.argmax(cs[hi] - cs[lo])                         # anchor whose +-group_tol window is strongest
        ab[i], cover[i], s_new[i] = a[g], cw[hi[g]] - cw[lo[g]], cs[hi[g]] - cs[lo[g]]
    keep = cover >= min_cover
    pts = G.to_sensor(o[keep] + ab[keep, None] * db[keep])
    return pts, cr[keep], cc[keep], ab[keep], s_new[keep], cover[keep]


# ------------------------------------------------------------------ step 5

def signal_dropout(sig, r_old, r_new, u, P):
    """New SIGNAL and keep mask (soft threshold, u = uniform variates; common random numbers across T)."""
    s = sig * (r_old / r_new) ** P['SIG_EXP']
    p = 1.0 / (1.0 + np.exp(-(np.log(np.maximum(s, 1e-6)) - np.log(P['T'])) / P['SOFT_W']))
    return s, u < p


# ------------------------------------------------------------------ step 6

def pointtight_raw(cloudS, m, mv):
    """Annotator-style raw label box (S frame, axes of the moved raw box) around the points m; see RAW_S."""
    loc = (cloudS[m, :3] - mv['raw_c']) @ mv['raw_R']
    lo, hi = loc.min(0), loc.max(0)
    e = hi - lo
    k = int(m.sum())
    s = RAW_S * np.linalg.norm(mv['raw_R'] @ ((lo + hi) / 2) + mv['raw_c'])
    if k == 1:
        d = np.array([s, s, s])
    elif k <= 3:
        d = np.r_[e[:2] + 0.7 * s, 0.2 if e[2] < 0.2 else e[2] + s]
    else:
        d = np.maximum(e + 0.02, 0.1)
    return mv['raw_c'] + mv['raw_R'] @ ((lo + hi) / 2), d


def rebox(cloudS, mv, R_dst, cat='ship', raw_box='pointtight'):
    """r1 rule on the destination-frame points inside the raw label box (+ RAW_TOL). raw_box 'inherit': the moved
    dense raw box; 'pointtight': cloudS is the target alone (make_sample / make_control pass only its points), all of
    them are its points (selecting them with the moved dense raw box dropped resampled returns just
    outside it, which then stayed unlabelled in the cloud), the raw box is drawn around them the way annotators drew
    sparse ships (pointtight_raw) and the r1 rule uses that box. Points the r1 rule then leaves out (isolated strays)
    stay in the cloud unlabelled, as in the real r1 labels."""
    if raw_box == 'pointtight':
        m = np.ones(len(cloudS), bool)
    else:
        m = C.in_obox(cloudS, mv['raw_c'], mv['raw_R'], mv['raw_dims'], tol=C.T2.RAW_TOL)
    if not m.any():
        return None, m
    dims = mv['raw_dims']
    if raw_box == 'pointtight':
        c, dims = pointtight_raw(cloudS, m, mv)
        m = C.in_obox(cloudS, c, mv['raw_R'], dims, tol=C.T2.RAW_TOL)
    kA = cloudS[m, :3] @ R_dst.T
    tree = cKDTree(mv['sweepA'][:, :2]) if len(mv['sweepA']) else None
    box, _ = C.r1_rule(kA, tree, mv['e1_yaw'], dims, cat, raw_heading=R_dst @ mv['raw_R'][:, 0])
    return box, m


def target_stats(cloudS, ring, col, box, R_dst, cal, wp):
    """Counted points (FOV crop, ego radius, in the r1 box) and their stats."""
    qA = cloudS[:, :3] @ R_dst.T
    cm = C.fov_mask(cloudS, cal[0], cal[1]) & C.count_mask(qA, box)
    n = int(cm.sum())
    st = dict(n=n, r=float(np.hypot(box[0], box[1])), L=box[3], W=box[4], H=box[5],
              vis=C.visibility(box, cal[0], cal[2]))
    if n:
        z = qA[cm, 2]
        st.update(rings=len(np.unique(ring[cm])), cols=len(np.unique(col[cm])), zspan=float(z.max() - z.min()),
                  sig_med=float(np.median(cloudS[cm, 3])), zlow=float(z.min()),
                  zlow_rel=float(z.min() - plane_z(wp, qA[cm, 0][np.argmin(z)], qA[cm, 1][np.argmin(z)]) - wp['c0']))
    return st, cm


# ------------------------------------------------------------------ scene context (step 7)

class Scene:
    """Destination frame: cloud (S, SIGNAL), cells, boxes, clutter points, calib, water plane."""

    def __init__(self, gid, F, B, G, WP, P):
        self.gid = gid
        self.R = C.rot(F, gid)
        self.seq = F.loc[gid, 'session']
        self.cloud = C.read_cloud(gid)
        self.ring, self.col, _ = G.ring_col(self.cloud)
        self.rng_s = np.linalg.norm(G.to_lidar(self.cloud) - G.beam(self.ring, self.col)[0], axis=1)
        self.cal = C.calib(gid)
        self.boxes = B[B.gid == gid]
        self.wp = WP[self.seq]
        qA = self.cloud[:, :3] @ self.R.T
        non = np.ones(len(qA), bool)
        self.obj_masks = {}
        for r in self.boxes.itertuples():
            c, Rb, d = C.raw_box_pose(r)
            non &= ~C.in_obox(self.cloud, c, Rb, d, tol=P['NONOBJ_TOL'])
            self.obj_masks[r.obj] = C.in_obox(self.cloud, c, Rb, d, tol=C.T2.RAW_TOL)
        hi = qA[:, 2] > plane_z(self.wp, qA[:, 0], qA[:, 1]) + self.wp['c0'] + P['LAND_ZMIN']
        cand = qA[non & hi & (np.hypot(qA[:, 0], qA[:, 1]) > C.V2.EGO_RADIUS)]
        if len(cand) >= P['LAND_MINPTS']:
            cnt = np.array([len(v) for v in cKDTree(cand[:, :2]).query_ball_point(cand[:, :2], P['LAND_EPS'])])
            self.clutter = cand[cnt >= P['LAND_MINPTS']]
        else:
            self.clutter = np.zeros((0, 3))
        self.protect = np.zeros(len(self.cloud), bool)         # points of existing objects: never removed
        for m in self.obj_masks.values():
            self.protect |= m
        l2ca = self.cal[2]
        ax = l2ca[2, :3]                                       # camera optical axis in A
        self.cam_az = float(np.arctan2(ax[1], ax[0]))
        self.n_added = 0

    def add(self, rec):
        """Make a placed copy (make_sample keep_cloud=True on this scene) part of the scene, so further copies see it
        (collision, occlusion, protection)."""
        keep = rec['scene_keep']
        self.cloud = rec['cloud']
        self.ring, self.col = rec['cloud_ring'], rec['cloud_col']
        self.rng_s = np.r_[self.rng_s[keep], rec['tgt']['rng']]
        self.protect = np.r_[self.protect[keep], np.ones(len(rec['tgt']['rng']), bool)]
        self.obj_masks = {k: np.r_[m[keep], np.zeros(len(rec['tgt']['rng']), bool)] for k, m in self.obj_masks.items()}
        row = {c_: v for c_, v in zip(C.BOX, rec['box'])}
        row.update(cat=rec.get('cat', 'ship'), obj=-1 - self.n_added, gid=self.gid)
        self.boxes = pd.concat([self.boxes, pd.DataFrame([row])], ignore_index=True)
        self.n_added += 1


def land_ok(scene, box, P):
    cl = scene.clutter
    if not len(cl):
        return True, 0.0
    d = dist_to_box(cl, box)
    if d.min() < P['LAND_DIST']:
        return False, float(d.min())
    cor = bev_corners(box)
    az = np.arctan2(cor[:, 1], cor[:, 0])
    a0 = np.arctan2(box[1], box[0])
    rel = (az - a0 + np.pi) % (2 * np.pi) - np.pi
    m = np.radians(P['SECTOR_MARGIN_DEG'])
    caz = (np.arctan2(cl[:, 1], cl[:, 0]) - a0 + np.pi) % (2 * np.pi) - np.pi
    insec = (caz >= rel.min() - m) & (caz <= rel.max() + m)
    near = np.hypot(cl[:, 0], cl[:, 1]) < np.hypot(cor[:, 0], cor[:, 1]).min()
    return not (insec & near).any(), float(d.min())


def composite(scene, tgt_pS, tgt_sig, tgt_ring, tgt_col, tgt_rng, foot_cells, mode, src_obj):
    """Scene cloud with the new target: drop scene points in the target's pre-dropout cells that lie behind the
    target (background removal), drop target points whose cell holds a nearer scene point (occlusion); replace mode
    also removes the original's object points. One return per cell: a target point that survives also
    removes the scene points behind it in its cell, also where the pre-dropout cover was < 0.5.
    Returns cloud, ring, col, n_occluded, n_bg_removed, target mask, ..."""
    G_W = 1024
    keep = np.ones(len(scene.cloud), bool)
    if mode == 'replace':
        keep &= ~scene.obj_masks[src_obj]
    skey = scene.ring * G_W + scene.col
    # occlusion: scene points (kept) nearer than the target in the same cell
    near = {}
    for k_, r_ in zip(skey[keep], scene.rng_s[keep]):
        near[k_] = min(near.get(k_, np.inf), r_)
    tkey = tgt_ring * G_W + tgt_col
    occ = np.array([near.get(k_, np.inf) < r_ for k_, r_ in zip(tkey, tgt_rng)], bool)
    # background removal over the pre-dropout footprint
    foot = dict(zip(foot_cells[0], foot_cells[1]))           # cell key -> target range there
    foot.update(zip(tkey[~occ], tgt_rng[~occ]))              # surviving target returns: their cells hold only them
    bg = np.array([k_ in foot and r_ > foot[k_] for k_, r_ in zip(skey, scene.rng_s)], bool) & keep
    keep &= ~bg
    cloud = np.r_[scene.cloud[keep], np.c_[tgt_pS[~occ], tgt_sig[~occ]]]
    ring = np.r_[scene.ring[keep], tgt_ring[~occ]]
    col = np.r_[scene.col[keep], tgt_col[~occ]]
    is_t = np.r_[np.zeros(keep.sum(), bool), np.ones((~occ).sum(), bool)]
    n_prot = int((bg & scene.protect).sum())                 # object points the copy would hide
    return cloud, ring, col, int(occ.sum()), int(bg.sum()), is_t, occ, keep, n_prot


# ------------------------------------------------------------------ one sample

def make_sample(src, draw, seed, G, WP, P, scene=None, mode='copy', keep_cloud=False, key=None, fix=None, target=None):
    """Full pipeline for one (source, draw). scene=None -> target only (no placement; used for calibration).
    The scene may be another frame of the source's sequence (same water plane): the move is done in the gravity-
    aligned frame A, which is sensor-centred in every frame. key: rng key prefix (default [seed, src, draw]).
    fix (paired validation, target only): dict(r, bearing, R, cal) puts the target at that centre range and bearing in
    that frame (no bin draw, no displacement limit, no FOV retry); the sub-column phase stays random.
    target (make_dataset.py cell sampling): dict(r_lo, r_hi, n_lo, n_hi) -> the new range is drawn inside that
    cell's window (draw_target_range) instead of draw_new_range's uniform bins; fail 'unreachable' if it has none.
    The source's class (src['cat'], default ship) sets the r1 rule (ship / buoy margins) and the label category.
    Returns a record dict (with target points) or a record with 'fail' set."""
    key = list(key) if key is not None else [seed, src['src'], draw]
    rg = np.random.default_rng(key + [1])                        # geometry stream
    ru = np.random.default_rng(key + [2])                        # dropout stream
    wp = WP[src['seq']]
    cat = src.get('cat', 'ship')
    rec = dict(src=src['src'], draw=draw, seq=src['seq'], gid=src['gid'], obj=src['obj'], ind=src['ind'], cat=cat,
               n0=src['n'], r0=src['r'], L0=src['L'], W0=src['W'], H0=src['H'], mode=mode if scene else 'target',
               plane=wp['source'])
    nr = draw_new_range(src, rg, P) if target is None else draw_target_range(src, target, rg, P)
    if nr is None:
        rec['fail'] = 'unreachable'
        return rec
    if fix is not None:
        nr = dict(bin_target=-1, n_target=np.nan, r_new=float(fix['r']), capped=False,
                  outward=bool(fix['r'] > src['r']))
    limited = wp['source'] != 'measured' and P['PRIOR_MODE'] == 'limit' and fix is None
    if wp['source'] != 'measured':
        wp = dict(wp, slope_sd_deg=P['PRIOR_SD_DEG'])
    dmax = P['DZ_SD_MAX'] / np.tan(np.radians(wp['slope_sd_deg'])) if limited else np.inf
    nr['limited'] = bool(limited and nr['r_new'] > src['r'] + 0.95 * dmax)
    if limited:    # 0.95: leave room for the sub-column phase / a small bearing change within dmax
        nr['r_new'] = min(nr['r_new'], src['r'] + 0.95 * dmax)
        nr['outward'] = bool(nr['r_new'] >= src['r'] + P['MIN_STEP'])
    rec.update(nr, dmax=float(dmax))
    if not nr['outward']:
        rec['fail'] = 'not_outward'
        return rec
    a0 = np.arctan2(src['r1'][1], src['r1'][0])
    phase = rg.uniform(-0.5, 0.5) * 2 * np.pi / G.W if P['AZ_PHASE'] else 0.0
    eps = np.radians(rg.uniform(-1, 1) * P['ELEV_JITTER_DEG']) if P['ELEV_JITTER_DEG'] else 0.0
    cal = scene.cal if scene is not None else (fix['cal'] if fix is not None else C.calib(src['gid']))
    R_dst = scene.R if scene is not None else (fix['R'] if fix is not None else src['R'])   # destination frame
    if scene is not None:
        assert scene.seq == src['seq'], 'copies stay within the source sequence (water plane, sensor height)'
    cam_az = scene.cam_az if scene is not None else float(np.arctan2(cal[2][2, 1], cal[2][2, 0]))
    tries = P['TRIES'] if (mode == 'copy' and fix is None) else 1
    fail = None
    for k in range(tries):
        if fix is not None:
            dth = (fix['bearing'] - a0 + np.pi) % (2 * np.pi) - np.pi + phase
        elif mode == 'copy':
            bearing = cam_az + rg.uniform(-1, 1) * np.radians(P['FOV_HALF_DEG'])
            dth = (bearing - a0 + np.pi) % (2 * np.pi) - np.pi + phase
        else:
            dth = phase
        Rm, t, minfo = move_matrix(src, nr['r_new'], dth, wp)
        if np.hypot(minfo['dest_x'] - src['r1'][0], minfo['dest_y'] - src['r1'][1]) > dmax + 1e-6:
            fail = 'displacement'
            continue
        if eps:
            J = elev_jitter(a0 + dth, eps)
            Rm, t = J @ Rm, J @ t
        mv = apply_move(src, Rm, t, R_dst)
        if fix is None and C.visibility(mv['r1_rigid'], cal[0], cal[2]) != 2:
            fail = 'fov'
            continue
        if scene is not None:
            others = [np.array([getattr(r, c_) for c_ in C.BOX]) for r in scene.boxes.itertuples()
                      if not (mode == 'replace' and r.obj == src['obj'])]
            if any(bev_overlap(mv['r1_rigid'], o, P['COLLIDE_MARGIN']) for o in others):
                fail = 'collision'
                continue
            ok, dland = land_ok(scene, mv['r1_rigid'], P)
            if not ok:
                fail = 'land'
                continue
        # step 4
        if P['FOOTPRINT']:
            snapped, ring, col, rng_beam, s_pre, cover = footprint_resample(mv['pS'], src, G, P)
            ki = np.arange(len(snapped))
            fpm = cover >= 0.5                       # cells the target dominates: background behind it is hidden
        else:
            ki, snapped, ring, col = resample(mv['pS'], G)
            r_old = np.linalg.norm(src['pS'][ki], axis=1)
            r_new = np.linalg.norm(snapped, axis=1)
            rng_beam = np.linalg.norm(G.to_lidar(snapped) - G.beam(ring, col)[0], axis=1)
            s_pre = src['sig'][ki] * (r_old / r_new) ** P['SIG_EXP']
            fpm = np.ones(len(ki), bool)
        # step 5
        u = ru.uniform(size=len(ki))
        if P['SIGNAL_MODEL']:
            s_new, kp = signal_dropout(s_pre, 1.0, 1.0, u, P)
        else:     # geometry only: a cell returns when the target covers >= COVER_MIN of its beam footprint
            s_new, kp = s_pre, (cover >= P['COVER_MIN']) if P['FOOTPRINT'] else np.ones(len(ki), bool)
        tgt = dict(pS=snapped[kp], sig=np.maximum(np.round(s_new[kp]), 1.0), ring=ring[kp], col=col[kp],
                   rng=rng_beam[kp])
        if scene is None:
            cloud = np.c_[tgt['pS'], tgt['sig']]
            cring, ccol = tgt['ring'], tgt['col']
        else:
            # step 7: occlusion / background removal (a new bearing is tried when the target is mostly hidden)
            foot = ((ring * G.W + col)[fpm], rng_beam[fpm])
            cloud, cring, ccol, n_occ, n_bg, is_t, occ, skeep, n_prot = composite(
                scene, tgt['pS'], tgt['sig'], tgt['ring'], tgt['col'], tgt['rng'], foot, mode, src['obj'])
            if n_occ > P['MAX_OCCLUDED'] * max(len(tgt['pS']), 1):
                fail = 'occluded'
                continue
            if n_prot:                       # would hide points of an existing object (originals stay untouched)
                fail = 'hides_object'
                continue
            rec.update(n_occluded=n_occ, n_bg_removed=n_bg)
            for k_ in tgt:
                tgt[k_] = tgt[k_][~occ]
        # step 6 inside the bearing loop: the label box is fitted on the target's own points only (the
        # scene's points are counted afterwards, target_stats), and the final box gets the collision / land tests
        # again (it is not contained in the rigid box: r1 rule widening, snapping); a failure tries a new bearing
        box, om = (rebox(np.c_[tgt['pS'], tgt['sig']], mv, R_dst, cat=cat, raw_box=P['RAW_BOX']) if len(tgt['pS'])
                   else (None, None))
        if box is None:
            fail = 'empty'
            break
        if scene is not None:
            if any(bev_overlap(box, o, P['COLLIDE_MARGIN']) for o in others):
                fail = 'collision_final'
                continue
            if not land_ok(scene, box, P)[0]:
                fail = 'land_final'
                continue
        fail = None
        break
    if fail and fail != 'empty':
        rec['fail'] = fail
        return rec
    rec.update(minfo, dtheta=float(dth), tries=k + 1, phase_col=float(phase / (2 * np.pi / G.W)),
               n_cells=len(ki), n_after_dropout=int(kp.sum()))
    if fail:
        rec['fail'] = fail
        return rec
    st, cm = target_stats(cloud, cring, ccol, box, R_dst, cal, wp)
    rec.update(st)
    if scene is not None:
        rec['dst_gid'] = scene.gid
    if st['vis'] != 2 and fix is None:
        rec['fail'] = 'fov_final'
        return rec
    rec['n_obj'] = int(om.sum())
    rec['box'] = box
    rec['rigid'] = mv['r1_rigid']
    rec['tgt'] = tgt
    if rec['n'] == 0:
        rec['fail'] = 'empty'
    if keep_cloud:
        rec['cloud'], rec['cloud_ring'], rec['cloud_col'], rec['counted'] = cloud, cring, ccol, cm
        if scene is not None:
            rec['scene_keep'] = skeep
    return rec


def frame_output(rec, scene):
    """Whole augmented frame from a make_sample(..., keep_cloud=True) record (step 7 output, either export can use it):
    points in S (x, y z, raw SIGNAL) and A (x, y, z, raw SIGNAL), their (ring, col), and the frame's r1 boxes (A,
    bottom-centred x y zb dx dy dz yaw) with categories: the scene's boxes (replace mode: without the original) plus
    the new ship last. No FOV crop / intensity scaling here; the exporter applies the dataset's own input rules."""
    keep = [r for r in scene.boxes.itertuples() if not (rec['mode'] == 'replace' and r.obj == rec['obj'])]
    boxes = np.array([[getattr(r, c_) for c_ in C.BOX] for r in keep] + [list(rec['box'])], float).reshape(-1, 7)
    cats = [r.cat for r in keep] + [rec.get('cat', 'ship')]
    pA = np.c_[rec['cloud'][:, :3] @ scene.R.T, rec['cloud'][:, 3]]
    return dict(gid=scene.gid, seq=scene.seq, R=scene.R, pS=rec['cloud'], pA=pA, ring=rec['cloud_ring'],
                col=rec['cloud_col'], boxes=boxes, cats=cats, new_index=len(cats) - 1, mode=rec['mode'],
                src=rec['src'], draw=rec['draw'])


def object_output(rec, scene):
    """Standalone object sample (GT-paste style): A-frame points (x, y, z, raw SIGNAL) of the augmented frame that fall
    inside the new r1 box (all of them, not FOV-cropped), the box, and the counted points n (FOV crop, as the infos)."""
    pA = np.c_[rec['cloud'][:, :3] @ scene.R.T, rec['cloud'][:, 3]]
    b = rec['box']
    m = C.V2.points_in_box_mask(pA[:, :3].astype(np.float32), [b[0], b[1], b[2] + b[5] / 2], b[3:6], b[6])
    return dict(gid=scene.gid, seq=scene.seq, cat=rec.get('cat', 'ship'), box=np.asarray(b, float), pA=pA[m],
                ring=rec['cloud_ring'][m], col=rec['cloud_col'][m], n=rec['n'], r=rec['r'],
                src=rec['src'], draw=rec['draw'], ind=rec['ind'])


def make_control(src, n_keep, seed, draw, G, WP, raw_box='pointtight'):
    """In-place random dropout of the source's object points to exactly n_keep counted points (FOV crop,
    rebox and counting can lose points): the first k points of one random permutation, k = n_keep, n_keep + 1, ...
    until the count equals n_keep; 'unmatched' if it jumps past n_keep or the points run out. r1 rule, same counting."""
    rr = np.random.default_rng([seed, src['src'], draw, 3])
    wp = WP[src['seq']]
    perm = rr.permutation(len(src['pS']))
    mv = dict(raw_c=src['raw']['c'], raw_R=C.rz(src['raw']['yaw']), raw_dims=src['raw']['dims'],
              sweepA=src['sweepA'], e1_yaw=src['e1'][6])
    cal = C.calib(src['gid'])
    rec = dict(src=src['src'], draw=draw, seq=src['seq'], gid=src['gid'], obj=src['obj'], ind=src['ind'],
               n0=src['n'], r0=src['r'], mode='control', n_keep=n_keep)
    for k in range(min(n_keep, len(perm)), len(perm) + 1):
        sel = np.sort(perm[:k])
        cloud = np.c_[src['pS'][sel], src['sig'][sel]]
        box, om = rebox(cloud, mv, src['R'], raw_box=raw_box)
        if box is None:
            continue
        st, _ = target_stats(cloud, src['ring'][sel], src['col'][sel], box, src['R'], cal, wp)
        if st['n'] >= n_keep:
            break
    else:
        rec['fail'] = 'unmatched' if len(perm) else 'empty'
        return rec
    rec.update(st, box=box, tgt=dict(pS=src['pS'][sel], sig=src['sig'][sel]), k_drawn=k)
    if rec['n'] != n_keep:
        rec['fail'] = 'unmatched'
    elif rec['n'] == 0:
        rec['fail'] = 'empty'
    return rec


# ------------------------------------------------------------------ IO

def load_bank():
    return pickle.load(open(osp.join(C.OUT, 'bank.pkl'), 'rb'))['bank']


def load_bank_buoy():
    """Buoy sources (build_bank.py), each with cat = 'buoy'."""
    return pickle.load(open(osp.join(C.OUT, 'bank.pkl'), 'rb'))['bank_buoy']


def load_planes():
    wp = pd.read_csv(osp.join(C.OUT, 'water_planes.csv'))
    out = {}
    for r in wp.itertuples():
        out[r.seq] = dict(a=r.a, b=r.b, c0=r.c0, slope_sd_deg=r.slope_sd_deg, source=r.source)
    return out


def load_T():
    """(T, soft width) from the lower edge of real SIGNAL (signal_floor.py)."""
    d = json.load(open(osp.join(C.OUT, 'threshold.json')))
    return d['T'], d['soft_w']


def set_threshold(P):
    T, w = load_T()
    if P['T'] is None:
        P['T'] = T
    if P['SOFT_W'] is None:
        P['SOFT_W'] = w
    return P



def to_frame(recs):
    drop = ('box', 'rigid', 'tgt', 'cloud', 'cloud_ring', 'cloud_col', 'counted')
    rows = []
    for r in recs:
        d = {k: v for k, v in r.items() if k not in drop}
        if 'box' in r:
            d.update({'box_' + k: float(v) for k, v in zip(C.BOX, r['box'])})
        rows.append(d)
    df = pd.DataFrame(rows)
    if 'fail' not in df:
        df['fail'] = np.nan
    return df


def run(mode, draws, seed, P, out_tag=None, sources=None, sampling='individual'):
    """sampling 'individual': len(bank) x draws samples, each = an individual drawn uniformly (approximate
    track ids), then one of its source boxes uniformly; 'source': every bank source x draws (first version)."""
    G = C.OusterGrid()
    F = C.frames()
    B = C.r1_boxes()
    B = B[B.part == 'train']
    WP = load_planes()
    bank = load_bank()
    if sources is not None:
        bank = [s for s in bank if s['src'] in set(sources)]
    if sampling == 'individual':
        by_ind = {}
        for s in bank:
            by_ind.setdefault(s['ind'], []).append(s)
        inds = sorted(by_ind)
        jobs = []
        for i in range(len(bank) * draws):
            ri = np.random.default_rng([seed, 7, i])
            pool = by_ind[inds[int(ri.integers(len(inds)))]]
            jobs.append((pool[int(ri.integers(len(pool)))], i))
    else:
        jobs = [(s, d) for s in bank for d in range(draws)]
    recs, ctrl = [], []
    scenes = {}
    for s, d in sorted(jobs, key=lambda j: (j[0]['gid'], j[1])):
        if s['gid'] not in scenes:
            scenes.clear()
            scenes[s['gid']] = Scene(s['gid'], F, B, G, WP, P)
        r = make_sample(s, d, seed, G, WP, P, scene=scenes[s['gid']], mode=mode)
        recs.append(r)
        if not r.get('fail'):
            ctrl.append(make_control(s, r['n'], seed, d, G, WP, P['RAW_BOX']))
    tag = out_tag or mode
    pickle.dump(dict(recs=recs, ctrl=ctrl, params=P, seed=seed, draws=draws, sampling=sampling),
                open(osp.join(C.OUT, 'samples_%s.pkl' % tag), 'wb'))
    df = to_frame(recs)
    df.to_csv(osp.join(C.OUT, 'samples_%s.csv' % tag), index=False)
    to_frame(ctrl).to_csv(osp.join(C.OUT, 'control_%s.csv' % tag), index=False)
    return df


def parse_override(kv):
    """'PARAM=value' -> (PARAM, typed value). Unknown names and unparsable values are errors; bools take true/false
    only (bool('False') was True); None / tuple defaults take JSON."""
    k, sep, v = kv.partition('=')
    if not sep or k not in PARAMS:
        raise SystemExit('unknown override %r (known: %s)' % (kv, ', '.join(PARAMS)))
    d = PARAMS[k]
    if isinstance(d, bool):
        if v.lower() not in ('true', 'false'):
            raise SystemExit('%s takes true / false, got %r' % (k, v))
        return k, v.lower() == 'true'
    if d is None or isinstance(d, tuple):
        return k, json.loads(v)
    try:
        return k, type(d)(v)
    except ValueError:
        raise SystemExit('%s: cannot parse %r as %s' % (k, v, type(d).__name__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('copy', 'replace'), default='copy')
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--sampling', choices=('individual', 'source'), default='individual')
    ap.add_argument('--set', nargs='*', default=[], help='PARAM=value overrides, e.g. R_MAX=90 SOFT_W=0.3')
    a = ap.parse_args()
    P = dict(PARAMS)
    for kv in a.set:
        P.update([parse_override(kv)])
    set_threshold(P)
    df = run(a.mode, a.draws, a.seed, P, a.tag, sampling=a.sampling)
    print(df.fail.fillna('ok').value_counts().to_string())
    ok = df[df.fail.isna()]
    print(ok.groupby(ok.n.map(C.pt_bin)).agg(samples=('src', 'size'), sources=('src', 'nunique'),
                                             individuals=('ind', 'nunique'), r=('r', 'median')).to_string())


if __name__ == '__main__':
    main()
