"""Shared pieces for the sparse augmentation.

Frames: S = os_sensor (release clouds, raw labels), A = gravity-aligned (q = R p, R from frames.csv; r1 boxes).
Everything here is read-only on the existing data; the r1 box rule and the FOV / visibility / point-count rules are
imported from the files that built r1 (copied unchanged into ext/), not rewritten:
  ext/tight_t2.py                          tight(), far_widen(), isolated(), MARGIN*, RAW_TOL, FAR_FRAC
  ext/seepersea_build_infos_aligned.py     crop_fov() (velodyne_reduced crop)
  ext/seepersea_build_infos_v2.py          read_calib, box_corners, project_box, points_in_box_mask, EGO_RADIUS
"""
import glob
import json
import os
import os.path as osp
import pickle
import sys

import warnings

import numpy as np
import pandas as pd

# macOS Accelerate numpy raises spurious 'encountered in matmul' warnings on finite float64 input
warnings.filterwarnings('ignore', message='.*encountered in matmul')

# Data root: set SEEPERSEA_ROOT to the folder that holds data_r1/ and dataset_audit/ (layout in the README).
DATA_ROOT = os.environ.get('SEEPERSEA_ROOT')
assert DATA_ROOT, 'set SEEPERSEA_ROOT to the data root (see README.md)'
PKG = osp.dirname(osp.abspath(__file__))
HERE = osp.join(PKG, '..')
OUT = osp.join(HERE, 'work')                # bank.pkl, water_planes.csv, threshold.json, ... (SAUG_OUT overrides)
# Optional labelled subsets: SAUG_TRAIN_LIST = a gid list file restricts the
# labelled train frames (split_ids('train'), infos_train(), r1_boxes() part) to that subset; SAUG_OUT redirects the
# label-derived outputs (bank.pkl, water_planes.csv, real_ships_train.csv, ...) to a per-subset folder. Unset = as before.
TRAIN_LIST = os.environ.get('SAUG_TRAIN_LIST') or None
OUT = os.environ.get('SAUG_OUT') or OUT
FIG = OUT
R1 = osp.join(DATA_ROOT, 'data_r1/SeePerSea_aligned_r1')
REL = osp.join(DATA_ROOT, 'dataset_audit/release_labels')
AL = osp.join(REL, 'aligned')
RUNS = osp.join(AL, 'runs')
SPLIT = osp.join(AL, 'splits/fixed_s2_240')
POINTS = osp.join(REL, 'points')            # raw release clouds: os_sensor xyz + raw integer SIGNAL (checked)
META = osp.join(PKG, 'ouster_metadata_1024x10.json')   # OS1-64 1024x10 beam table
INFOS_TRAIN = osp.join(R1, 'mmdet3d/seepersea_aligned_r1_infos_train.pkl')
RC = ['r00', 'r01', 'r02', 'r10', 'r11', 'r12', 'r20', 'r21', 'r22']
BOX = ['x', 'y', 'zb', 'dx', 'dy', 'dz', 'yaw']
IMG_W, IMG_H = 640, 480
FAR_CLIP = 100.0                            # training input crop (mmdet3d settings.json far_clip)

_argv = sys.argv
sys.argv = sys.argv[:1]                     # tight_t2 reads sys.argv at import
sys.path.insert(0, osp.join(PKG, 'ext'))
import tight_t2 as T2                       # noqa: E402
sys.argv = _argv
import seepersea_build_infos_v2 as V2       # noqa: E402
import seepersea_build_infos_aligned as V2A  # noqa: E402

PT_BINS_SHIP = (('pts 1-5', 1, 5), ('pts 6-10', 6, 10), ('pts 11-20', 11, 20), ('pts 21+', 21, 10 ** 9))
# the ship point bins of the result tables
R_BANDS = ((0, 20), (20, 40), (40, 60), (60, 80), (80, 100))


def pt_bin(n):
    for name, lo, hi in PT_BINS_SHIP:
        if lo <= n <= hi:
            return name
    return 'pts 0'


def r_band(r):
    for lo, hi in R_BANDS:
        if lo <= r < hi:
            return '%d-%d m' % (lo, hi)
    return '100+ m'


# ------------------------------------------------------------------ data

def frames():
    f = pd.read_csv(osp.join(R1, 'frames.csv')).set_index('global_id')
    return f


def rot(F, gid):
    return F.loc[gid, RC].values.astype(float).reshape(3, 3)


def split_ids(part):
    ids = [int(x) for x in open(osp.join(SPLIT, part + '.txt')).read().split()]
    if part == 'train' and TRAIN_LIST:            # labelled subset of the train split
        sub = [int(x) for x in open(TRAIN_LIST).read().split()]
        assert set(sub) <= set(ids), 'SAUG_TRAIN_LIST has non-train gids'
        return sorted(sub)
    return ids


def r1_boxes():
    """All r1 GT boxes (runs/r1_<seq>/boxes_aligned.csv) with part = fixed_s2_240 train / test."""
    b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(osp.join(RUNS, 'r1_*/boxes_aligned.csv')))],
                  ignore_index=True)
    tr = set(split_ids('train'))
    te = set(split_ids('test'))
    # train frames outside SAUG_TRAIN_LIST are 'unlab' (never 'test'); without the env var none are
    b['part'] = np.where(b.gid.isin(tr), 'train', np.where(b.gid.isin(te), 'test', 'unlab'))
    return b.sort_values(['gid', 'obj']).reset_index(drop=True)


def infos_train():
    """gid -> list of infos instances (r1 train infos; instance order = label_aligned order = obj)."""
    d = pickle.load(open(INFOS_TRAIN, 'rb'))
    keep = set(split_ids('train'))                # = all train frames unless SAUG_TRAIN_LIST
    return {x['sample_idx']: x for x in d['data_list'] if x['sample_idx'] in keep}


def read_cloud(gid):
    """Raw release cloud (S frame), float64 (N, 4): x, y, z, SIGNAL (integer photon count)."""
    p = np.fromfile(osp.join(POINTS, '%06d.bin' % gid), np.float32).reshape(-1, 4).astype(float)
    return p[np.isfinite(p).all(1) & (np.abs(p[:, :3]) < 300).all(1)]


def sweeps(seq, gid):
    """Neighbour-sweep points (A frame, +-0.5 s, j14 points_dump; non-keyframe only) as used by tight_t2."""
    dp = osp.join(RUNS, 'j14_%s/points_dump/%06d.npz' % (seq, gid))
    if not osp.exists(dp):
        return np.zeros((0, 3))
    d = np.load(dp)
    return d['pts'][~d['kf']].astype(float)


def calib(gid):
    """(P2, lidar2cam raw S frame, lidar2cam aligned A frame)."""
    p2, l2c = V2.read_calib(osp.join(R1, 'calib', '%06d.txt' % gid))
    _, l2ca = V2.read_calib(osp.join(R1, 'calib_aligned', '%06d.txt' % gid))
    return p2, l2c, l2ca


def fov_mask(pS, p2, l2c):
    """velodyne_reduced crop (V2A.crop_fov) as a mask over S-frame points."""
    cam = pS[:, :3] @ l2c[:3, :3].T + l2c[:3, 3]
    depth = cam[:, 2]
    keep = (depth >= V2A.NEAR_CLIP) & (depth <= FAR_CLIP)
    pix = cam[keep] @ p2[:3, :3].T + p2[:3, 3]
    u, v = pix[:, 0] / pix[:, 2], pix[:, 1] / pix[:, 2]
    keep[keep] = (u >= 0) & (u <= IMG_W) & (v >= 0) & (v <= IMG_H)
    return keep


def visibility(box, p2, l2ca):
    """cam_visibility (0 outside / 1 partial / 2 fully) of an A-frame bottom-centred box, as the r1 infos."""
    x, y, zb, dx, dy, dz, yaw = box
    st, _ = V2.project_box(V2.box_corners([x, y, zb + dz / 2], [dx, dy, dz], yaw), p2, l2ca, IMG_W, IMG_H)
    return V2.VISIBILITY[st]


def count_mask(qA, box):
    """Points counted as num_lidar_pts: A-frame FOV-crop points beyond the ego radius inside the r1 box."""
    x, y, zb, dx, dy, dz, yaw = box
    far = np.hypot(qA[:, 0], qA[:, 1]) >= V2.EGO_RADIUS
    return far & V2.points_in_box_mask(qA.astype(np.float32), [x, y, zb + dz / 2], [dx, dy, dz], yaw)


# ------------------------------------------------------------------ boxes

def rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def in_obox(p, centre, Rb, dims, tol=0.0):
    """Points inside an oriented box (centre, rotation Rb box->frame, full dims), tolerance in metres."""
    loc = (p[:, :3] - centre) @ Rb
    return (np.abs(loc) <= np.asarray(dims) / 2 + tol).all(1)


def raw_box_pose(r):
    """Raw label box in S: centre, rotation, dims (rel_* columns; yaw about the S z axis)."""
    return np.array([r.rel_x, r.rel_y, r.rel_zc]), rz(r.rel_yaw), np.array([r.rel_dx, r.rel_dy, r.rel_dz])


def r1_rule(kA, sweep_tree, e1_yaw, raw_dims, cat='ship', raw_heading=None):
    """Rule v1 (tight_t2 main loop + make_r1_gt convention) on object points kA (A frame, >= 1 point).
    Buoys (was missing, buoy copies came out 0.06 m wide): xy sides at least the raw label's sides, as
    tight_t2; raw_heading = the raw box's x axis in A (rotated raw label heading) decides which raw side
    goes with which t2 side, exactly as tight_t2's dd test.
    Returns the r1 box (x, y, zb, dx, dy, dz, yaw) with dx >= dy, yaw in [-pi, pi), and the stray mask."""
    mg = T2.MARGIN_BUOY if cat == 'buoy' else T2.MARGIN
    iso = T2.isolated(kA, sweep_tree)
    if iso.all():
        iso[:] = False
    t2 = T2.tight(kA[~iso], e1_yaw, margin=mg, pts_z=kA)
    lo, hi = kA[:, 2].min(), kA[:, 2].max()
    dz = max(raw_dims[2], hi - lo + 2 * mg)
    t2 = t2[:2] + ((lo + hi) / 2 - dz / 2,) + t2[3:5] + (dz, t2[6])
    if cat == 'buoy':
        assert raw_heading is not None, 'buoys need the raw heading (tight_t2: sides >= the raw label sides)'
        dd = abs((np.arctan2(raw_heading[1], raw_heading[0]) - e1_yaw + np.pi / 2) % np.pi - np.pi / 2)
        rx, ry = (raw_dims[0], raw_dims[1]) if dd < np.pi / 4 else (raw_dims[1], raw_dims[0])
        t2 = t2[:3] + (max(t2[3], rx), max(t2[4], ry)) + t2[5:]
    b = list(T2.far_widen(t2, T2.FAR_FRAC * max(raw_dims[0], raw_dims[1]))[0]) if cat == 'ship' else list(t2)
    if b[3] < b[4]:
        b[3], b[4] = b[4], b[3]
        b[6] += np.pi / 2
    b[6] = (b[6] + np.pi) % (2 * np.pi) - np.pi
    return np.array(b), iso


# ------------------------------------------------------------------ Ouster beam grid

class OusterGrid:
    """OS-1-64-U02 1024x10 beam table (metadata JSON). Cells (ring, col): ring 0 = top beam (+20.91 deg),
    col = measurement id, encoder angle te = 2 pi (1 - col / 1024). Beam direction in the lidar frame
    (ouster_client XYZ LUT): origin n (cos te, sin te, 0), unit d = (cos(te + ta) cos phi, sin(te + ta) cos phi,
    sin phi), ta = -beam_azimuth, phi = beam_altitude; sensor frame = lidar_to_sensor_transform (180 deg yaw,
    +36.18 mm). Release clouds sit exactly on this grid (column residual < 2e-5, elevation < 5e-4 deg)."""

    def __init__(self, path=META):
        m = json.load(open(path))
        self.alt = np.radians(np.array(m['beam_altitude_angles']))
        self.taz = -np.radians(np.array(m['beam_azimuth_angles']))
        self.n = m['lidar_origin_to_beam_origin_mm'] / 1000.0
        T = np.array(m['lidar_to_sensor_transform'], float).reshape(4, 4)
        self.Rls, self.tls = T[:3, :3], T[:3, 3] / 1000.0
        self.W = m['data_format']['columns_per_frame']
        self.H = len(self.alt)
        self.shift = np.array(m['data_format']['pixel_shift_by_row'])   # destagger: same azimuth across rings
        a = self.alt                              # ring boundaries at mid-elevations
        self.edges = np.r_[a[0] + (a[0] - a[1]) / 2, (a[:-1] + a[1:]) / 2, a[-1] - (a[-2] - a[-1]) / 2]

    def to_lidar(self, pS):
        return (pS[:, :3] - self.tls) @ self.Rls

    def to_sensor(self, pL):
        return pL @ self.Rls.T + self.tls

    def cells(self, pS):
        """Continuous and nearest (ring, col) of S-frame points; valid = inside the vertical fan."""
        q = self.to_lidar(pS)
        rho = np.hypot(q[:, 0], q[:, 1])
        phi = np.arctan2(q[:, 2], rho - self.n)
        ring = np.searchsorted(-self.edges, -phi) - 1          # edges descending
        valid = (ring >= 0) & (ring < self.H)
        ring = np.clip(ring, 0, self.H - 1)
        ta = self.taz[ring]
        te = np.arctan2(q[:, 1], q[:, 0]) - ta
        for _ in range(4):                                     # beam origin depends on te
            te = np.arctan2(q[:, 1] - self.n * np.sin(te), q[:, 0] - self.n * np.cos(te)) - ta
        colf = np.mod((1 - te / (2 * np.pi)) * self.W, self.W)
        col = np.round(colf).astype(int) % self.W
        dcol = (colf - np.round(colf) + self.W / 2) % self.W - self.W / 2
        return ring, col, colf, phi, dcol, valid

    def beam(self, ring, col):
        """Beam origin and unit direction (lidar frame) of cells."""
        te = 2 * np.pi * (1 - col / self.W)
        phi, ta = self.alt[ring], self.taz[ring]
        o = np.c_[self.n * np.cos(te), self.n * np.sin(te), np.zeros(len(te))]
        d = np.c_[np.cos(te + ta) * np.cos(phi), np.sin(te + ta) * np.cos(phi), np.sin(phi)]
        return o, d

    def snap(self, pS, ring, col):
        """Put each point on its cell's beam centre at the same distance from the beam origin. Returns S-frame
        points and that distance (Ouster range minus n)."""
        o, d = self.beam(ring, col)
        q = self.to_lidar(pS)
        rng = np.linalg.norm(q - o, axis=1)
        return self.to_sensor(o + rng[:, None] * d), rng

    def ring_col(self, pS):
        r, c, _, _, _, v = self.cells(pS)
        return r, c, v


def save_json(obj, path):
    json.dump(obj, open(path, 'w'), indent=1, default=float)
