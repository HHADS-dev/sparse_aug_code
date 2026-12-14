#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""Build MMDet3D infos for SeePerSea_aligned (gravity-aligned GT).

Input is the self-contained ``SeePerSea_aligned`` tree (``--root``): the 4721
release frames with boxes, ``points/`` (raw sensor frame), ``image/``,
``calib/`` (raw LiDAR -> camera), ``calib_aligned/`` (aligned -> camera),
``label_aligned/`` (``cat x y z_bottom dx dy dz yaw``, aligned frame),
``frames.csv`` (per-frame R, row-major) and ``ImageSets/{train,test}.txt``.

Per frame, the cloud is cropped to the camera FOV exactly like
``velodyne_reduced`` (``box_np_ops.remove_outside_points`` with the raw calib:
camera depth in [0.001, ``--far-clip``] m, projection inside the image),
intensity ``min(i, 255) / 255`` (as ``velodyne_fov_i255``), then rotated into
the aligned frame, ``p @ R.T``: the frame the GT was built in (R_offline).

Each instance is the ``label_aligned`` box as-is (bottom-centred, already the
MMDet3D LiDAR convention), with the 2D box and ``cam_visibility`` from
``seepersea_build_infos_v2.project_box`` through ``calib_aligned`` and
``num_lidar_pts`` counted in the saved cloud beyond the ego radius. The other
keys are the v2 constants (``difficulty`` 0, ``alpha`` -10, ...), so the v2
dataset, metrics and ``seepersea_build_gt_database_v2.py`` read these files
unchanged.

Output (``--root``/``--out``, must be new): ``points_fov_i255_aligned/``,
``seepersea_aligned_infos_{train,test}.pkl``, ``frames.csv``,
``settings.json``. Paths in the infos are relative to that directory (images
as ``../image/<gid>.png``), so a config uses it as ``data_root``.

Only numpy and pandas: runs on a CPU node without the mmdet3d stack.

Usage::

    python projects/SeePerSea/tools/seepersea_build_infos_aligned.py \\
        --root /projects/mingijeong_robot/SeePerSea_aligned --out mmdet3d \\
        --check-reduced data/seepersea/{training,testing}/velodyne_reduced
    python projects/SeePerSea/tools/seepersea_build_gt_database_v2.py \\
        --data-root /projects/mingijeong_robot/SeePerSea_aligned/mmdet3d \\
        --info seepersea_aligned_infos_train.pkl --prefix seepersea_aligned
"""

import argparse
import json
import os
import os.path as osp
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import seepersea_build_infos_v2 as v2b  # noqa: E402

SPLITS = ('train', 'test')
NEAR_CLIP = 0.001  # box_np_ops.get_frustum defaults
POINTS_DIR = 'points_fov_i255_aligned'


def read_label(path):
    """``[(cat, (7,) box)]`` from one ``label_aligned`` file."""
    out = []
    with open(path) as handle:
        for line in handle:
            parts = line.split()
            if parts:
                out.append((parts[0], np.array(parts[1:8], dtype=np.float64)))
    return out


def crop_fov(points, p2, lidar2cam, img_w, img_h, far_clip):
    """The ``velodyne_reduced`` crop: inside the image frustum, raw frame."""
    cam = points[:, :3].astype(np.float64) @ lidar2cam[:3, :3].T \
        + lidar2cam[:3, 3]
    depth = cam[:, 2]
    keep = (depth >= NEAR_CLIP) & (depth <= far_clip)
    pix = cam[keep] @ p2[:3, :3].T + p2[:3, 3]
    u, v = pix[:, 0] / pix[:, 2], pix[:, 1] / pix[:, 2]
    keep[keep] = (u >= 0) & (u <= img_w) & (v >= 0) & (v <= img_h)
    return points[keep]


def frame_job(job):
    root, out, gid, rot = job['root'], job['out'], job['gid'], job['R']
    stem = '%06d' % gid
    pts = v2b.read_points(osp.join(root, 'points', stem + '.bin'))
    img_w, img_h = v2b.read_png_size(osp.join(root, 'image', stem + '.png'))
    p2, l2c_raw = v2b.read_calib(osp.join(root, 'calib', stem + '.txt'))
    p2a, l2c = v2b.read_calib(osp.join(root, 'calib_aligned', stem + '.txt'))
    assert np.allclose(p2, p2a)
    # the aligned calib is the raw one reached from the rotated frame
    assert np.allclose(l2c[:3, :3], l2c_raw[:3, :3] @ rot.T, atol=1e-9), gid

    fov = crop_fov(pts, p2, l2c_raw, img_w, img_h, job['far_clip'])
    fov = fov.astype(np.float32)
    fov[:, 3] = np.minimum(fov[:, 3], 255.0) / 255.0
    fov[:, :3] = (fov[:, :3].astype(np.float64) @ rot.T).astype(np.float32)
    fov.tofile(osp.join(out, POINTS_DIR, stem + '.bin'))

    check = {}
    found = [d for d in job['reduced'] or []
             if osp.exists(osp.join(d, stem + '.bin'))]
    if found:
        red = v2b.read_points(osp.join(found[0], stem + '.bin'))
        same_n = len(red) == len(fov)
        check = dict(n_reduced=len(red), same_n=same_n)
        if same_n and len(fov):
            # compare in the raw frame: undo the rotation
            raw = fov[:, :3].astype(np.float64) @ rot
            check['max_dxyz'] = float(np.abs(raw - red[:, :3]).max())

    counted = fov[np.hypot(fov[:, 0], fov[:, 1]) >= v2b.EGO_RADIUS]
    instances = []
    for obj, (cat, box) in enumerate(read_label(
            osp.join(root, 'label_aligned', stem + '.txt'))):
        name = v2b.CATEGORY_TO_CLASS[cat]
        centre = [box[0], box[1], box[2] + box[5] / 2]
        state, bbox = v2b.project_box(
            v2b.box_corners(centre, box[3:6], box[6]), p2, l2c, img_w, img_h)
        instances.append(
            dict(
                bbox_3d=[float(v) for v in box],
                bbox_label_3d=v2b.CLASS_TO_LABEL[name],
                bbox_label=v2b.CLASS_TO_LABEL[name],
                num_lidar_pts=v2b.count_points_in_box(counted, centre,
                                                      box[3:6], box[6]),
                cam_visibility=v2b.VISIBILITY[state],
                in_camera_fov=state != 'outside',
                bbox=bbox,
                category=cat,
                ann_id=obj,
                difficulty=0,
                truncated=0.0,
                occluded=0,
                alpha=-10.0,
                score=0.0))
    info = dict(
        sample_idx=gid,
        lidar_points=dict(
            lidar_path='%s/%s.bin' % (POINTS_DIR, stem), num_pts_feats=4),
        images=dict(CAM_FRONT=dict(
            img_path='../image/%s.png' % stem,
            height=img_h,
            width=img_w,
            # 3x3: see seepersea_build_infos_v2 (BEVLoadMultiViewImageFromFiles)
            cam2img=p2[:3, :3].tolist(),
            lidar2cam=l2c.tolist())),
        instances=instances,
        site=job['site'],
        sequence=job['session'],
        seq_index=job['seq_index'],
        num_points=int(len(fov)),
        gravity=dict(R=rot.tolist(), tilt=job['tilt']))
    row = dict(gid=gid, split=job['split'], session=job['session'],
               n_raw=len(pts), n_fov=len(fov), n_boxes=len(instances),
               n_outside=sum(i['cam_visibility'] == 0 for i in instances),
               n_empty=sum(i['num_lidar_pts'] == 0 for i in instances),
               **check)
    return info, row


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--root', required=True, help='SeePerSea_aligned')
    p.add_argument('--out', default='mmdet3d',
                   help='output dir, relative to --root; must be new')
    p.add_argument('--far-clip', type=float, default=100.0,
                   help='camera depth limit, m (velodyne_reduced: 100)')
    p.add_argument('--check-reduced', nargs='+', default=None,
                   help='velodyne_reduced dir(s): compare the crop frame by '
                   'frame where a file exists')
    p.add_argument('--only', type=int, default=0,
                   help='first N frames per split (testing)')
    p.add_argument('--jobs', type=int, default=8)
    args = p.parse_args()

    out = osp.join(args.root, args.out)
    if osp.exists(out):
        raise SystemExit('%s exists' % out)
    os.makedirs(osp.join(out, POINTS_DIR))

    frames = pd.read_csv(osp.join(args.root, 'frames.csv'))
    frames['seq_index'] = frames.groupby('session').cumcount()
    frames = frames.set_index('global_id')
    rcols = ['r%d%d' % (i, j) for i in range(3) for j in range(3)]

    metainfo = dict(
        categories=dict(v2b.CLASS_TO_LABEL),
        dataset='seepersea',
        info_version='aligned-1.0',
        label_source='SeePerSea_aligned/label_aligned',
        frame='gravity-aligned (p @ R.T, R = frames.csv)',
        intensity='min(i, 255) / 255',
        points='camera FOV (velodyne_reduced crop, far clip %g m)' %
        args.far_clip,
        ego_radius=v2b.EGO_RADIUS)

    rows = []
    for split in SPLITS:
        gids = [int(s) for s in open(osp.join(
            args.root, 'ImageSets', split + '.txt')).read().split()]
        if args.only:
            gids = gids[:args.only]
        jobs = []
        for gid in gids:
            f = frames.loc[gid]
            assert f['split'] == split, (gid, f['split'], split)
            jobs.append(dict(
                root=args.root, out=out, gid=gid,
                R=f[rcols].to_numpy(float).reshape(3, 3),
                tilt=float(f['tilt_deg']), site=f['site'],
                session=f['session'], seq_index=int(f['seq_index']),
                split=split, far_clip=args.far_clip,
                reduced=args.check_reduced))
        with Pool(args.jobs) as pool:
            res = pool.map(frame_job, jobs, chunksize=16)
        infos = [r[0] for r in res]
        rows += [r[1] for r in res]
        name = 'seepersea_aligned_infos_%s.pkl' % split
        with open(osp.join(out, name), 'wb') as handle:
            pickle.dump(dict(metainfo=metainfo, data_list=infos), handle)
        n_box = sum(len(i['instances']) for i in infos)
        print('%s: %d frames, %d boxes' % (name, len(infos), n_box))

    df = pd.DataFrame(rows)
    df.to_csv(osp.join(out, 'frames.csv'), index=False)
    json.dump(vars(args), open(osp.join(out, 'settings.json'), 'w'), indent=1)
    print('points in FOV: median %d of %d raw; boxes outside camera %d, '
          'with 0 points %d' % (df.n_fov.median(), df.n_raw.median(),
                                df.n_outside.sum(), df.n_empty.sum()))
    if args.check_reduced:
        has = df.get('same_n', pd.Series(dtype=object)).notna()
        ok = df.get('same_n', pd.Series(dtype=object)).fillna(False)
        print('velodyne_reduced check: %d frames found, same count %d, '
              'max |dxyz| %.2e' % (has.sum(), ok.astype(bool).sum(),
                                   df.get('max_dxyz', pd.Series([0.0])).max()))


if __name__ == '__main__':
    main()
