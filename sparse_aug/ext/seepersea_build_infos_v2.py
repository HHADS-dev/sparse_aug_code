#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""Build SeePerSea v2 info files: the official split, the 360-degree labels.

The v1 pipeline trains on ``aggregated/label`` -- the camera-frustum subset --
which holds 4393 boxes over the 3580 train+val frames.  The same frames have
**18022** boxes in ``separate/<seq>/gt_all/annotations/``.  Meanwhile the point
clouds under ``data/seepersea/training/velodyne/`` are *already* full 360
degree sweeps; only ``velodyne_reduced`` is frustum-cropped, and every config
points at that.  Both halves of the 360-degree data are already on disk.  This
script connects them.

It is deliberately a **sidecar**: nothing under ``data/seepersea/`` is copied
or rewritten.  The point clouds, images, calib and ``ImageSets`` are reused
exactly as the existing baselines consume them, so "we changed the labels" is
a clean single variable.  Everything written carries a ``seepersea_v2_``
prefix and sits beside the v1 files.

Labels come from ``gt_all/annotations`` rather than ``annotations``.  On
train+val the two are identical (0 frames differ); the entire difference is
the official *test* split, which ``annotations`` ships as 1141 zero-byte files
and ``gt_all`` fills in with 6070 real boxes.  So this choice costs nothing and
makes the held-out split evaluable for the first time.

Geometry convention, pinned by ``seepersea_audit_annotations.py`` against
``kitti_label`` pushed through the calibration (4329 matched pairs, yaw
difference std 0.0000, centre/size error p50 exactly 0.0):

    dimension.width  -> dx      (note: named the opposite way round from
    dimension.length -> dy       KITTI's l/w -- this is the only trap)
    dimension.height -> dz
    rotationYaw      -> the mmdet3d LiDAR yaw, no sign flip, no offset
    location         -> the box **centre**, already in the LiDAR frame

The boxes are written bottom-centred (``z_bottom = z_centre - dz/2``) to match
MMDet3D's LiDAR convention, so no downstream consumer needs an ``origin``
argument.

Only the standard library and numpy are imported, so this runs -- and can be
unit-tested against ``per_object_stats.csv`` -- without torch, mmcv or mmdet3d.

Usage::

    python projects/SeePerSea/tools/seepersea_build_infos_v2.py \\
        --data-root ./data/seepersea \\
        --sep /projects/mingijeong_robot/SeePerSea_full/separate \\
        --agg /projects/mingijeong_robot/SeePerSea_full/aggregated \\
        --splits train,val,test --workers 16
"""

import argparse
import json
import os.path as osp
import pickle
import struct
import sys
from collections import Counter

import numpy as np


def sibling(name):
    """Import a sibling tool, so the readers keep one owner, not four."""
    sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
    return __import__(name)


# --------------------------------------------------------------- constants

# Order is load-bearing: it must match `SeePerSeaDataset.METAINFO['classes']`,
# because the integers written here are used as indices into it.
CLASSES = ('Pedestrian', 'Cyclist', 'Car')
CLASS_TO_LABEL = {name: i for i, name in enumerate(CLASSES)}

# SeePerSea's maritime categories onto KITTI's names.  They stay KITTI's
# because `kitti_eval` hard-codes {0: Car, 1: Pedestrian, 2: Cyclist} and the
# legacy comparison arm still runs through it.
CATEGORY_TO_CLASS = {
    'ship': 'Car',
    'boat': 'Car',
    'buoy': 'Pedestrian',
    'other': 'Cyclist',
    'others': 'Cyclist',
}

# 0 / 1 / 2 rather than a bool: `partial` (a box straddling the frustum edge)
# has to stay its own row in the fusion report, and a bool would burn that
# distinction into the dataset permanently.  Ints rather than strings because
# `Det3DDataset.parse_ann_info` runs `np.array(...)` over every instance key.
VISIBILITY = {'outside': 0, 'partial': 1, 'fully': 2}

# Matches `seepersea_audit.py`'s EGO_RADIUS, so `num_lidar_pts` here is
# directly comparable with `per_object_stats.csv`'s `n_points`.  It drops the
# boat's own hull returns, which are never part of a target.
EGO_RADIUS = 1.5

SPLIT_DIR = {'train': 'training', 'val': 'training', 'test': 'testing'}

# ------------------------------------------------------------------ readers


def read_sequence_starts(agg_root):
    """Map sequence name -> its first global frame id.

    ``aggregated/`` is a flat tree; ``sequence_file_counts.csv`` is the only
    record of which global frame id belongs to which sequence.  Delegated to
    ``seepersea_audit_annotations.read_splits`` so the underscore/hyphen
    normalisation keeps a single owner.
    """
    audit = sibling('seepersea_audit_annotations')
    result = audit.read_splits(agg_root)
    if result is None:
        raise SystemExit('no sequence_file_counts.csv under %s' % agg_root)
    starts, _ = result
    return starts


def read_split(data_root, name):
    """Frame ids of one split, read from the *converted* tree.

    Deliberately not from ``aggregated/ImageSets``: the converted tree's
    ``train.txt`` has 2950 entries against upstream's 2951 (frame 006835 was
    dropped, see ``train.txt.bak``), and the existing baselines were trained
    on the 2950.  Reading upstream here would quietly break the claim that
    v2 keeps the same split.
    """
    path = osp.join(data_root, 'ImageSets', name + '.txt')
    if not osp.exists(path):
        raise SystemExit('missing split file %s' % path)
    with open(path) as handle:
        return [int(line.strip()) for line in handle if line.strip()]


def read_calib(path):
    """``(P2 3x4, lidar2cam 4x4)`` from a converted 7-line KITTI calib file."""
    values = {}
    with open(path) as handle:
        for line in handle:
            if ':' not in line:
                continue
            key, rest = line.split(':', 1)
            nums = [float(v) for v in rest.split()]
            if nums:
                values[key.strip()] = np.array(nums, dtype=np.float64)
    p2 = values['P2'].reshape(3, 4)
    rect = np.eye(4)
    rect[:3, :3] = values['R0_rect'].reshape(3, 3)
    velo_to_cam = np.eye(4)
    velo_to_cam[:3, :4] = values['Tr_velo_to_cam'].reshape(3, 4)
    return p2, rect @ velo_to_cam


def read_png_size(path):
    """``(width, height)`` from a PNG's IHDR, without pulling in PIL.

    Read rather than hard-coded: the intrinsics are constant across the
    release but the principal point (cx=333.99, cy=257.08) is not the image
    centre, so inferring the size from the calibration would be wrong by a
    few percent -- and the camera-visibility flag this feeds is the basis of
    every fusion number.
    """
    with open(path, 'rb') as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('%s is not a PNG' % path)
    width, height = struct.unpack('>II', header[16:24])
    return int(width), int(height)


def read_points(path):
    """The converted float32 Nx4 cloud, or an empty array when absent."""
    if not osp.exists(path):
        return np.zeros((0, 4), dtype=np.float32)
    points = np.fromfile(path, dtype=np.float32)
    if points.size % 4:
        raise ValueError('%s is not a multiple of 4 float32' % path)
    return points.reshape(-1, 4)


# ------------------------------------------------------------ box geometry


def box_corners(centre, dims, yaw):
    """The 8 corners of one box, as a 3x8 array in the LiDAR frame.

    ``centre`` is the box centre (not the bottom centre): this is used for
    the camera projection, where the whole body matters.
    """
    dx, dy, dz = dims
    signs_x = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=float)
    signs_y = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=float)
    signs_z = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=float)
    local = np.vstack([signs_x * dx / 2, signs_y * dy / 2, signs_z * dz / 2])
    cos, sin = np.cos(yaw), np.sin(yaw)
    rot = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    return rot @ local + np.asarray(centre, dtype=float).reshape(3, 1)


def points_in_box_mask(points, centre, dims, yaw):
    """Boolean mask of the points inside one rotated box.

    Plain numpy rather than ``box_np_ops.points_in_rbbox`` so that this file
    stays importable without the mmdet3d stack -- which is what lets the whole
    builder be checked locally against ``per_object_stats.csv``.  The test is
    exact: rotate into the box frame, then compare against the half-extents.

    ``centre`` is the box **centre**, not the bottom centre.
    """
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    delta = points[:, :3].astype(np.float64) - np.asarray(centre, dtype=float)
    cos, sin = np.cos(yaw), np.sin(yaw)
    # R(yaw)^T applied to the offset, i.e. world -> box frame.
    local_x = delta[:, 0] * cos + delta[:, 1] * sin
    local_y = -delta[:, 0] * sin + delta[:, 1] * cos
    return ((np.abs(local_x) <= dims[0] / 2)
            & (np.abs(local_y) <= dims[1] / 2)
            & (np.abs(delta[:, 2]) <= dims[2] / 2))


def count_points_in_box(points, centre, dims, yaw):
    """How many points fall inside one rotated box."""
    return int(points_in_box_mask(points, centre, dims, yaw).sum())


def project_box(corners, p2, lidar2cam, img_w, img_h):
    """Camera visibility of one box, matching ``seepersea_audit.project_box``.

    Visibility is decided on the eight corners, not the centre: a centre
    inside the image with the body behind the camera, and a box straddling the
    frustum edge, are different cases and the fusion report needs them apart.

    Returns ``(state, [u0, v0, u1, v1])``; the 2D box is unclipped so a mostly
    off-frame target stays distinguishable from a genuinely tiny one, and is
    all zeros when the box is not visible at all.
    """
    blank = [0.0, 0.0, 0.0, 0.0]
    homog = np.vstack([corners, np.ones((1, corners.shape[1]))])
    cam = lidar2cam @ homog
    depth = cam[2]
    front = depth > 0.1
    if not front.any() or float(np.mean(depth)) <= 0:
        return 'outside', blank

    pix = p2 @ np.vstack([cam[:3, front], np.ones(int(front.sum()))])
    uv = (pix[:2] / pix[2]).T
    n_in = int(((uv[:, 0] >= 0) & (uv[:, 0] < img_w) & (uv[:, 1] >= 0)
                & (uv[:, 1] < img_h)).sum())
    u0, v0 = float(uv[:, 0].min()), float(uv[:, 1].min())
    u1, v1 = float(uv[:, 0].max()), float(uv[:, 1].max())
    # The clipped area is what actually lands on the sensor; zero means the
    # projection misses the image entirely even though some corners are in
    # front of the camera.
    area = (
        max(min(u1, float(img_w)) - max(u0, 0.0), 0.0) *
        max(min(v1, float(img_h)) - max(v0, 0.0), 0.0))
    if area <= 0:
        return 'outside', blank
    state = 'fully' if (n_in == 8 and front.all()) else 'partial'
    return state, [u0, v0, u1, v1]


# ------------------------------------------------------------- the mapping


def build_frame_index(sep_root, agg_root, label_sub, only=None,
                      override=None):
    """Global frame id -> (sequence, slot, annotation file id).

    The point clouds define the canonical numbering; every other per-frame
    folder is resolved onto it.  ``mascoma-20221007-67`` writes its
    ``gt_all`` folders as 000200..000499 over point clouds 000000..000299,
    and ``mascoma-20221007-134`` uses +500.  Joining on the filename would
    hand a box a cloud from another moment and fabricate hundreds of
    "LiDAR-invisible" boxes -- see ``seepersea_audit.resolve_offset``, which
    owns the offset logic and confirms it with a displaced-null test.

    ``override`` is a directory of corrected annotation files laid out as
    ``<override>/<sequence>/<same file name>.json``; a frame that has one is
    read from there instead (e.g. ``stage0l_reflection.py``'s boxes with the
    water reflections cut off), every other frame from ``label_sub``.
    """
    audit = sibling('seepersea_audit')
    starts = read_sequence_starts(agg_root)

    index = {}
    offsets = {}
    for seq, start in sorted(starts.items(), key=lambda kv: kv[1]):
        if only is not None and seq not in only:
            continue
        seq_dir = osp.join(sep_root, seq)
        if not osp.isdir(seq_dir):
            raise SystemExit('sequence %s in the csv but not under %s' %
                             (seq, sep_root))
        pcd_ids = audit.dir_frame_ids(seq_dir, 'point_clouds', '.pcd')
        ann_ids = audit.dir_frame_ids(seq_dir, label_sub, '.json')
        offset = audit.resolve_offset(ann_ids, pcd_ids)
        if offset is None:
            raise SystemExit(
                'cannot reconcile %s/%s with its point clouds; refusing to '
                'pair a box with a cloud from another moment' %
                (seq, label_sub))
        offsets[seq] = offset
        for ann_id in sorted(ann_ids):
            slot = int(ann_id) - offset
            # Calib, images and point clouds are all read from the converted
            # tree, which is indexed by global id -- the per-folder offsets
            # only exist upstream, and resolving the annotation onto `slot`
            # is what makes the global id correct.
            ann_file = osp.join(seq_dir, label_sub, ann_id + '.json')
            if override:
                alt = osp.join(override, seq, ann_id + '.json')
                if osp.isfile(alt):
                    ann_file = alt
            index[start + slot] = dict(
                sequence=seq,
                site=seq.split('-')[0].split('_')[0],
                seq_index=slot,
                ann_file=ann_file)
    return index, offsets


# -------------------------------------------------------------- one frame


def build_frame(job):
    """One info dict, or ``(global_id, reason)`` when the frame is unusable."""
    (global_id, entry, data_root, split, ego_radius, velodyne) = job
    audit_ann = sibling('seepersea_audit_annotations')
    sub = SPLIT_DIR[split]

    labels, status = audit_ann.load_annotation(entry['ann_file'])
    if status != 'ok':
        return global_id, 'annotation %s' % status

    stem = '%06d' % global_id
    pts_rel = osp.join(sub, velodyne, stem + '.bin')
    img_rel = osp.join(sub, 'image_2', stem + '.png')
    calib_path = osp.join(data_root, sub, 'calib', stem + '.txt')
    if not osp.exists(calib_path):
        return global_id, 'missing calib'

    p2, lidar2cam = read_calib(calib_path)
    points = read_points(osp.join(data_root, pts_rel))
    if len(points):
        points = points[np.hypot(points[:, 0], points[:, 1]) >= ego_radius]

    img_path = osp.join(data_root, img_rel)
    if not osp.exists(img_path):
        return global_id, 'missing image'
    img_w, img_h = read_png_size(img_path)

    instances = []
    for lab in labels:
        name = CATEGORY_TO_CLASS.get(lab['category'])
        if name is None:
            continue
        dims = (lab['width'], lab['length'], lab['height'])
        centre = lab['loc']
        yaw = lab['yaw']
        state, bbox = project_box(
            box_corners(centre, dims, yaw), p2, lidar2cam, img_w, img_h)
        instances.append(
            dict(
                # Bottom-centred, so `LiDARInstance3DBoxes` needs no origin.
                bbox_3d=[
                    float(centre[0]),
                    float(centre[1]),
                    float(centre[2] - dims[2] / 2),
                    float(dims[0]),
                    float(dims[1]),
                    float(dims[2]),
                    float(yaw)
                ],
                bbox_label_3d=CLASS_TO_LABEL[name],
                bbox_label=CLASS_TO_LABEL[name],
                num_lidar_pts=count_points_in_box(points, centre, dims, yaw),
                cam_visibility=VISIBILITY[state],
                in_camera_fov=state != 'outside',
                bbox=bbox,
                category=lab['category'],
                ann_id=int(lab['obj_id']) if lab['obj_id'] is not None else -1,
                # Constant, but the keys must exist: `DataBaseSampler` reads
                # `difficulty`, and the legacy KITTI arm reads the rest.
                difficulty=0,
                truncated=0.0,
                occluded=0,
                alpha=-10.0,
                score=0.0))

    info = dict(
        sample_idx=global_id,
        lidar_points=dict(lidar_path=pts_rel, num_pts_feats=4),
        images={
            'CAM_FRONT':
            dict(
                img_path=img_rel,
                height=img_h,
                width=img_w,
                # 3x3, not KITTI's 4x4 P2: `BEVLoadMultiViewImageFromFiles`
                # assigns into `cam2img_array[:3, :3]` and a 4x4 breaks it.
                # SeePerSea's P2 has an all-zero fourth column, so nothing is
                # lost.
                cam2img=p2[:3, :3].tolist(),
                lidar2cam=lidar2cam.tolist())
        },
        instances=instances,
        site=entry['site'],
        sequence=entry['sequence'],
        seq_index=entry['seq_index'],
        num_points=int(len(points)),
    )
    return global_id, info


# ------------------------------------------------------------------- main


def build_split(args, index, split):
    """Every info dict for one split, in split-file order."""
    frame_ids = read_split(args.data_root, split)
    jobs, missing = [], []
    for global_id in frame_ids:
        entry = index.get(global_id)
        if entry is None:
            missing.append(global_id)
            continue
        jobs.append((global_id, entry, args.data_root, split, args.ego_radius,
                     args.velodyne))

    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            results = pool.map(build_frame, jobs, chunksize=16)
    else:
        results = [build_frame(job) for job in jobs]

    infos, skipped = [], []
    for global_id, payload in results:
        if isinstance(payload, str):
            skipped.append((global_id, payload))
        else:
            infos.append(payload)
    return infos, missing, skipped


def summarise(infos):
    """Counts worth printing, and worth asserting against the audit."""
    per_class = Counter()
    per_visibility = Counter()
    boxes = 0
    for info in infos:
        for ins in info['instances']:
            boxes += 1
            per_class[CLASSES[ins['bbox_label_3d']]] += 1
            per_visibility[ins['cam_visibility']] += 1
    return dict(
        frames=len(infos),
        boxes=boxes,
        per_class=dict(per_class),
        outside=per_visibility[0],
        partial=per_visibility[1],
        fully=per_visibility[2],
        in_camera_fov=per_visibility[1] + per_visibility[2])


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--data-root',
        default='./data/seepersea',
        help='the converted tree; point clouds, images, calib and ImageSets '
        'are read from here and nothing in it is modified')
    parser.add_argument(
        '--sep',
        required=True,
        help='SeePerSea_full/separate -- the label source')
    parser.add_argument(
        '--agg',
        required=True,
        help='SeePerSea_full/aggregated -- read only for '
        'sequence_file_counts.csv')
    parser.add_argument(
        '--label-source',
        default='gt_all',
        choices=('gt_all', 'annotations'),
        help='gt_all/annotations (default) also covers the official test '
        'split; plain annotations ships those as zero-byte files')
    parser.add_argument('--splits', default='train,val,test')
    parser.add_argument('--prefix', default='seepersea_v2')
    parser.add_argument(
        '--velodyne',
        default='velodyne',
        help='point-cloud directory under training/ and testing/ that the '
        'infos point at, e.g. velodyne_i255 from seepersea_clip_intensity.py; '
        'give it a --prefix of its own so the default infos are not '
        'overwritten')
    parser.add_argument(
        '--label-override',
        default=None,
        help='directory of corrected annotation files, '
        '<dir>/<sequence>/<NNNNNN>.json, read in place of the label source '
        'for the frames it has; give it a --prefix of its own')
    parser.add_argument('--ego-radius', type=float, default=EGO_RADIUS)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument(
        '--sequences',
        default=None,
        help='comma-separated sequence names, for debugging one session; '
        'the split files still decide which frames are written, so this '
        'produces a partial info file and is not a way to build a subset')
    return parser.parse_args()


def main():
    args = parse_args()
    label_sub = (
        osp.join('gt_all', 'annotations')
        if args.label_source == 'gt_all' else 'annotations')

    print('indexing %s against the point-cloud numbering ...' % label_sub)
    only = None
    if args.sequences:
        only = {s.strip() for s in args.sequences.split(',') if s.strip()}
    override = (osp.abspath(args.label_override)
                if args.label_override else None)
    index, offsets = build_frame_index(args.sep, args.agg, label_sub, only,
                                       override)
    n_override = sum(1 for e in index.values()
                     if override and e['ann_file'].startswith(override))
    if override:
        print('  %d frames read from %s' % (n_override, override))
    shifted = {k: v for k, v in offsets.items() if v}
    print('  %d annotated frames; frame-id offsets resolved: %s' %
          (len(index), shifted or 'none'))

    metainfo = dict(
        categories=dict(CLASS_TO_LABEL),
        dataset='seepersea',
        info_version='2.0',
        label_source=label_sub,
        label_override=override,
        ego_radius=args.ego_radius)

    meta = dict(
        label_source=label_sub,
        separate_root=osp.abspath(args.sep),
        aggregated_root=osp.abspath(args.agg),
        velodyne=args.velodyne,
        label_override=override,
        label_override_frames=n_override,
        ego_radius=args.ego_radius,
        frame_id_offsets=offsets,
        box_convention=('width->dx, length->dy, height->dz, rotationYaw is '
                        'the LiDAR yaw as-is, location is the box centre and '
                        'is stored bottom-centred'),
        splits={})

    for split in args.splits.split(','):
        split = split.strip()
        if not split:
            continue
        infos, missing, skipped = build_split(args, index, split)
        stats = summarise(infos)
        out = osp.join(args.data_root,
                       '%s_infos_%s.pkl' % (args.prefix, split))
        with open(out, 'wb') as handle:
            pickle.dump(dict(metainfo=metainfo, data_list=infos), handle)

        stats['missing_from_index'] = len(missing)
        stats['skipped'] = len(skipped)
        meta['splits'][split] = stats
        print('%-6s %5d frames  %6d boxes  %s  in-FOV %d '
              '(fully %d / partial %d / outside %d)' %
              (split, stats['frames'], stats['boxes'], stats['per_class'],
               stats['in_camera_fov'], stats['fully'], stats['partial'],
               stats['outside']))
        if missing:
            print('       %d split frames had no annotation file: %s' %
                  (len(missing), missing[:10]))
        if skipped:
            print('       %d frames skipped: %s' %
                  (len(skipped), skipped[:10]))
        print('       -> %s' % out)

    meta_path = osp.join(args.data_root, '%s_meta.json' % args.prefix)
    with open(meta_path, 'w') as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
    print('wrote %s' % meta_path)


if __name__ == '__main__':
    main()
