"""
Real-data inputs for gamma reconstruction.

- probe poses tracked on the frozen camera map (IMU_Camera_Tracking tracking/tracking/poses/, one file per frame),
- thyroid voxels from US_reconstruction labels.npz (same map frame),
- detector counts with timestamps.

Tracking and US use millimetres; everything returned here is in centimetres,
which is the unit of the gamma forward model.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

MM_PER_CM = 10.0


def load_probe_pose_frames(directory):
    """Read tracking poses saved one file per frame (<directory>/<timestamp>.npz).

    Return (timestamps (N,), T_map_probe (N,4,4), valid (N,), coordinate_frame).
    """
    paths = sorted(Path(directory).glob("*.npz"), key=lambda path: float(path.stem))
    if not paths:
        raise FileNotFoundError(f"No pose files in {directory}")
    timestamps, poses, valid, frames_of_reference = [], [], [], set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            timestamps.append(float(data["timestamp"]))
            poses.append(np.asarray(data["T_map_probe"], dtype=np.float64))
            valid.append(bool(data["valid"]))
            frames_of_reference.add(str(data["coordinate_frame"]))
    if len(frames_of_reference) != 1:
        raise ValueError(f"Pose files in {directory} use different frames: {sorted(frames_of_reference)}")
    return np.asarray(timestamps), np.asarray(poses), np.asarray(valid), frames_of_reference.pop()


def load_probe_pose_track(path):
    """Return valid (timestamps [s], T_map_probe [mm] (N,4,4), coordinate_frame).

    path is a pose track NPZ (poses_mapping.npz) or the folder of per-frame
    tracking poses (tracking/tracking/poses).
    """
    if Path(path).is_dir():
        timestamps, poses, valid, coordinate_frame = load_probe_pose_frames(path)
    else:
        with np.load(path, allow_pickle=False) as data:
            timestamps = np.asarray(data["timestamps"], dtype=np.float64)
            poses = np.asarray(data["T_map_probe"], dtype=np.float64)
            valid = np.asarray(data["valid"], dtype=bool)
            coordinate_frame = str(data["coordinate_frame"])
    valid = valid & np.isfinite(poses).all(axis=(1, 2))
    order = np.argsort(timestamps[valid])
    return timestamps[valid][order], poses[valid][order], coordinate_frame


def interpolate_probe_poses(track_timestamps, track_poses, query_timestamps, max_gap_s):
    """Slerp rotations / lerp translations of the pose track at query times."""
    query_timestamps = np.asarray(query_timestamps, dtype=np.float64)
    if len(track_timestamps) < 2:
        raise ValueError("At least two valid tracked poses are required.")
    inside = (query_timestamps >= track_timestamps[0]) & (query_timestamps <= track_timestamps[-1])
    right = np.clip(np.searchsorted(track_timestamps, query_timestamps), 1, len(track_timestamps) - 1)
    gap = track_timestamps[right] - track_timestamps[right - 1]
    usable = inside & (gap <= max_gap_s)

    poses = np.full((len(query_timestamps), 4, 4), np.nan)
    if np.any(usable):
        times = query_timestamps[usable]
        rotations = Slerp(track_timestamps, Rotation.from_matrix(track_poses[:, :3, :3]))(times)
        translations = np.column_stack(
            [np.interp(times, track_timestamps, track_poses[:, axis, 3]) for axis in range(3)]
        )
        poses[usable] = np.eye(4)
        poses[usable, :3, :3] = rotations.as_matrix()
        poses[usable, :3, 3] = translations
    return poses, usable


def detector_poses_from_probe(map_to_probe_mm, probe_to_detector_mm):
    """
    Return detector (rotations (M,3,3), translations (M,3) [cm]) in the map frame.

    probe_to_detector_mm is T_probe_detector: the local detector frame of
    make_detector_geometry (diodes along x, normals +z, origin at the middle
    of the diode line) expressed in the probe frame (bottom of the US probe).
    """
    map_to_detector = np.asarray(map_to_probe_mm, dtype=float) @ np.asarray(
        probe_to_detector_mm, dtype=float
    )
    return map_to_detector[:, :3, :3].copy(), map_to_detector[:, :3, 3] / MM_PER_CM


def load_detector_measurements(path):
    """Return counts (M, C) and timestamps (M,) [s] from an NPZ file."""
    with np.load(path, allow_pickle=False) as data:
        counts = np.asarray(data["counts"], dtype=float)
        timestamps = np.asarray(data["timestamps"], dtype=np.float64)
    if counts.ndim != 2 or len(counts) != len(timestamps):
        raise ValueError(f"Expected counts (M,C) and timestamps (M,), got {counts.shape}, {timestamps.shape}")
    return counts, timestamps


def load_us_candidate_grid(
    labels_path,
    voxel_size_cm,
    label_ids=(1, 2),
    min_fill_fraction=0.5,
    slab_depth=32,
):
    """
    Build a candidate_grid_override from US labels.npz.

    labels.npz (US_reconstruction) holds volume (Dz,Dy,Dx), voxel_size (z,y,x) [mm]
    and origin_xyz [mm]; fine voxel centers are origin + (index + 0.5) * spacing.
    The mask is resampled onto an isotropic grid of voxel_size_cm covering its
    bounding box; a coarse voxel is a candidate when at least min_fill_fraction
    of its volume is labelled thyroid/nodule. grid_shape is (Nx, Ny, Nz) and
    candidate_flat_indices are C-order indices into it, as the priors expect.
    """
    voxel_mm = float(voxel_size_cm) * MM_PER_CM
    if voxel_mm <= 0.0:
        raise ValueError("voxel_size_cm must be > 0.")
    with np.load(labels_path, allow_pickle=False) as data:
        labels = data["volume"]
        spacing_xyz = np.asarray(data["voxel_size"], dtype=np.float64)[::-1]
        origin_xyz = np.asarray(data["origin_xyz"], dtype=np.float64)

    label_ids = np.asarray(label_ids)
    mask_z = np.array([np.isin(labels[z], label_ids).any() for z in range(labels.shape[0])])
    if not mask_z.any():
        raise ValueError(f"No voxels with labels {label_ids.tolist()} in {labels_path}")
    z_lo, z_hi = np.flatnonzero(mask_z)[[0, -1]]

    fine_index_lo = np.array([np.inf, np.inf, np.inf])
    fine_index_hi = -fine_index_lo
    for z0 in range(z_lo, z_hi + 1, slab_depth):
        iz, iy, ix = np.nonzero(np.isin(labels[z0:min(z0 + slab_depth, z_hi + 1)], label_ids))
        if iz.size:
            idx = np.stack([ix, iy, iz + z0], axis=1)
            fine_index_lo = np.minimum(fine_index_lo, idx.min(axis=0))
            fine_index_hi = np.maximum(fine_index_hi, idx.max(axis=0))

    grid_origin_mm = origin_xyz + fine_index_lo * spacing_xyz
    grid_extent_mm = (fine_index_hi + 1 - fine_index_lo) * spacing_xyz
    grid_shape = tuple(int(n) for n in np.maximum(np.ceil(grid_extent_mm / voxel_mm), 1))
    fine_counts = np.zeros(int(np.prod(grid_shape)), dtype=np.int64)

    for z0 in range(z_lo, z_hi + 1, slab_depth):
        iz, iy, ix = np.nonzero(np.isin(labels[z0:min(z0 + slab_depth, z_hi + 1)], label_ids))
        if not iz.size:
            continue
        centers_mm = origin_xyz + (np.stack([ix, iy, iz + z0], axis=1) + 0.5) * spacing_xyz
        coarse = np.floor((centers_mm - grid_origin_mm) / voxel_mm).astype(np.int64)
        coarse = np.clip(coarse, 0, np.asarray(grid_shape) - 1)
        flat = np.ravel_multi_index(coarse.T, grid_shape)
        fine_counts += np.bincount(flat, minlength=fine_counts.size)

    fill_fraction = fine_counts * float(np.prod(spacing_xyz)) / voxel_mm**3
    candidate_flat_indices = np.flatnonzero(fill_fraction >= float(min_fill_fraction)).astype(np.int64)
    if candidate_flat_indices.size == 0:
        raise ValueError("No coarse voxel reaches min_fill_fraction; lower it or the voxel size.")
    coarse_index = np.stack(np.unravel_index(candidate_flat_indices, grid_shape), axis=1)
    candidate_positions_mm = grid_origin_mm + (coarse_index + 0.5) * voxel_mm

    return {
        "candidate_positions": candidate_positions_mm / MM_PER_CM,
        "candidate_flat_indices": candidate_flat_indices,
        "grid_shape": grid_shape,
        "voxel_size_cm": float(voxel_size_cm),
        "grid_origin_cm": grid_origin_mm / MM_PER_CM,
        "candidate_fill_fraction": fill_fraction[candidate_flat_indices],
    }
