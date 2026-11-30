"""Attach TCP poses exported by camera tracking to segmented US frames."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from config_orchestrator import CENTER, TRACKED_MAX_POSE_GAP_S, get_tcp_image_transform
from src.data_loading.sweep import save_sweep_h5
from src.utils.logging import log_io


def load_tcp_pose_track(path):
    """Return valid (timestamps [s], T_map_tcp (N,4,4) [mm], coordinate_frame), sorted by time."""
    with np.load(path, allow_pickle=False) as data:
        timestamps = np.asarray(data["timestamps"], dtype=np.float64)
        poses = np.asarray(data["T_map_tcp"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool) & np.isfinite(poses).all(axis=(1, 2))
        coordinate_frame = str(data["coordinate_frame"])
    order = np.argsort(timestamps[valid])
    return timestamps[valid][order], poses[valid][order], coordinate_frame


def interpolate_tcp_poses(track_timestamps, track_poses, query_timestamps, max_gap_s):
    """Slerp rotations / lerp translations of the pose track at query times."""
    query_timestamps = np.asarray(query_timestamps, dtype=np.float64)
    if len(track_timestamps) < 2:
        raise ValueError("At least two valid tracked poses are required")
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


def prepare_tracked_labels(labels_npz, poses_path, out_h5):
    """Segmented US labels (no poses) + mapping poses -> labels.h5 for reconstruction.

    Every label frame gets the image-plane pose T_map_tcp(t) @ T_TCP_IMAGE, with
    T_map_tcp interpolated to the frame timestamp. Frames without a tracked pose
    (outside the timeline or in a tracking gap) are dropped.
    """
    log_io("ATTACH POSES", {"labels": labels_npz, "TCP poses": poses_path}, {"labels 2D": out_h5})
    with np.load(labels_npz, allow_pickle=False) as data:
        labels = np.asarray(data["labels"])
        timestamps = np.asarray(data["timestamps"], dtype=np.float64)
        spacing_xy = tuple(float(value) for value in np.asarray(data["spacing_xy"])[:2])
    if labels.ndim != 3 or len(labels) != len(timestamps):
        raise ValueError(f"Expected labels (N,H,W) and timestamps (N,), got {labels.shape}, {timestamps.shape}")

    track_timestamps, track_poses, coordinate_frame = load_tcp_pose_track(poses_path)
    tcp_poses, usable = interpolate_tcp_poses(track_timestamps, track_poses, timestamps, TRACKED_MAX_POSE_GAP_S)
    if not np.any(usable):
        raise RuntimeError("No US frame overlaps the tracked pose timeline")
    print(f"[ATTACH POSES] {int(usable.sum())}/{len(labels)} frames have a pose")

    tcp_to_image = np.asarray(get_tcp_image_transform(labels.shape[2], spacing_xy[0]), dtype=np.float64)
    return save_sweep_h5(
        out_h5,
        labels[usable],
        tcp_poses[usable] @ tcp_to_image,
        spacing_xy,
        data_key="labels",
        dtype=np.uint16,
        attrs={
            "content_type": "segmentation_labels",
            "source_labels": str(labels_npz),
            "pose_source": str(poses_path),
            "coordinate_frame": coordinate_frame,
            "center": bool(CENTER),
        },
    )
