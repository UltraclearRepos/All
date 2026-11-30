"""Attach probe poses exported by camera tracking to segmented US frames."""

import csv

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from config_orchestrator import CENTER, TRACKED_MAX_POSE_GAP_S, get_probe_image_transform
from src.data_loading.sweep import save_sweep_h5
from src.utils.logging import log_io


def load_probe_pose_track(path):
    """Return valid (frames, timestamps [s], T_map_probe (N,4,4) [mm], coordinate_frame), sorted by time."""
    with np.load(path, allow_pickle=False) as data:
        frames = np.asarray(data["frames"], dtype=np.int64)
        timestamps = np.asarray(data["timestamps"], dtype=np.float64)
        poses = np.asarray(data["T_map_probe"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool) & np.isfinite(poses).all(axis=(1, 2))
        coordinate_frame = str(data["coordinate_frame"])
    order = np.argsort(timestamps[valid])
    return frames[valid][order], timestamps[valid][order], poses[valid][order], coordinate_frame


def interpolate_probe_poses(track_timestamps, track_poses, query_timestamps, max_gap_s):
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


def save_pose_matching_csv(path, us_frames, us_timestamps, camera_frames, camera_timestamps, usable):
    """One row per US frame: the two camera keyframes its pose is interpolated between.

    weight_after: 0 = pose of camera_frame_before, 1 = pose of camera_frame_after.
    status: ok, gap (keyframes further apart than TRACKED_MAX_POSE_GAP_S) or outside
    (before the first / after the last keyframe); only "ok" frames get a pose.
    """
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "us_frame", "us_timestamp", "status",
            "camera_frame_before", "camera_frame_after",
            "camera_timestamp_before", "camera_timestamp_after", "weight_after",
            "nearest_camera_frame", "us_minus_nearest_camera_ms",
        ])
        for us_frame, time, has_pose in zip(us_frames, us_timestamps, usable):
            nearest = int(np.argmin(np.abs(camera_timestamps - time)))
            if camera_timestamps[0] <= time <= camera_timestamps[-1]:
                status = "ok" if has_pose else "gap"
                after = max(1, int(np.searchsorted(camera_timestamps, time)))
                start, end = camera_timestamps[after - 1], camera_timestamps[after]
                pair = [
                    camera_frames[after - 1], camera_frames[after],
                    f"{start:.6f}", f"{end:.6f}", f"{(time - start) / (end - start):.3f}",
                ]
            else:
                status = "outside"
                pair = [""] * 5
            writer.writerow([
                us_frame, f"{time:.6f}", status, *pair,
                camera_frames[nearest], f"{(time - camera_timestamps[nearest]) * 1000:.1f}",
            ])


def prepare_tracked_labels(labels_npz, poses_path, out_h5, matching_csv):
    """Segmented US labels (no poses) + mapping poses -> labels.h5 for reconstruction.

    Every label frame gets the image-plane pose T_map_probe(t) @ T_PROBE_IMAGE, with
    T_map_probe interpolated to the frame timestamp. Frames without a tracked pose
    (outside the timeline or in a tracking gap) are dropped; matching_csv lists them all.
    """
    log_io("ATTACH POSES", {"labels": labels_npz, "probe poses": poses_path}, {"labels 2D": out_h5, "pose matching": matching_csv})
    with np.load(labels_npz, allow_pickle=False) as data:
        labels = np.asarray(data["labels"])
        timestamps = np.asarray(data["timestamps"], dtype=np.float64)
        # Labels saved before "frames" existed were numbered from 0 without gaps.
        us_frames = np.asarray(data["frames"]) if "frames" in data else np.arange(len(labels))
        spacing_xy = tuple(float(value) for value in np.asarray(data["spacing_xy"])[:2])
    if labels.ndim != 3 or len(labels) != len(timestamps):
        raise ValueError(f"Expected labels (N,H,W) and timestamps (N,), got {labels.shape}, {timestamps.shape}")

    track_frames, track_timestamps, track_poses, coordinate_frame = load_probe_pose_track(poses_path)
    probe_poses, usable = interpolate_probe_poses(track_timestamps, track_poses, timestamps, TRACKED_MAX_POSE_GAP_S)
    matching_csv.parent.mkdir(parents=True, exist_ok=True)
    save_pose_matching_csv(matching_csv, us_frames, timestamps, track_frames, track_timestamps, usable)
    if not np.any(usable):
        raise RuntimeError("No US frame overlaps the tracked pose timeline")
    print(f"[ATTACH POSES] {int(usable.sum())}/{len(labels)} frames have a pose")

    probe_to_image = np.asarray(get_probe_image_transform(labels.shape[2], spacing_xy[0]), dtype=np.float64)
    return save_sweep_h5(
        out_h5,
        labels[usable],
        probe_poses[usable] @ probe_to_image,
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
