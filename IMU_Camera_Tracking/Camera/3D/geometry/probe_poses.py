"""Export of probe poses in the frozen-map frame.

The probe frame (origin at the bottom of the US probe) is defined by
T_camera_probe in coordinate_frames.py.

This file is the interface to US_reconstruction (mapping pass) and
gamma_reconstruction (tracking on the frozen map). Both read the same NPZ
layout:

    timestamps   (N,)      float64, same clock as the camera frame timestamps [s]
    frames       (N,)      int64, camera frame index
    T_map_probe  (N, 4, 4) float64, probe pose in map frame [mm];
                           p_map = T_map_probe @ p_probe. NaN when invalid.
    valid        (N,)      bool
    source       ()        "mapping" or "tracking"
    coordinate_frame ()    map frame name (same for mapping and tracking)
    units        ()        "mm"

Tracking also writes every frame as soon as it is processed, one file per frame:

    <dir>/<timestamp>.npz  file name = frame timestamp [s] with 6 decimals, same keys for a single frame
                           (timestamp (), frame (), T_map_probe (4, 4), valid (), ...)
"""

import os
from pathlib import Path

import numpy as np


def probe_poses_from_camera(
    camera_positions_map,
    camera_to_map_rotations,
    camera_to_probe_transform,
):
    """Compose T_map_camera @ T_camera_probe for every camera pose."""
    camera_positions_map = np.asarray(camera_positions_map, dtype=float).reshape(-1, 3)
    camera_to_map_rotations = np.asarray(
        camera_to_map_rotations, dtype=float
    ).reshape(-1, 3, 3)
    map_to_camera = np.tile(np.eye(4), (len(camera_positions_map), 1, 1))
    map_to_camera[:, :3, :3] = camera_to_map_rotations
    map_to_camera[:, :3, 3] = camera_positions_map
    return map_to_camera @ np.asarray(camera_to_probe_transform, dtype=float)


def save_probe_pose_track(
    path,
    timestamps,
    frames,
    map_to_probe,
    valid,
    source,
    coordinate_frame,
):
    """Save probe poses in the shared NPZ layout described above."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    map_to_probe = np.asarray(map_to_probe, dtype=float).reshape(-1, 4, 4)
    valid = np.asarray(valid, dtype=bool)
    map_to_probe[~valid] = np.nan
    np.savez(
        path,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        frames=np.asarray(frames, dtype=np.int64),
        T_map_probe=map_to_probe,
        valid=valid,
        source=np.array(source),
        coordinate_frame=np.array(coordinate_frame),
        units=np.array("mm"),
    )
    return path


def save_probe_pose_frame(
    directory,
    timestamp,
    frame,
    map_to_probe,
    valid,
    source,
    coordinate_frame,
):
    """Save one frame's probe pose as <directory>/<timestamp:.6f>.npz (frame time [s]).

    Written to a temporary file and renamed, so a reader watching the folder never
    sees a half-written file.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{float(timestamp):.6f}.npz"
    temporary_path = path.with_name(path.name + ".tmp")
    map_to_probe = np.asarray(map_to_probe, dtype=float).reshape(4, 4)
    if not valid:
        map_to_probe = np.full((4, 4), np.nan)
    with temporary_path.open("wb") as file:
        np.savez(
            file,
            timestamp=np.float64(timestamp),
            frame=np.int64(frame),
            T_map_probe=map_to_probe,
            valid=np.bool_(valid),
            source=np.array(source),
            coordinate_frame=np.array(coordinate_frame),
            units=np.array("mm"),
        )
    os.replace(temporary_path, path)
    return path
