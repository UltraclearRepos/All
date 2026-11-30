"""Export of TCP poses in the frozen-map frame.

The TCP frame is defined by T_camera_tcp (coordinate_frames.py); in the
target setup the TCP is the bottom of the US probe.

This file is the interface to US_reconstruction (mapping pass) and
gamma_reconstruction (tracking on the frozen map). Both read the same NPZ
layout:

    timestamps   (N,)      float64, same clock as the camera frame timestamps [s]
    frames       (N,)      int64, camera frame index
    T_map_tcp    (N, 4, 4) float64, TCP pose in map frame [mm];
                           p_map = T_map_tcp @ p_tcp. NaN when invalid.
    valid        (N,)      bool
    source       ()        "mapping" or "tracking"
    coordinate_frame ()    map frame name (same for mapping and tracking)
    units        ()        "mm"
"""

from pathlib import Path

import numpy as np


def tcp_poses_from_camera(
    camera_positions_map,
    camera_to_map_rotations,
    camera_to_tcp_transform,
):
    """Compose T_map_camera @ T_camera_tcp for every camera pose."""
    camera_positions_map = np.asarray(camera_positions_map, dtype=float).reshape(-1, 3)
    camera_to_map_rotations = np.asarray(
        camera_to_map_rotations, dtype=float
    ).reshape(-1, 3, 3)
    map_to_camera = np.tile(np.eye(4), (len(camera_positions_map), 1, 1))
    map_to_camera[:, :3, :3] = camera_to_map_rotations
    map_to_camera[:, :3, 3] = camera_positions_map
    return map_to_camera @ np.asarray(camera_to_tcp_transform, dtype=float)


def save_tcp_pose_track(
    path,
    timestamps,
    frames,
    map_to_tcp,
    valid,
    source,
    coordinate_frame,
):
    """Save TCP poses in the shared NPZ layout described above."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    map_to_tcp = np.asarray(map_to_tcp, dtype=float).reshape(-1, 4, 4)
    valid = np.asarray(valid, dtype=bool)
    map_to_tcp[~valid] = np.nan
    np.savez(
        path,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        frames=np.asarray(frames, dtype=np.int64),
        T_map_tcp=map_to_tcp,
        valid=valid,
        source=np.array(source),
        coordinate_frame=np.array(coordinate_frame),
        units=np.array("mm"),
    )
    return path
