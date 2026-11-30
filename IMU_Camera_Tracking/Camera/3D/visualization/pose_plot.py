"""Position and orientation of one pose track in time, on a single image."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

AXIS_COLORS = ("tab:red", "tab:green", "tab:blue")


def continuous_rotation_vectors_degrees(rotations):
    quaternions = Rotation.from_matrix(rotations).as_quat()
    for index in range(1, len(quaternions)):
        if np.dot(quaternions[index - 1], quaternions[index]) < 0.0:
            quaternions[index] *= -1.0

    vectors = quaternions[:, :3]
    norms = np.linalg.norm(vectors, axis=1)
    angles = 2.0 * np.arctan2(norms, quaternions[:, 3])
    nonzero = norms > np.finfo(float).eps
    vectors[nonzero] *= (angles[nonzero] / norms[nonzero])[:, None]
    return np.degrees(vectors)


def save_pose_plot(output_path, timestamps, positions_mm, rotations, title, frame_name):
    """Left column: position X/Y/Z [mm]; right column: orientation [deg].

    positions_mm (N,3) and rotations (N,3,3) are expressed in frame_name; NaN rows
    (pose not tracked) leave a gap. Orientation is the rotation from the first valid
    pose about the axes of frame_name.
    """
    timestamps = np.asarray(timestamps, dtype=float)
    positions_mm = np.asarray(positions_mm, dtype=float)
    rotations = np.asarray(rotations, dtype=float)
    valid = np.isfinite(positions_mm).all(axis=1) & np.isfinite(rotations).all(axis=(1, 2))
    orientations_deg = np.full_like(positions_mm, np.nan)
    if np.any(valid):
        reference = rotations[valid][0]
        orientations_deg[valid] = continuous_rotation_vectors_degrees(rotations[valid] @ reference.T)
    time_s = timestamps - timestamps[0]

    figure, axes = plt.subplots(3, 2, figsize=(14, 8), sharex=True)
    for row, (axis_name, color) in enumerate(zip("XYZ", AXIS_COLORS)):
        axes[row, 0].plot(time_s, positions_mm[:, row], color=color, marker=".", markersize=3)
        axes[row, 0].set_ylabel(f"{axis_name} [mm]")
        axes[row, 1].plot(time_s, orientations_deg[:, row], color=color, marker=".", markersize=3)
        axes[row, 1].set_ylabel(f"Rotation about {axis_name} [deg]")
        for axis in axes[row]:
            axis.grid(alpha=0.3)
    axes[0, 0].set_title(f"Position ({frame_name})")
    axes[0, 1].set_title(f"Orientation relative to the first pose ({frame_name})")
    for axis in axes[-1]:
        axis.set_xlabel("Time [s]")
    figure.suptitle(f"{title} | poses: {int(valid.sum())}/{len(valid)}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
