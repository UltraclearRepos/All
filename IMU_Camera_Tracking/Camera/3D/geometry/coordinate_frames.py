import numpy as np
from scipy.spatial.transform import Rotation


def get_camera_to_probe_transform(probe_axes_in_camera, camera_rotation_in_probe_deg, camera_position_in_probe_mm):
    """Return 4x4 T_camera_probe: probe frame expressed in the camera frame [mm].

    probe_axes_in_camera: 3x3, columns = probe x, y, z in camera axes (camera mounted without
    extra tilt); maps probe-axis vectors to camera axes.
    camera_rotation_in_probe_deg: extra rotation R of the camera relative to that mounting,
    about the probe axes x, y, z in this order (extrinsic). The camera axes in probe axes
    become R @ R_probe_camera, so R_camera_probe = probe_axes_in_camera @ R.T.
    camera_position_in_probe_mm: camera (lens centre) relative to the bottom of the probe, in
    probe axes; independent of the rotation. The translation (probe bottom in camera axes)
    is -R_camera_probe @ camera_position_in_probe_mm.
    """
    axes = np.asarray(probe_axes_in_camera, dtype=float)
    if axes.shape != (3, 3) or not np.allclose(axes @ axes.T, np.eye(3)) or not np.isclose(np.linalg.det(axes), 1.0):
        raise ValueError("probe_axes_in_camera must be a 3x3 rotation matrix (orthonormal, det +1)")
    rotation = Rotation.from_euler("xyz", camera_rotation_in_probe_deg, degrees=True).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = axes @ rotation.T
    transform[:3, 3] = -transform[:3, :3] @ np.asarray(camera_position_in_probe_mm, dtype=float)
    return transform
