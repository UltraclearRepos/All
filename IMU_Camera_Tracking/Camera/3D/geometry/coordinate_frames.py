import numpy as np
from scipy.spatial.transform import Rotation


# Fixed orientations of the camera mounted on the US probe. They convert
# vectors expressed in probe axes into native camera axes.
# PROBE_TO_CAMERA_AXES_BY_CYLINDER_ORIENTATION = {
#     "horizontal": np.array(
#         [
#             [0.0, -1.0, 0.0],
#             [0.0, 0.0, -1.0],
#             [1.0, 0.0, 0.0],
#         ]
#     ),
#     "vertical": np.array(
#         [
#             [0.0, 0.0, -1.0],
#             [0.0, 1.0, 0.0],
#             [1.0, 0.0, 0.0],
#         ]
#     ),
# } # Jabra

PROBE_TO_CAMERA_AXES_BY_CYLINDER_ORIENTATION = {
    "robin": np.array(
        [
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    ),
    "agh": np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ]
    )
} # NewCamera


TRACKED_POINT_OFFSET_CAMERA_MM_BY_CYLINDER_ORIENTATION = {
    "robin": np.array([0.0, 0.0, 0.0]),
    "agh": np.array([0.0, -7.0, 12.0])
} # For newCamera

def get_probe_to_camera_axes(cylinder_orientation):
    return PROBE_TO_CAMERA_AXES_BY_CYLINDER_ORIENTATION[cylinder_orientation]


def get_tracked_point_offset_camera_mm(cylinder_orientation):
    return TRACKED_POINT_OFFSET_CAMERA_MM_BY_CYLINDER_ORIENTATION[
        cylinder_orientation
    ]


def get_camera_to_probe_transform(cylinder_orientation, camera_rotation_in_probe_deg=(0.0, 0.0, 0.0)):
    """Return 4x4 T_camera_probe: probe frame expressed in the camera frame [mm].

    Columns of the rotation are probe axes in camera axes (PROBE_TO_CAMERA_AXES maps
    probe-axis vectors to camera axes); the translation is the bottom of the probe,
    in the axes of the (rotated) camera.

    camera_rotation_in_probe_deg: extra rotation R of the camera relative to that mounting,
    about the probe axes x, y, z in this order (extrinsic). The camera axes in probe axes
    become R @ R_probe_camera, so R_camera_probe = PROBE_TO_CAMERA_AXES @ R.T.
    """
    rotation = Rotation.from_euler("xyz", camera_rotation_in_probe_deg, degrees=True).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = get_probe_to_camera_axes(cylinder_orientation) @ rotation.T
    transform[:3, 3] = get_tracked_point_offset_camera_mm(cylinder_orientation)
    return transform
