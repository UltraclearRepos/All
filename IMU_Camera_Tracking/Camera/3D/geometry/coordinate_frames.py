import numpy as np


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
    "Robin": np.array(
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
    ),
    # Synthetic session data/fake/session_1 (generate_fake_session.py): "agh" mount, known offset.
    "fake": np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ]
    ),
} # NewCamera

# TRACKED_POINT_OFFSET_CAMERA_MM_BY_CYLINDER_ORIENTATION = {
#     "horizontal": np.array([0.0, -22.0, -24.0]),
#     "vertical": np.array([-35.0, 9.0, -35.0]),
# } # For jabra

TRACKED_POINT_OFFSET_CAMERA_MM_BY_CYLINDER_ORIENTATION = {
    "Robin": np.array([0.0, 0.0, 0.0]),
    "agh": np.array([0, 0.0, 0.0]),
    "fake": np.array([0.0, 35.0, 65.0]),  # camera 65 mm above the skin, 35 mm in front of the probe
} # For newCamera

def get_probe_to_camera_axes(cylinder_orientation):
    return PROBE_TO_CAMERA_AXES_BY_CYLINDER_ORIENTATION[cylinder_orientation]


def get_tracked_point_offset_camera_mm(cylinder_orientation):
    return TRACKED_POINT_OFFSET_CAMERA_MM_BY_CYLINDER_ORIENTATION[
        cylinder_orientation
    ]


def get_camera_to_probe_transform(cylinder_orientation):
    """Return 4x4 T_camera_probe: probe frame expressed in the camera frame [mm].

    Columns of the rotation are probe axes in camera axes (PROBE_TO_CAMERA_AXES maps
    probe-axis vectors to camera axes); the translation is the bottom of the probe.
    """
    transform = np.eye(4)
    transform[:3, :3] = get_probe_to_camera_axes(cylinder_orientation)
    transform[:3, 3] = get_tracked_point_offset_camera_mm(cylinder_orientation)
    return transform
