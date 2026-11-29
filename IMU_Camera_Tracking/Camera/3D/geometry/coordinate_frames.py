import numpy as np


# Fixed orientations of the camera mounted on the Dobot TCP. They convert
# vectors expressed in TCP axes into native camera axes.
# TCP_TO_CAMERA_AXES_BY_CYLINDER_ORIENTATION = {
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

TCP_TO_CAMERA_AXES_BY_CYLINDER_ORIENTATION = {
    "horizontal": np.array(
        [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ]
    ),
    "vertical": np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    ),
} # NewCamera

# TRACKED_POINT_OFFSET_CAMERA_MM_BY_CYLINDER_ORIENTATION = {
#     "horizontal": np.array([0.0, -22.0, -24.0]),
#     "vertical": np.array([-35.0, 9.0, -35.0]),
# } # For jabra

TRACKED_POINT_OFFSET_CAMERA_MM_BY_CYLINDER_ORIENTATION = {
    "horizontal": np.array([0.0, -22.0, -24.0]),
    "vertical": np.array([35.0, 5.0, -3.0]),
} # For newCamera

def get_tcp_to_camera_axes(cylinder_orientation):
    return TCP_TO_CAMERA_AXES_BY_CYLINDER_ORIENTATION[cylinder_orientation]


def get_tracked_point_offset_camera_mm(cylinder_orientation):
    return TRACKED_POINT_OFFSET_CAMERA_MM_BY_CYLINDER_ORIENTATION[
        cylinder_orientation
    ]


def get_camera_to_tcp_transform(cylinder_orientation):
    """Return 4x4 T_camera_tcp: TCP frame expressed in the camera frame [mm].

    Columns of the rotation are TCP axes in camera axes (TCP_TO_CAMERA_AXES maps
    TCP-axis vectors to camera axes); the translation is the tracked TCP point.
    """
    transform = np.eye(4)
    transform[:3, :3] = get_tcp_to_camera_axes(cylinder_orientation)
    transform[:3, 3] = get_tracked_point_offset_camera_mm(cylinder_orientation)
    return transform


def tcp_displacements_to_camera_axes(
    displacements,
    cylinder_orientation,
):
    axes = get_tcp_to_camera_axes(cylinder_orientation)
    return (axes @ np.asarray(displacements).T).T


def tcp_rotations_to_camera_axes(rotations, cylinder_orientation):
    rotations = np.asarray(rotations)
    axes = get_tcp_to_camera_axes(cylinder_orientation)
    return np.einsum(
        "ij,njk,kl->nil",
        axes,
        rotations,
        axes.T,
    )
