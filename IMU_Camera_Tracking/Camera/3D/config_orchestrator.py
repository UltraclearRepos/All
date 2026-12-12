"""Settings used only by scripts run by the orchestrator (scripts/build_map.py, scripts/track_on_map.py)."""

from pathlib import Path

CAMERA_DIR = Path(__file__).resolve().parents[1]

# Camera
# Must match the size of the frames in input/camera: "NewCamera_640_360_400focus" for 640x360,
# "NewCamera_640_480_from_360_400focus" for 640x480 (the same calibration with cy + 60 px: the
# 640x360 frame taken as the middle of the 640x480 one; not calibrated on 640x480 frames).
CAMERA_CALIBRATION = "NewCamera_640_480_from_360_400focus"
CAMERA_MATRIX_PATH = CAMERA_DIR / "calibrations" / CAMERA_CALIBRATION / "camera_matrix.npy"
DISTORTION_PATH = CAMERA_DIR / "calibrations" / CAMERA_CALIBRATION / "dist_coeffs.npy"
# Selects T_camera_probe in geometry/coordinate_frames.py ("agh", "robin"): the camera axes
# relative to the probe (multiples of 90 deg) and the offset of the probe bottom.
CYLINDER_ORIENTATION = "agh"
# Additional rotation of the camera relative to that mounting [deg], about the probe axes
# x (along the array), y (into the tissue), z = x cross y, applied in the order x, y, z
# (right-hand rule: positive = counter-clockwise looking from the axis tip). 0, 0, 0 = none.
CAMERA_ROTATION_IN_PROBE_DEG = (0.0, 0.0, 0.0)

# Skin region
FEATURE_ROI_BOTTOM_FRACTION = 1.0
USE_ADAPTIVE_SKIN_MASK = True
# Skin seed quadrilateral. Each corner is [x, y]: fractions of frame width and
# height measured from that corner's nearest vertical and horizontal edges.
SEED_CORNERS_FRACTION = {
    "top_left": [0.1, 0.1],
    "top_right": [0.1, 0.1],
    "bottom_right": [0.1, 0.1],
    "bottom_left": [0.1, 0.1],
}

# ArUco marker (map scale)
ARUCO_SIZE_MM = 10.0
MASK_ARUCO_FEATURES = True  # Prevent the removable marker becoming a landmark.
ARUCO_MASK_MARGIN_MM = 3.0

# Map building
RECONSTRUCTION_METHOD = "global"  # "global" (GLOMAP) or "incremental" (COLMAP).
FEATURE_TYPE = "sift"  # "disk" or "sift".
KEYFRAME_INTERVAL = 5  # Use every Nth frame during map construction.
# For this many frames after the first one MAPPING_BOUNDARY_FRAME_INTERVAL is used
# instead of KEYFRAME_INTERVAL; None disables it.
MAPPING_EVERY_FRAME_UNTIL_FRAME = 0
MAPPING_BOUNDARY_FRAME_INTERVAL = 1
MAPPING_RECENT_PAIR_COUNT = [1, 2, 3]  # Keyframe offsets to match, e.g. [1, 2, 3, 5, 8].
MAPPING_MOTION_TARGETS_PX = ()
MAPPING_DETECTED_MAX_FEATURES = 512  # Features detected per map frame.
MAPPING_MAX_FEATURES = 256  # Spatially distributed features retained per map frame.
MAPPING_FEATURE_GRID_ROWS = 4  # Image grid rows used to distribute map features.
MAPPING_FEATURE_GRID_COLUMNS = 4  # Image grid columns used to distribute map features.
GLOBAL_MAP_REPROJECTION_ERROR_WEIGHT = 0.70  # Geometry error weight versus track length.

# Tracking on the frozen map (scripts/track_on_map.py)
TRACKING_MAX_FEATURES = 512  # Features extracted per tracked frame.
SAVE_TRACKING_VIDEO = True  # tracking.mp4: frame with matched / outlier features.
SAVE_TRACKING_TOP_VIEW = True  # tracking_top_view.mp4: camera over the map, seen from above.
TRACKING_VIDEO_FPS = 10.0

# Diagnostics
SAVE_MAPPING_FEATURE_VIDEO = True
SAVE_MAPPING_PAIRING_VIDEO = True
SAVE_MAP_BUILD_TOP_VIEW = True
MAPPING_FEATURE_VIDEO_FPS = 10.0
TOP_VIEW_VIDEO_FPS = 1.0
TOP_VIEW_VIDEO_SIZE_PX = 800
TOP_VIEW_PADDING_MM = 20.0
