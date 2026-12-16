"""Settings used in the orchestrator flow (scripts/ and the src/ modules they run).
Segmentation model, tasks and US depth come from All/settings.py."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))  # All/settings.py: the settings changed between sessions
import settings  # noqa: E402


# Segmentation (segment_frames.py)
SEGMENTATION_MODEL_NAME = "unet"
SEGMENTATION_CHECKPOINT = ROOT / "models" / "segmentation" / settings.SEGMENTATION_MODEL
# Either task or both. Output labels: thyroid=1, nodule=2 (nodule wins overlaps).
SEGMENTATION_TASKS = settings.SEGMENTATION_TASKS
SEGMENTATION_DEVICE = None  # None = cuda when available
# Test mode: a fixed mask instead of the model (the model is then not loaded).
# Each corner is [x, y] as fractions of the frame, measured from the TOP-LEFT pixel:
# x = 0 left edge .. 1 right edge, y = 0 top .. 1 bottom. None = use the model.
# Every frame gets this quadrilateral as label FIXED_MASK_LABEL (1 = thyroid, 2 = nodule).
FIXED_MASK_CORNERS = None
# FIXED_MASK_CORNERS = {
#     "top_left": [0.2, 0.3],
#     "top_right": [0.8, 0.3],
#     "bottom_right": [0.8, 0.5],
#     "bottom_left": [0.2, 0.5],
# }
FIXED_MASK_LABEL = 1
# Pixel size of the US frames (sx, sy) [mm/px]. The image fills all 512 rows (black bars
# only on the sides) and is not stretched, so sx = sy = depth / rows.
US_DEPTH_MM = settings.US_DEPTH_MM  # depth set on the scanner
US_IMAGE_ROWS = 512
SPACING_XY_MM = (US_DEPTH_MM / US_IMAGE_ROWS, US_DEPTH_MM / US_IMAGE_ROWS)


# Poses (attach_poses.py)
# Image origin for T_PROBE_IMAGE and the reconstruction: False = top-left pixel (0,0).
# T_PROBE_IMAGE below requires False.
CENTER = False

# Depth of image row 0 below the bottom of the probe [mm]; 0 = the image starts at the probe.
FIRST_ROW_DEPTH_MM = 0.0


def get_probe_image_transform(image_width_px, spacing_x_mm):
    """Return 4x4 T_PROBE_IMAGE [mm]: bottom of the probe -> top-left pixel (0,0).

    Probe frame: origin in the middle of the probe bottom, x along the array towards growing image columns,
    y into the tissue, z = x cross y. The axes equal the image axes, so this is only a
    shift by half of the image width to the left. If the image is mirrored or not centred
    on the probe, change it here.
    """
    half_width_mm = (image_width_px - 1) / 2 * spacing_x_mm
    return [
        [1.0, 0.0, 0.0, -half_width_mm],
        [0.0, 1.0, 0.0, FIRST_ROW_DEPTH_MM],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


# Frames whose neighbouring tracked poses are further apart in time are dropped.
TRACKED_MAX_POSE_GAP_S = 1


# Reconstruction (reconstruct_segmentation.py)
VOXEL_SIZE = (0.5, 0.5, 0.5)  # XYZ [mm]
# Maximum perpendicular voxel-to-frame distance in mm; None disables the limit.
RECONSTRUCTION_MAX_PLANE_DISTANCE_MM = 1.0
PIXEL_SPACING = None  # None = spacing saved in labels.h5
BACKGROUND_THRESHOLD = 0.0  # intensity volume only: darker voxels are empty
CHUNK_PIXELS = None
DEVICE = None  # None = cuda when available, otherwise cpu

# Postprocessing of the reconstructed segmentation (distances in mm).
SEGMENTATION_POSTPROCESS_ENABLED = True
SEGMENTATION_SMOOTHING_THRESHOLD = 0.5
# Class 1 (thyroid): closing, largest component and smoothing.
SEGMENTATION_CLOSING_RADIUS_MM = 0.0
SEGMENTATION_SMOOTHING_SIGMA_MM = 1.0
# Class 2 (nodules): Gaussian smoothing of each component, keeping all nodules.
SEGMENTATION_NODULE_SMOOTHING_SIGMA_MM = 0.4

# Isosurfaces (reconstruct_segmentation.py)
ISO_MIN_VOXELS = 20
ISO_STEP_SIZE = 1
ISO_SAVE_OBJ = True
ISO_CLASSES = None  # None = every class in the volume

# Napari window after the reconstruction (reconstruct_segmentation.py); it waits until closed.
SHOW_NAPARI = True
