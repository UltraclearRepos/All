"""Volumes of the reconstructed segmentation: labels 1 thyroid, 2 nodule (voxel count x voxel volume).

Only the scanned and segmented part is counted: a partly scanned thyroid gives a smaller volume.
"""

import json

import numpy as np

from config_orchestrator import SEGMENTATION_TASKS

THYROID_LABEL = 1
NODULE_LABEL = 2


def segmentation_volumes(labels, spacing_zyx):
    """Return {"thyroid_with_nodules_ml", "nodules_ml"} [ml] for the tasks in SEGMENTATION_TASKS."""
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0  # mm^3 -> ml
    volumes = {}
    if "thyroid" in SEGMENTATION_TASKS:
        thyroid_voxels = np.count_nonzero((labels == THYROID_LABEL) | (labels == NODULE_LABEL))
        volumes["thyroid_with_nodules_ml"] = round(thyroid_voxels * voxel_ml, 3)
    if "nodule" in SEGMENTATION_TASKS:
        volumes["nodules_ml"] = round(np.count_nonzero(labels == NODULE_LABEL) * voxel_ml, 3)
    return volumes


def save_volumes(labels, spacing_zyx, path):
    volumes = segmentation_volumes(labels, spacing_zyx)
    path.write_text(json.dumps(volumes, indent=2), encoding="utf-8")
    print(f"[VOLUMES] {volumes} -> {path}")
    return volumes
