from pathlib import Path
import json

import numpy as np
import torch

from config_orchestrator import (
    BACKGROUND_THRESHOLD,
    CENTER,
    CHUNK_PIXELS,
    DEVICE,
    PIXEL_SPACING,
    RECONSTRUCTION_MAX_PLANE_DISTANCE_MM,
    SEGMENTATION_CLOSING_RADIUS_MM,
    SEGMENTATION_NODULE_SMOOTHING_SIGMA_MM,
    SEGMENTATION_POSTPROCESS_ENABLED,
    SEGMENTATION_SMOOTHING_SIGMA_MM,
    SEGMENTATION_SMOOTHING_THRESHOLD,
    VOXEL_SIZE,
)
from src.data_loading.sweep import load_sweep_h5
from src.reconstruction.common import save_reconstruction_npz
from src.reconstruction.vnn import voxel_nearest_reconstruct_torch
from src.utils.logging import log_io, timed_stage


METHOD = "voxel_nearest"


def reconstruction_device():
    return DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")


def reconstruct_voxel_nearest(input_h5, image_key, background_threshold, voxel):
    """2D frames or labels with poses -> (volume, weights, origin, voxel)."""
    frames, poses, (sx, sy), _ = load_sweep_h5(input_h5, image_key=image_key)
    if PIXEL_SPACING is not None:
        sx, sy = PIXEL_SPACING
    return voxel_nearest_reconstruct_torch(
        img=frames,
        Ts=poses,
        sx=sx,
        sy=sy,
        origin=None,
        voxel=voxel,
        background_threshold=background_threshold,
        center=CENTER,
        chunk_pixels=CHUNK_PIXELS,
        binary_input=False,
        device_str=reconstruction_device(),
        max_plane_dist=RECONSTRUCTION_MAX_PLANE_DISTANCE_MM,
    )


def saved_max_plane_dist():
    return np.float32(
        -1.0 if RECONSTRUCTION_MAX_PLANE_DISTANCE_MM is None
        else RECONSTRUCTION_MAX_PLANE_DISTANCE_MM
    )


def reconstruct_volume_file(input_h5, output_npz, voxel=VOXEL_SIZE, image_key="img"):
    """US frames with poses -> 3D intensity volume (not run by the orchestrator yet)."""
    log_io("RECONSTRUCTION volume", {"frames 2D": input_h5}, {"volume 3D": output_npz})
    volume, weights, origin, voxel = reconstruct_voxel_nearest(
        input_h5, image_key, BACKGROUND_THRESHOLD, voxel
    )
    save_reconstruction_npz(
        output_npz,
        volume,
        weights,
        voxel,
        origin,
        METHOD,
        extra={"max_plane_dist": saved_max_plane_dist()},
    )
    return Path(output_npz)


def reconstruct_segmentation_file(input_h5, output_npz, voxel=VOXEL_SIZE):
    """2D labels with poses (labels.h5) -> 3D labels.npz."""
    output_npz = Path(output_npz)
    log_io("RECONSTRUCTION segmentation", {"labels 2D": input_h5}, {"labels 3D": output_npz})
    volume, weights, origin, voxel = reconstruct_voxel_nearest(input_h5, "labels", None, voxel)
    volume = np.rint(volume).astype(np.uint16)
    postprocessing = {"enabled": bool(SEGMENTATION_POSTPROCESS_ENABLED)}
    if SEGMENTATION_POSTPROCESS_ENABLED:
        from src.reconstruction.mask_postprocessing import postprocess_segmentation_labels

        with timed_stage("SEGMENTATION POSTPROCESS"):
            processed_volume, class_report = postprocess_segmentation_labels(
                volume,
                spacing_zyx=np.asarray(voxel)[::-1],
                closing_radius_mm=SEGMENTATION_CLOSING_RADIUS_MM,
                smoothing_sigma_mm=SEGMENTATION_SMOOTHING_SIGMA_MM,
                nodule_smoothing_sigma_mm=SEGMENTATION_NODULE_SMOOTHING_SIGMA_MM,
                smoothing_threshold=SEGMENTATION_SMOOTHING_THRESHOLD,
                device=reconstruction_device(),
            )
        volume = processed_volume
        postprocessing.update(
            closing_radius_mm=SEGMENTATION_CLOSING_RADIUS_MM,
            smoothing_sigma_mm=SEGMENTATION_SMOOTHING_SIGMA_MM,
            nodule_smoothing_sigma_mm=SEGMENTATION_NODULE_SMOOTHING_SIGMA_MM,
            smoothing_threshold=SEGMENTATION_SMOOTHING_THRESHOLD,
            classes=class_report,
        )
        for item in class_report:
            if item["class_id"] == 1:
                # Final count: the largest component with the nodules cut out of it.
                steps = (f"{item['components_after_closing']} after closing -> 1 largest kept -> "
                         f"{item['components_after']} final (nodules cut out)")
            else:  # nodules: no closing, no component selection
                steps = f"{item['components_after']} final"
            print(
                f"[MASK POSTPROCESS] class={item['class_id']}: "
                f"components {item['components_before']} -> {steps}; "
                f"voxels {item['voxels_before']} -> {item['voxels_after']}"
                + (f"; {item['voxels_outside_thyroid_removed']} voxels outside the thyroid removed"
                   if "voxels_outside_thyroid_removed" in item else "")
            )
    save_reconstruction_npz(
        output_npz,
        volume,
        weights,
        voxel,
        origin,
        METHOD,
        extra={
            "max_plane_dist": saved_max_plane_dist(),
            "content_type": np.array("segmentation_labels"),
            "classes": np.unique(volume),
            "segmentation_postprocessing": np.array(json.dumps(postprocessing)),
        },
    )
    return output_npz
