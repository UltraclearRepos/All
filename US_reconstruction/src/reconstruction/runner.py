from pathlib import Path
import json

import numpy as np

from config import (
    BACKGROUND_THRESHOLD,
    DISTANCE_EPS,
    DISTANCE_POWER,
    DWR_DISTANCE_EPS,
    DWR_DISTANCE_POWER,
    DWR_INTERP,
    DWR_N_NEAREST,
    IMAGE_KEY,
    N_NEAREST,
    INTENSITY_RECONSTRUCTION_METHODS,
    SPLINE_ORDER,
    VNN_MEAN_N_NEAREST,
)
from config_orchestrator import (
    CENTER,
    CHUNK_PIXELS,
    DEVICE,
    RECONSTRUCTION_MAX_PLANE_DISTANCE_MM,
    PIXEL_SPACING,
    SEGMENTATION_RECONSTRUCTION_METHOD,
    SEGMENTATION_POSTPROCESS_ENABLED,
    SEGMENTATION_CLOSING_RADIUS_MM,
    SEGMENTATION_SMOOTHING_SIGMA_MM,
    SEGMENTATION_NODULE_SMOOTHING_SIGMA_MM,
    SEGMENTATION_SMOOTHING_THRESHOLD,
    VOXEL_SIZE,
)
from src.data_loading.sweep import load_sweep_h5
from src.reconstruction.bspline import reconstruct_bspline_for_file
from src.reconstruction.common import save_reconstruction_npz
from src.reconstruction.vnn import (
    reconstruct_voxel_nearest_for_file,
    voxel_nearest_reconstruct_torch,
)
from src.reconstruction.vnn_distance_weighted import reconstruct_distance_weighted_for_file
from src.reconstruction.vnn_mean import reconstruct_voxel_nearest_mean_for_file
from src.reconstruction.voxel_size import resolve_voxel_size
from src.utils.paths import (
    intensity_reconstruction_dir,
    prepared_sweep_path,
    segmentation_path,
    segmentation_reconstruction_dir,
)
from src.utils.logging import log_io, timed_stage


METHODS = {
    "bspline": reconstruct_bspline_for_file,
    "voxel_nearest": reconstruct_voxel_nearest_for_file,
    "voxel_nearest_mean": reconstruct_voxel_nearest_mean_for_file,
    "distance_weighted": reconstruct_distance_weighted_for_file,
}


def normalize_list(values):
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    return list(values)


def reconstruct_file_with_method(path, out_dir, method, voxel=VOXEL_SIZE):
    fn = METHODS[method]
    common = dict(
        path=path,
        out_root=out_dir,
        voxel=voxel,
        pixel_spacing=PIXEL_SPACING,
        background_threshold=BACKGROUND_THRESHOLD,
        center=CENTER,
        chunk_pixels=CHUNK_PIXELS,
        image_key=IMAGE_KEY,
        device_str=DEVICE,
        max_plane_dist=RECONSTRUCTION_MAX_PLANE_DISTANCE_MM,
    )
    if method == "bspline":
        common.update(
            n_nearest=N_NEAREST,
            spline_order=SPLINE_ORDER,
            distance_eps=DISTANCE_EPS,
            distance_power=DISTANCE_POWER,
        )
    elif method == "voxel_nearest_mean":
        common["n_nearest"] = VNN_MEAN_N_NEAREST
    elif method == "distance_weighted":
        common.update(
            n_nearest=DWR_N_NEAREST,
            distance_power=DWR_DISTANCE_POWER,
            distance_eps=DWR_DISTANCE_EPS,
            interp=DWR_INTERP,
        )
    fn(**common)


def reconstruct_intensity_case(
    case_name,
    methods=None,
):
    input_h5 = prepared_sweep_path(case_name)
    voxel = resolve_voxel_size(case_name, VOXEL_SIZE)
    outputs = []
    for method in normalize_list(methods or INTENSITY_RECONSTRUCTION_METHODS):
        out_dir = intensity_reconstruction_dir(case_name, method)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_io(
            f"RECONSTRUCTION intensity/{method}",
            {"sweep": input_h5},
            {"volume": out_dir / "volume.npz"},
        )
        reconstruct_file_with_method(input_h5, out_dir, method, voxel=voxel)
        generated_npz = out_dir / f"{input_h5.stem}.npz"
        output_npz = out_dir / "volume.npz"
        generated_npz.replace(output_npz)
        outputs.append(output_npz)
    return outputs


def reconstruct_segmentation_case(
    case_name,
    model_name=None,
    method=SEGMENTATION_RECONSTRUCTION_METHOD,
):
    out_dir = segmentation_reconstruction_dir(case_name, model_name, method)
    return reconstruct_segmentation_file(
        segmentation_path(case_name, model_name),
        out_dir / "labels.npz",
        voxel=resolve_voxel_size(case_name, VOXEL_SIZE),
        model_name=model_name,
        method=method,
    )


def reconstruct_segmentation_file(
    input_h5,
    output_npz,
    voxel=VOXEL_SIZE,
    model_name=None,
    method=SEGMENTATION_RECONSTRUCTION_METHOD,
):
    """2D labels with poses (labels.h5) -> 3D labels.npz, independent of case folders."""
    if method != "voxel_nearest":
        raise ValueError("Multiclass labels must use method='voxel_nearest'")
    if voxel is None:
        raise ValueError("voxel size must be given when no GT case folder is used")

    output_npz = Path(output_npz)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    labels, poses, (sx, sy), _ = load_sweep_h5(input_h5, image_key="labels")
    if PIXEL_SPACING is not None:
        sx, sy = PIXEL_SPACING

    log_io(
        f"RECONSTRUCTION segmentation/{method}",
        {"labels 2D": input_h5},
        {"labels 3D": output_npz},
    )
    volume, weights, origin, voxel = voxel_nearest_reconstruct_torch(
        img=labels,
        Ts=poses,
        sx=sx,
        sy=sy,
        origin=None,
        voxel=voxel,
        background_threshold=None,
        center=CENTER,
        chunk_pixels=CHUNK_PIXELS,
        binary_input=False,
        device_str=DEVICE,
        max_plane_dist=RECONSTRUCTION_MAX_PLANE_DISTANCE_MM,
    )
    volume = np.rint(volume).astype(np.uint16)
    postprocessing = {"enabled": bool(SEGMENTATION_POSTPROCESS_ENABLED)}
    if SEGMENTATION_POSTPROCESS_ENABLED:
        from src.reconstruction.mask_postprocessing import postprocess_segmentation_labels

        with timed_stage(f"SEGMENTATION POSTPROCESS {Path(input_h5).name}/{model_name}"):
            processed_volume, class_report = postprocess_segmentation_labels(
                volume,
                spacing_zyx=np.asarray(voxel)[::-1],
                closing_radius_mm=SEGMENTATION_CLOSING_RADIUS_MM,
                smoothing_sigma_mm=SEGMENTATION_SMOOTHING_SIGMA_MM,
                nodule_smoothing_sigma_mm=SEGMENTATION_NODULE_SMOOTHING_SIGMA_MM,
                smoothing_threshold=SEGMENTATION_SMOOTHING_THRESHOLD,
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
            print(
                f"[MASK POSTPROCESS] class={item['class_id']}: "
                f"components {item['components_before']} -> "
                f"{item['components_after_closing']} after closing -> "
                f"{item['components_after']} final; "
                f"voxels {item['voxels_before']} -> {item['voxels_after']}"
            )
    save_reconstruction_npz(
        output_npz,
        volume,
        weights,
        voxel,
        origin,
        method,
        extra={
            "max_plane_dist": np.float32(
                -1.0 if RECONSTRUCTION_MAX_PLANE_DISTANCE_MM is None
                else RECONSTRUCTION_MAX_PLANE_DISTANCE_MM
            ),
            "content_type": np.array("segmentation_labels"),
            "model_name": np.array(model_name),
            "classes": np.unique(volume),
            "segmentation_postprocessing": np.array(json.dumps(postprocessing)),
        },
    )
    return output_npz


def reconstruct_intensity_cases(case_names, methods=None):
    return [
        output
        for case_name in normalize_list(case_names)
        for output in reconstruct_intensity_case(
            case_name, methods
        )
    ]


def reconstruct_segmentation_cases(
    case_names,
    model_name,
    method=SEGMENTATION_RECONSTRUCTION_METHOD,
):
    return [
        reconstruct_segmentation_case(
            case_name, model_name, method
        )
        for case_name in normalize_list(case_names)
    ]
