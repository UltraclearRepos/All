"""
Reconstruction algorithms for multi-point source experiments.
"""

from time import perf_counter

import numpy as np
import torch

from common.geometry import EPS, points_in_search_cylinder
from reconstruction_objective import (
    build_system_matrix_torch,
    predict_counts_from_activity,
)


TORCH_DTYPE = torch.float32


def to_tensor(array, device):
    """Move numeric data to the Torch device used by ML-EM."""
    return torch.as_tensor(array, dtype=TORCH_DTYPE, device=device)


def tensor_to_float(value):
    """Convert a scalar Torch tensor to a plain Python float."""
    return float(value.detach().cpu().item())


def tensor_to_numpy(array):
    """Copy a Torch tensor back to NumPy for plotting and metrics."""
    return array.detach().cpu().numpy()


def synchronize_if_cuda(device):
    """Wait for queued CUDA work so timing reflects finished GPU operations."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def poisson_negative_log_likelihood_torch(counts, mean_counts):
    """Poisson negative log-likelihood computed in Torch."""
    mean_counts = torch.clamp(mean_counts, min=EPS)
    return tensor_to_float(torch.sum(mean_counts - counts * torch.log(mean_counts)))


def get_cuda_device():
    """Return the CUDA device used by ML-EM, or fail loudly if Torch cannot use CUDA."""
    if not torch.cuda.is_available():
        cuda_build = torch.version.cuda
        raise RuntimeError(
            "ML-EM is configured to run on CUDA, but PyTorch cannot see a CUDA device. "
            f"Installed torch version: {torch.__version__}; torch CUDA build: {cuda_build}. "
            "Install a CUDA-enabled PyTorch build and make sure the NVIDIA driver/GPU is visible."
        )
    return torch.device("cuda")


def reconstruct_sources(
    counts,
    geometry,
    rotations,
    translations,
    assumed_backgrounds,
    assumed_channel_scales,
    assumed_distance_power,
    trajectory_center,
    search_radius,
    cylinder_height,
    assumed_angular_peak_angle_deg=0.0,
    assumed_angular_width_deg=None,
    assumed_collimator_half_angle_deg=None,
    assumed_collimator_edge_width_deg=3.0,
    assumed_collimator_leakage=0.0,
    assumed_skin_thickness_cm=0.0,
    assumed_skin_mu_per_cm=0.0,
    assumed_detector_intrinsic_efficiency=1.0,
    method="mlem",
    voxel_size_cm=1.0,
    num_iterations=40,
    history_interval=5,
    reconstruction_priors=None,
    bsrem_num_subsets=8,
    bsrem_relaxation_initial=1.0,
    bsrem_relaxation_decay=0.01,
    bsrem_relaxation_power=1.0,
    candidate_grid_override=None,
    initial_activity=None,
    prior_scales=None,
):
    """
    Run one multi-source reconstruction method using a plain if/elif dispatcher.

    prior_scales overrides the automatic prior normalization (used by the
    threshold refinement pass to keep the scales of the initial pass).
    """
    method = method.strip().lower().replace("-", "_")

    if method in ("mlem", "ml_em"):
        result = mlem_reconstruction(
            counts=counts,
            geometry=geometry,
            rotations=rotations,
            translations=translations,
            assumed_backgrounds=assumed_backgrounds,
            assumed_channel_scales=assumed_channel_scales,
            assumed_distance_power=assumed_distance_power,
            assumed_angular_peak_angle_deg=assumed_angular_peak_angle_deg,
            assumed_angular_width_deg=assumed_angular_width_deg,
            assumed_collimator_half_angle_deg=assumed_collimator_half_angle_deg,
            assumed_collimator_edge_width_deg=assumed_collimator_edge_width_deg,
            assumed_collimator_leakage=assumed_collimator_leakage,
            assumed_skin_thickness_cm=assumed_skin_thickness_cm,
            assumed_skin_mu_per_cm=assumed_skin_mu_per_cm,
            assumed_detector_intrinsic_efficiency=assumed_detector_intrinsic_efficiency,
            trajectory_center=trajectory_center,
            search_radius=search_radius,
            cylinder_height=cylinder_height,
            voxel_size_cm=voxel_size_cm,
            num_iterations=num_iterations,
            history_interval=history_interval,
            candidate_grid_override=candidate_grid_override,
            initial_activity=initial_activity,
        )
        result["method"] = "mlem"
        return result

    if method in ("map_em", "map"):
        result = mapem_reconstruction(
            counts=counts,
            geometry=geometry,
            rotations=rotations,
            translations=translations,
            assumed_backgrounds=assumed_backgrounds,
            assumed_channel_scales=assumed_channel_scales,
            assumed_distance_power=assumed_distance_power,
            assumed_angular_peak_angle_deg=assumed_angular_peak_angle_deg,
            assumed_angular_width_deg=assumed_angular_width_deg,
            assumed_collimator_half_angle_deg=assumed_collimator_half_angle_deg,
            assumed_collimator_edge_width_deg=assumed_collimator_edge_width_deg,
            assumed_collimator_leakage=assumed_collimator_leakage,
            assumed_skin_thickness_cm=assumed_skin_thickness_cm,
            assumed_skin_mu_per_cm=assumed_skin_mu_per_cm,
            assumed_detector_intrinsic_efficiency=assumed_detector_intrinsic_efficiency,
            trajectory_center=trajectory_center,
            search_radius=search_radius,
            cylinder_height=cylinder_height,
            voxel_size_cm=voxel_size_cm,
            num_iterations=num_iterations,
            history_interval=history_interval,
            reconstruction_priors=reconstruction_priors,
            candidate_grid_override=candidate_grid_override,
            initial_activity=initial_activity,
            prior_scales=prior_scales,
        )
        result["method"] = "map_em"
        return result

    if method == "bsrem":
        result = bsrem_reconstruction(
            counts=counts,
            geometry=geometry,
            rotations=rotations,
            translations=translations,
            assumed_backgrounds=assumed_backgrounds,
            assumed_channel_scales=assumed_channel_scales,
            assumed_distance_power=assumed_distance_power,
            assumed_angular_peak_angle_deg=assumed_angular_peak_angle_deg,
            assumed_angular_width_deg=assumed_angular_width_deg,
            assumed_collimator_half_angle_deg=assumed_collimator_half_angle_deg,
            assumed_collimator_edge_width_deg=assumed_collimator_edge_width_deg,
            assumed_collimator_leakage=assumed_collimator_leakage,
            assumed_skin_thickness_cm=assumed_skin_thickness_cm,
            assumed_skin_mu_per_cm=assumed_skin_mu_per_cm,
            assumed_detector_intrinsic_efficiency=assumed_detector_intrinsic_efficiency,
            trajectory_center=trajectory_center,
            search_radius=search_radius,
            cylinder_height=cylinder_height,
            voxel_size_cm=voxel_size_cm,
            num_iterations=num_iterations,
            history_interval=history_interval,
            reconstruction_priors=reconstruction_priors,
            num_subsets=bsrem_num_subsets,
            relaxation_initial=bsrem_relaxation_initial,
            relaxation_decay=bsrem_relaxation_decay,
            relaxation_power=bsrem_relaxation_power,
            candidate_grid_override=candidate_grid_override,
            initial_activity=initial_activity,
            prior_scales=prior_scales,
        )
        result["method"] = "bsrem"
        return result

    raise ValueError(
        f"Unknown multi-source reconstruction method '{method}'. "
        "Use: mlem, map_em, bsrem."
    )


def make_candidate_grid(
    trajectory_center,
    search_radius,
    cylinder_height,
    voxel_size_cm,
):
    """Create candidate source positions inside the cylindrical search volume."""
    return make_candidate_grid_data(
        trajectory_center=trajectory_center,
        search_radius=search_radius,
        cylinder_height=cylinder_height,
        voxel_size_cm=voxel_size_cm,
    )["candidate_positions"]


def make_candidate_grid_data(
    trajectory_center,
    search_radius,
    cylinder_height,
    voxel_size_cm,
):
    """Create candidate source positions and regular-grid metadata for a cylinder."""
    trajectory_center = np.asarray(trajectory_center, dtype=float)
    search_radius = float(search_radius)
    cylinder_height = float(cylinder_height)
    voxel_size_cm = float(voxel_size_cm)
    if search_radius <= 0.0:
        raise ValueError("search_radius must be > 0.")
    if cylinder_height <= 0.0:
        raise ValueError("cylinder_height must be > 0.")
    if voxel_size_cm <= 0.0:
        raise ValueError("voxel_size_cm must be > 0.")

    half_height = 0.5 * cylinder_height
    search_min = trajectory_center + np.array([-search_radius, -search_radius, -half_height])
    search_max = trajectory_center + np.array([search_radius, search_radius, half_height])
    xs = np.arange(search_min[0], search_max[0] + 0.5 * voxel_size_cm, voxel_size_cm)
    ys = np.arange(search_min[1], search_max[1] + 0.5 * voxel_size_cm, voxel_size_cm)
    zs = np.arange(search_min[2], search_max[2] + 0.5 * voxel_size_cm, voxel_size_cm)

    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")
    all_positions = np.stack([grid_x, grid_y, grid_z], axis=-1).reshape(-1, 3)
    inside = points_in_search_cylinder(
        points=all_positions,
        trajectory_center=trajectory_center,
        search_radius=search_radius,
        cylinder_height=cylinder_height,
    )
    candidate_positions = all_positions[inside]
    if len(candidate_positions) == 0:
        raise ValueError("No candidate voxels are inside the cylindrical search volume.")
    return {
        "candidate_positions": candidate_positions,
        "candidate_flat_indices": np.flatnonzero(inside).astype(np.int64),
        "grid_shape": (len(xs), len(ys), len(zs)),
        "voxel_size_cm": voxel_size_cm,
    }


def resolve_candidate_grid(
    trajectory_center,
    search_radius,
    cylinder_height,
    voxel_size_cm,
    candidate_grid_override=None,
):
    """Return either a fresh full candidate grid or a validated caller-provided subset."""
    if candidate_grid_override is None:
        return make_candidate_grid_data(
            trajectory_center=trajectory_center,
            search_radius=search_radius,
            cylinder_height=cylinder_height,
            voxel_size_cm=voxel_size_cm,
        )

    required_keys = (
        "candidate_positions",
        "candidate_flat_indices",
        "grid_shape",
        "voxel_size_cm",
    )
    missing = [key for key in required_keys if key not in candidate_grid_override]
    if missing:
        raise KeyError(f"candidate_grid_override missing keys: {missing}")

    candidate_positions = np.asarray(
        candidate_grid_override["candidate_positions"],
        dtype=float,
    )
    candidate_flat_indices = np.asarray(
        candidate_grid_override["candidate_flat_indices"],
        dtype=np.int64,
    )
    if candidate_positions.ndim != 2 or candidate_positions.shape[1] != 3:
        raise ValueError("candidate_grid_override candidate_positions must have shape (N, 3).")
    if candidate_flat_indices.shape != (len(candidate_positions),):
        raise ValueError("candidate_grid_override candidate_flat_indices must match candidate_positions.")
    if len(candidate_positions) == 0:
        raise ValueError("candidate_grid_override must contain at least one candidate voxel.")

    return {
        **dict(candidate_grid_override),
        "candidate_positions": candidate_positions,
        "candidate_flat_indices": candidate_flat_indices,
        "grid_shape": tuple(int(value) for value in candidate_grid_override["grid_shape"]),
        "voxel_size_cm": float(candidate_grid_override["voxel_size_cm"]),
    }


def initialize_activity_tensor(initial_activity, candidate_positions, initial_activity_value, device):
    """Create the reconstruction activity tensor, optionally from a caller-provided start."""
    if initial_activity is None:
        return torch.full(
            (len(candidate_positions),),
            max(float(initial_activity_value), EPS),
            dtype=TORCH_DTYPE,
            device=device,
        )

    initial_activity = torch.as_tensor(initial_activity, dtype=TORCH_DTYPE, device=device)
    if initial_activity.shape != (len(candidate_positions),):
        raise ValueError("initial_activity must match the candidate voxel count.")
    return torch.clamp(initial_activity, min=EPS).clone()


def make_threshold_refinement_grid(
    result,
    threshold_fraction,
    padding_cm,
    min_component_voxels=1,
    min_total_activity_fraction=0.0,
):
    """Build a candidate-grid subset from thresholded reconstructed activity."""
    from metrics import find_activity_components

    activity = np.maximum(np.asarray(result["activity"], dtype=float), 0.0)
    candidate_positions = np.asarray(result["candidate_positions"], dtype=float)
    if len(activity) == 0 or float(np.max(activity)) <= 0.0:
        return None

    threshold_fraction = float(threshold_fraction)
    components = find_activity_components(
        activity=activity,
        candidate_positions=candidate_positions,
        candidate_flat_indices=result["candidate_flat_indices"],
        grid_shape=result["grid_shape"],
        threshold_fraction=threshold_fraction,
        min_component_voxels=min_component_voxels,
        min_total_activity_fraction=min_total_activity_fraction,
    )
    support_mask = np.zeros(len(activity), dtype=bool)
    for component in components:
        support_mask[np.asarray(component["indices"], dtype=np.int64)] = True
    if not np.any(support_mask):
        return None

    padding_cm = float(padding_cm)
    if padding_cm > 0.0:
        active_positions = candidate_positions[support_mask]
        padded_mask = np.zeros(len(candidate_positions), dtype=bool)
        padding_squared = padding_cm * padding_cm
        chunk_size = 2048
        for start in range(0, len(candidate_positions), chunk_size):
            stop = min(start + chunk_size, len(candidate_positions))
            squared_distances = np.sum(
                (
                    candidate_positions[start:stop, np.newaxis, :]
                    - active_positions[np.newaxis, :, :]
                )
                ** 2,
                axis=2,
            )
            padded_mask[start:stop] = np.any(squared_distances <= padding_squared, axis=1)
        support_mask = padded_mask

    support_indices = np.flatnonzero(support_mask).astype(np.int64)
    return {
        "candidate_positions": candidate_positions[support_indices].copy(),
        "candidate_flat_indices": np.asarray(
            result["candidate_flat_indices"],
            dtype=np.int64,
        )[support_indices].copy(),
        "grid_shape": tuple(result["grid_shape"]),
        "voxel_size_cm": float(result["voxel_size_cm"]),
        "source_candidate_indices": support_indices,
        "threshold_fraction": threshold_fraction,
        "padding_cm": padding_cm,
        "min_component_voxels": int(min_component_voxels),
        "min_total_activity_fraction": float(min_total_activity_fraction),
    }


def combine_reconstruction_timings(initial_result, refinement_result):
    """Merge initial and refinement timing dictionaries for summary printing."""
    initial_timings = dict(initial_result.get("timings", {}))
    refinement_timings = dict(refinement_result.get("timings", {}))
    combined = dict(initial_timings)
    for key, value in refinement_timings.items():
        combined[f"refinement_{key}"] = value

    for key in ("system_matrix_seconds", "transfer_seconds"):
        combined[key] = float(initial_timings.get(key, 0.0)) + float(
            refinement_timings.get(key, 0.0)
        )

    for key in (
        "mlem_iterations_seconds",
        "mapem_iterations_seconds",
        "bsrem_iterations_seconds",
    ):
        total = float(initial_timings.get(key, 0.0)) + float(
            refinement_timings.get(key, 0.0)
        )
        if total > 0.0:
            combined[key] = total
    return combined


def expand_threshold_refinement_result(initial_result, refinement_result, support_grid):
    """Embed a support-only refinement result back into the full initial voxel grid."""
    support_indices = np.asarray(support_grid["source_candidate_indices"], dtype=np.int64)
    full_voxel_count = len(initial_result["candidate_positions"])

    full_activity = np.zeros(full_voxel_count, dtype=float)
    full_activity[support_indices] = np.asarray(refinement_result["activity"], dtype=float)

    refined_activity_history = []
    for activity_snapshot in refinement_result["activity_history"]:
        full_snapshot = np.zeros(full_voxel_count, dtype=float)
        full_snapshot[support_indices] = np.asarray(activity_snapshot, dtype=float)
        refined_activity_history.append(full_snapshot)

    iteration_offset = 0
    if initial_result.get("history"):
        iteration_offset = int(initial_result["history"][-1].get("iteration", 0))
    refined_history = []
    for history_item in refinement_result["history"]:
        item = dict(history_item)
        item["iteration"] = float(iteration_offset + int(history_item.get("iteration", 0)))
        item["stage"] = "threshold_refinement"
        refined_history.append(item)

    expanded = dict(refinement_result)
    expanded.update(
        {
            "candidate_positions": np.asarray(initial_result["candidate_positions"]).copy(),
            "candidate_flat_indices": np.asarray(initial_result["candidate_flat_indices"]).copy(),
            "grid_shape": tuple(initial_result["grid_shape"]),
            "voxel_size_cm": float(initial_result["voxel_size_cm"]),
            "activity": full_activity,
            "activity_history": [
                np.asarray(snapshot, dtype=float).copy()
                for snapshot in initial_result["activity_history"]
            ]
            + refined_activity_history,
            "history": [dict(item) for item in initial_result["history"]] + refined_history,
            "system_matrix": np.asarray(initial_result["system_matrix"]).copy(),
            "timings": combine_reconstruction_timings(initial_result, refinement_result),
            "threshold_refinement": {
                "enabled": True,
                "support_voxel_count": int(len(support_indices)),
                "full_voxel_count": int(full_voxel_count),
                "threshold_fraction": float(support_grid["threshold_fraction"]),
                "padding_cm": float(support_grid["padding_cm"]),
                "min_component_voxels": int(support_grid["min_component_voxels"]),
                "min_total_activity_fraction": float(
                    support_grid["min_total_activity_fraction"]
                ),
                "method": str(refinement_result.get("method", "unknown")),
            },
        }
    )
    return expanded


def refine_thresholded_reconstruction(
    initial_result,
    counts,
    geometry,
    rotations,
    translations,
    assumed_backgrounds,
    assumed_channel_scales,
    assumed_distance_power,
    trajectory_center,
    search_radius,
    cylinder_height,
    threshold_fraction,
    padding_cm=0.0,
    min_component_voxels=1,
    min_total_activity_fraction=0.0,
    assumed_angular_peak_angle_deg=0.0,
    assumed_angular_width_deg=None,
    assumed_collimator_half_angle_deg=None,
    assumed_collimator_edge_width_deg=3.0,
    assumed_collimator_leakage=0.0,
    assumed_skin_thickness_cm=0.0,
    assumed_skin_mu_per_cm=0.0,
    assumed_detector_intrinsic_efficiency=1.0,
    method="same",
    voxel_size_cm=1.0,
    num_iterations=50,
    history_interval=10,
    reconstruction_priors=None,
    bsrem_num_subsets=8,
    bsrem_relaxation_initial=1.0,
    bsrem_relaxation_decay=0.01,
    bsrem_relaxation_power=1.0,
):
    """Run a second reconstruction pass only on thresholded support voxels."""
    support_grid = make_threshold_refinement_grid(
        result=initial_result,
        threshold_fraction=threshold_fraction,
        padding_cm=padding_cm,
        min_component_voxels=min_component_voxels,
        min_total_activity_fraction=min_total_activity_fraction,
    )
    if support_grid is None:
        refined = dict(initial_result)
        refined["threshold_refinement"] = {
            "enabled": False,
            "reason": "no voxels above threshold",
        }
        return refined

    method = str(method).strip().lower()
    if method == "same":
        method = str(initial_result.get("method", "bsrem"))

    support_indices = support_grid["source_candidate_indices"]
    refinement_result = reconstruct_sources(
        counts=counts,
        geometry=geometry,
        rotations=rotations,
        translations=translations,
        assumed_backgrounds=assumed_backgrounds,
        assumed_channel_scales=assumed_channel_scales,
        assumed_distance_power=assumed_distance_power,
        assumed_angular_peak_angle_deg=assumed_angular_peak_angle_deg,
        assumed_angular_width_deg=assumed_angular_width_deg,
        assumed_collimator_half_angle_deg=assumed_collimator_half_angle_deg,
        assumed_collimator_edge_width_deg=assumed_collimator_edge_width_deg,
        assumed_collimator_leakage=assumed_collimator_leakage,
        assumed_skin_thickness_cm=assumed_skin_thickness_cm,
        assumed_skin_mu_per_cm=assumed_skin_mu_per_cm,
        assumed_detector_intrinsic_efficiency=assumed_detector_intrinsic_efficiency,
        trajectory_center=trajectory_center,
        search_radius=search_radius,
        cylinder_height=cylinder_height,
        method=method,
        voxel_size_cm=voxel_size_cm,
        num_iterations=num_iterations,
        history_interval=history_interval,
        reconstruction_priors=reconstruction_priors,
        bsrem_num_subsets=bsrem_num_subsets,
        bsrem_relaxation_initial=bsrem_relaxation_initial,
        bsrem_relaxation_decay=bsrem_relaxation_decay,
        bsrem_relaxation_power=bsrem_relaxation_power,
        candidate_grid_override=support_grid,
        initial_activity=initial_result["activity"][support_indices],
        prior_scales=initial_result.get("prior_scales"),
    )
    refinement_result["method"] = method
    return expand_threshold_refinement_result(
        initial_result=initial_result,
        refinement_result=refinement_result,
        support_grid=support_grid,
    )


def candidate_activity_volume(
    activity,
    candidate_flat_indices,
    grid_shape,
    device,
):
    """Return dense activity and candidate mask volumes for sparse candidate voxels."""
    flat_indices = torch.as_tensor(candidate_flat_indices, dtype=torch.long, device=device)
    num_grid_points = int(np.prod(grid_shape))
    activity_flat = torch.zeros(num_grid_points, dtype=TORCH_DTYPE, device=device)
    mask_flat = torch.zeros(num_grid_points, dtype=TORCH_DTYPE, device=device)
    activity_flat[flat_indices] = activity
    mask_flat[flat_indices] = 1.0

    return flat_indices, activity_flat.view(*grid_shape), mask_flat.view(*grid_shape)


def l1_prior_gradient(activity):
    """Return L1 sparsity prior gradient for candidate voxels."""
    return torch.ones_like(activity)


def tv_neighbor_prior_gradient(
    activity,
    candidate_flat_indices,
    grid_shape,
    device,
    epsilon=1e-3,
):
    """Return six-neighbor smoothed total-variation prior gradient for candidate voxels."""
    epsilon = float(epsilon)
    if epsilon <= 0.0:
        raise ValueError("TV prior epsilon must be > 0.")

    flat_indices, volume, mask = candidate_activity_volume(
        activity=activity,
        candidate_flat_indices=candidate_flat_indices,
        grid_shape=grid_shape,
        device=device,
    )
    gradient_volume = torch.zeros_like(volume)

    def add_tv_edge_gradient(left_slices, right_slices):
        left = volume[left_slices]
        right = volume[right_slices]
        difference = left - right
        denominator = torch.sqrt(difference * difference + epsilon * epsilon)
        left_gradient = difference / torch.clamp(denominator, min=EPS)
        valid = mask[left_slices] * mask[right_slices]

        gradient_volume[left_slices] = gradient_volume[left_slices] + left_gradient * valid
        gradient_volume[right_slices] = gradient_volume[right_slices] - left_gradient * valid

    add_tv_edge_gradient((slice(0, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None)))
    add_tv_edge_gradient((slice(None), slice(0, -1), slice(None)), (slice(None), slice(1, None), slice(None)))
    add_tv_edge_gradient((slice(None), slice(None), slice(0, -1)), (slice(None), slice(None), slice(1, None)))

    return gradient_volume.reshape(-1)[flat_indices]


def compute_prior_scales(sensitivity, initial_activity_value):
    """
    Scales that make prior settings independent of units and source strength.

    sensitivity_scale: mean voxel sensitivity (sum of H over all known rows).
        The data term of the update grows with H, so beta is multiplied by
        this value. Units, calibration, efficiency, number of measurements and
        measurement time then no longer change the prior strength.
    activity_scale: activity of a uniform map that would explain all counts
        above background. The TV epsilon threshold is multiplied by this value,
        so it is always a fraction of the typical activity level.
    """
    return {
        "sensitivity_scale": float(torch.mean(sensitivity)),
        "activity_scale": max(float(initial_activity_value), EPS),
    }


def compute_reconstruction_prior_gradient(
    activity,
    candidate_grid,
    reconstruction_priors,
    device,
    prior_scales=None,
):
    """
    Return summed one-step-late reconstruction prior gradients from config dictionaries.

    Prior "beta" and TV "epsilon" are relative (normalized) values:
        effective beta    = beta * prior_scales["sensitivity_scale"]
        effective epsilon = epsilon * prior_scales["activity_scale"]
    """
    if not reconstruction_priors:
        return torch.zeros_like(activity)

    prior_scales = prior_scales or {}
    sensitivity_scale = float(prior_scales.get("sensitivity_scale", 1.0))
    activity_scale = float(prior_scales.get("activity_scale", 1.0))

    gradient = torch.zeros_like(activity)
    for prior in reconstruction_priors:
        prior_type = str(prior.get("type", "")).strip().lower()

        beta = float(prior.get("beta", 0.0))
        if beta < 0.0:
            raise ValueError("Reconstruction prior beta must be >= 0.")
        if beta == 0.0:
            continue
        effective_beta = beta * sensitivity_scale

        if prior_type in ("l1", "sparsity"):
            gradient = gradient + effective_beta * l1_prior_gradient(activity)
        elif prior_type in ("tv", "total_variation", "compactness"):
            gradient = gradient + effective_beta * tv_neighbor_prior_gradient(
                activity=activity,
                candidate_flat_indices=candidate_grid["candidate_flat_indices"],
                grid_shape=candidate_grid["grid_shape"],
                device=device,
                epsilon=float(prior.get("epsilon", 1e-3)) * activity_scale,
            )
        else:
            raise ValueError(
                f"Unknown reconstruction prior type {prior_type!r}. "
                "Use: l1, tv."
            )

    return gradient


def make_measurement_row_subsets(counts_shape, num_subsets, device):
    """Split flattened H rows into measurement-based subsets."""
    if len(counts_shape) != 2:
        raise ValueError("counts must be a 2D array: measurements x channels.")

    num_measurements, num_channels = counts_shape
    num_subsets = int(num_subsets)
    if num_subsets <= 0:
        raise ValueError("BSREM num_subsets must be > 0.")
    num_subsets = min(num_subsets, int(num_measurements))

    channel_offsets = np.arange(int(num_channels), dtype=np.int64)
    subsets = []
    for subset_index in range(num_subsets):
        measurement_indices = np.arange(subset_index, int(num_measurements), num_subsets)
        row_indices = (
            measurement_indices[:, np.newaxis] * int(num_channels)
            + channel_offsets[np.newaxis, :]
        ).reshape(-1)
        subsets.append(
            {
                "measurement_count": int(len(measurement_indices)),
                "row_indices": torch.as_tensor(row_indices, dtype=torch.long, device=device),
            }
        )
    return subsets


def mlem_reconstruction(
    counts,
    geometry,
    rotations,
    translations,
    assumed_backgrounds,
    assumed_channel_scales,
    assumed_distance_power,
    trajectory_center,
    search_radius,
    cylinder_height,
    assumed_angular_peak_angle_deg=0.0,
    assumed_angular_width_deg=None,
    assumed_collimator_half_angle_deg=None,
    assumed_collimator_edge_width_deg=3.0,
    assumed_collimator_leakage=0.0,
    assumed_skin_thickness_cm=0.0,
    assumed_skin_mu_per_cm=0.0,
    assumed_detector_intrinsic_efficiency=1.0,
    voxel_size_cm=1.0,
    num_iterations=40,
    history_interval=5,
    candidate_grid_override=None,
    initial_activity=None,
):
    """
    Reconstruct a voxel activity map with ML-EM.

    Model:
        counts ~= background + H @ activity

    The main ML-EM result is the full activity map.
    """
    candidate_grid = resolve_candidate_grid(
        trajectory_center=trajectory_center,
        search_radius=search_radius,
        cylinder_height=cylinder_height,
        voxel_size_cm=voxel_size_cm,
        candidate_grid_override=candidate_grid_override,
    )
    candidate_positions = candidate_grid["candidate_positions"]
    device = get_cuda_device()
    system_matrix_start_time = perf_counter()
    system_matrix_tensor = build_system_matrix_torch(  # system_matrix is H: rows are flattened measurement/channel pairs, columns are voxels.
        candidate_positions=candidate_positions,       # H[row, voxel] says how much one unit of activity in that voxel would add to that detector count for specific measurement and specific channel.
        geometry=geometry,
        rotations=rotations,
        translations=translations,
        assumed_channel_scales=assumed_channel_scales,
        assumed_distance_power=assumed_distance_power,
        assumed_angular_peak_angle_deg=assumed_angular_peak_angle_deg,
        assumed_angular_width_deg=assumed_angular_width_deg,
        assumed_collimator_half_angle_deg=assumed_collimator_half_angle_deg,
        assumed_collimator_edge_width_deg=assumed_collimator_edge_width_deg,
        assumed_collimator_leakage=assumed_collimator_leakage,
        assumed_skin_thickness_cm=assumed_skin_thickness_cm,
        assumed_skin_mu_per_cm=assumed_skin_mu_per_cm,
        assumed_detector_intrinsic_efficiency=assumed_detector_intrinsic_efficiency,
        device=device,
        dtype=TORCH_DTYPE,
    )
    synchronize_if_cuda(device)
    system_matrix_elapsed_seconds = perf_counter() - system_matrix_start_time

    transfer_start_time = perf_counter()
    torch_device_name = str(device)
    counts_flat = to_tensor(np.asarray(counts, dtype=float).ravel(), device)
    backgrounds_flat = to_tensor(
        np.broadcast_to(assumed_backgrounds, counts.shape).astype(float).ravel(),
        device,
    )
    synchronize_if_cuda(device)
    transfer_elapsed_seconds = perf_counter() - transfer_start_time
    
    sensitivity = torch.sum(system_matrix_tensor, dim=0)
    # Sensitivity tells us how much each voxel contribute to detector response, not for each measurement, but in total

    initial_signal = torch.clamp(counts_flat - backgrounds_flat, min=0.0)
    initial_activity_value = tensor_to_float(
        torch.sum(initial_signal) / torch.clamp(torch.sum(sensitivity), min=EPS)
    )
    
    activity = initialize_activity_tensor(
        initial_activity=initial_activity,
        candidate_positions=candidate_positions,
        initial_activity_value=initial_activity_value,
        device=device,
    ) # Start from a flat activity map unless the caller provides a refinement seed.
      # ML-EM will then move activity toward voxels whose H columns best explain the counts.

    history = []
    activity_history = []
    iteration_start_time = perf_counter()
    with torch.no_grad():
        for iteration in range(1, num_iterations + 1):
            
            predicted_counts = predict_counts_from_activity( # BACKGROUND + H @ ACTIVITY -> Based on each voxel's constibution to each measurement-channel pair and activity -> predicts counts for each measurement and each channel.
                backgrounds_flat=backgrounds_flat,
                system_matrix=system_matrix_tensor,
                activity=activity,
            )
            ratio = counts_flat / torch.clamp(predicted_counts, min=EPS) # Ratio tells how much error we have in each measurement-channel pair.
            denominator = sensitivity
            correction = (system_matrix_tensor.T @ ratio) / torch.clamp(denominator, min=EPS) # So crucial step. H tells us how much each voxel contribute to measurement-channel pair prediction and ratio tells us how bad prediction was.
                                                                                  # H.T @ ratio gives each voxel a response-weighted sum of measurement errors. Dividing by sensitivity normalizes it by total voxel response,
                                                                                  # so correction[voxel] becomes the H-weighted average ratio for that voxel, not just a larger sum for better-covered voxels.
            activity *= correction

            if iteration == 1 or iteration % history_interval == 0 or iteration == num_iterations:
                predicted_counts = predict_counts_from_activity(
                    backgrounds_flat=backgrounds_flat,
                    system_matrix=system_matrix_tensor,
                    activity=activity,
                )
                history.append(
                    {
                        "iteration": float(iteration),
                        "score": poisson_negative_log_likelihood_torch(
                            counts_flat,
                            predicted_counts,
                        ),
                        "total_activity": tensor_to_float(torch.sum(activity)),
                        "max_activity": tensor_to_float(torch.max(activity)),
                        "torch_device": torch_device_name,
                    }
                )
                activity_history.append(tensor_to_numpy(activity).copy())
    synchronize_if_cuda(device)
    iteration_elapsed_seconds = perf_counter() - iteration_start_time

    return {
        "candidate_positions": candidate_positions,
        "candidate_flat_indices": candidate_grid["candidate_flat_indices"].copy(),
        "grid_shape": tuple(candidate_grid["grid_shape"]),
        "voxel_size_cm": float(candidate_grid["voxel_size_cm"]),
        "activity": tensor_to_numpy(activity).copy(),
        "activity_history": [snapshot.copy() for snapshot in activity_history],
        "history": history,
        "system_matrix": tensor_to_numpy(system_matrix_tensor).copy(),
        "torch_device": torch_device_name,
        "timings": {
            "system_matrix_seconds": system_matrix_elapsed_seconds,
            "transfer_seconds": transfer_elapsed_seconds,
            "mlem_iterations_seconds": iteration_elapsed_seconds,
        },
    }


def mapem_reconstruction(
    counts,
    geometry,
    rotations,
    translations,
    assumed_backgrounds,
    assumed_channel_scales,
    assumed_distance_power,
    trajectory_center,
    search_radius,
    cylinder_height,
    assumed_angular_peak_angle_deg=0.0,
    assumed_angular_width_deg=None,
    assumed_collimator_half_angle_deg=None,
    assumed_collimator_edge_width_deg=3.0,
    assumed_collimator_leakage=0.0,
    assumed_skin_thickness_cm=0.0,
    assumed_skin_mu_per_cm=0.0,
    assumed_detector_intrinsic_efficiency=1.0,
    voxel_size_cm=1.0,
    num_iterations=40,
    history_interval=5,
    reconstruction_priors=None,
    candidate_grid_override=None,
    initial_activity=None,
    prior_scales=None,
):
    """
    Reconstruct a voxel activity map with MAP-EM.

    The likelihood term is the same Poisson model as ML-EM. Reconstruction
    priors are supplied as config dictionaries and enter the one-step-late
    denominator.
    """
    candidate_grid = resolve_candidate_grid(
        trajectory_center=trajectory_center,
        search_radius=search_radius,
        cylinder_height=cylinder_height,
        voxel_size_cm=voxel_size_cm,
        candidate_grid_override=candidate_grid_override,
    )
    candidate_positions = candidate_grid["candidate_positions"]
    device = get_cuda_device()
    system_matrix_start_time = perf_counter()
    system_matrix_tensor = build_system_matrix_torch(
        candidate_positions=candidate_positions,
        geometry=geometry,
        rotations=rotations,
        translations=translations,
        assumed_channel_scales=assumed_channel_scales,
        assumed_distance_power=assumed_distance_power,
        assumed_angular_peak_angle_deg=assumed_angular_peak_angle_deg,
        assumed_angular_width_deg=assumed_angular_width_deg,
        assumed_collimator_half_angle_deg=assumed_collimator_half_angle_deg,
        assumed_collimator_edge_width_deg=assumed_collimator_edge_width_deg,
        assumed_collimator_leakage=assumed_collimator_leakage,
        assumed_skin_thickness_cm=assumed_skin_thickness_cm,
        assumed_skin_mu_per_cm=assumed_skin_mu_per_cm,
        assumed_detector_intrinsic_efficiency=assumed_detector_intrinsic_efficiency,
        device=device,
        dtype=TORCH_DTYPE,
    )
    synchronize_if_cuda(device)
    system_matrix_elapsed_seconds = perf_counter() - system_matrix_start_time

    transfer_start_time = perf_counter()
    torch_device_name = str(device)
    counts_flat = to_tensor(np.asarray(counts, dtype=float).ravel(), device)
    backgrounds_flat = to_tensor(
        np.broadcast_to(assumed_backgrounds, counts.shape).astype(float).ravel(),
        device,
    )
    synchronize_if_cuda(device)
    transfer_elapsed_seconds = perf_counter() - transfer_start_time

    reconstruction_priors = list(reconstruction_priors or [])

    sensitivity = torch.sum(system_matrix_tensor, dim=0)
    initial_signal = torch.clamp(counts_flat - backgrounds_flat, min=0.0)
    initial_activity_value = tensor_to_float(
        torch.sum(initial_signal) / torch.clamp(torch.sum(sensitivity), min=EPS)
    )
    activity = initialize_activity_tensor(
        initial_activity=initial_activity,
        candidate_positions=candidate_positions,
        initial_activity_value=initial_activity_value,
        device=device,
    )
    if prior_scales is None:
        prior_scales = compute_prior_scales(sensitivity, initial_activity_value)

    history = []
    activity_history = []
    iteration_start_time = perf_counter()
    with torch.no_grad():
        for iteration in range(1, num_iterations + 1):
            predicted_counts = predict_counts_from_activity(
                backgrounds_flat=backgrounds_flat,
                system_matrix=system_matrix_tensor,
                activity=activity,
            )
            ratio = counts_flat / torch.clamp(predicted_counts, min=EPS)
            prior_gradient = compute_reconstruction_prior_gradient(
                activity=activity,
                candidate_grid=candidate_grid,
                reconstruction_priors=reconstruction_priors,
                device=device,
                prior_scales=prior_scales,
            )
            denominator = sensitivity + prior_gradient
            # Neighbor priors can have a negative local gradient. If that
            # nearly cancels the tiny H sensitivity, the EM denominator collapses
            # and activity explodes. Keep the prior influence bounded relative
            # to the data sensitivity.
            denominator_floor = torch.clamp(0.25 * sensitivity, min=EPS)
            denominator = torch.maximum(denominator, denominator_floor)
            correction = (system_matrix_tensor.T @ ratio) / denominator
            activity *= correction

            if iteration == 1 or iteration % history_interval == 0 or iteration == num_iterations:
                predicted_counts = predict_counts_from_activity(
                    backgrounds_flat=backgrounds_flat,
                    system_matrix=system_matrix_tensor,
                    activity=activity,
                )
                history.append(
                    {
                        "iteration": float(iteration),
                        "score": poisson_negative_log_likelihood_torch(
                            counts_flat,
                            predicted_counts,
                        ),
                        "total_activity": tensor_to_float(torch.sum(activity)),
                        "max_activity": tensor_to_float(torch.max(activity)),
                        "reconstruction_priors": [dict(prior) for prior in reconstruction_priors],
                        "torch_device": torch_device_name,
                    }
                )
                activity_history.append(tensor_to_numpy(activity).copy())
    synchronize_if_cuda(device)
    iteration_elapsed_seconds = perf_counter() - iteration_start_time

    return {
        "candidate_positions": candidate_positions,
        "candidate_flat_indices": candidate_grid["candidate_flat_indices"].copy(),
        "grid_shape": tuple(candidate_grid["grid_shape"]),
        "voxel_size_cm": float(candidate_grid["voxel_size_cm"]),
        "activity": tensor_to_numpy(activity).copy(),
        "activity_history": [snapshot.copy() for snapshot in activity_history],
        "history": history,
        "system_matrix": tensor_to_numpy(system_matrix_tensor).copy(),
        "torch_device": torch_device_name,
        "timings": {
            "system_matrix_seconds": system_matrix_elapsed_seconds,
            "transfer_seconds": transfer_elapsed_seconds,
            "mapem_iterations_seconds": iteration_elapsed_seconds,
        },
        "prior_scales": dict(prior_scales),
    }


def bsrem_reconstruction(
    counts,
    geometry,
    rotations,
    translations,
    assumed_backgrounds,
    assumed_channel_scales,
    assumed_distance_power,
    trajectory_center,
    search_radius,
    cylinder_height,
    assumed_angular_peak_angle_deg=0.0,
    assumed_angular_width_deg=None,
    assumed_collimator_half_angle_deg=None,
    assumed_collimator_edge_width_deg=3.0,
    assumed_collimator_leakage=0.0,
    assumed_skin_thickness_cm=0.0,
    assumed_skin_mu_per_cm=0.0,
    assumed_detector_intrinsic_efficiency=1.0,
    voxel_size_cm=1.0,
    num_iterations=40,
    history_interval=5,
    reconstruction_priors=None,
    num_subsets=8,
    relaxation_initial=1.0,
    relaxation_decay=0.01,
    relaxation_power=1.0,
    max_relative_update=2.0,
    candidate_grid_override=None,
    initial_activity=None,
    prior_scales=None,
):
    """
    Reconstruct a voxel activity map with BSREM.

    BSREM uses ordered subsets like OSEM, but applies a relaxation schedule and
    the same penalized-likelihood prior gradient used by MAP-EM.
    """
    candidate_grid = resolve_candidate_grid(
        trajectory_center=trajectory_center,
        search_radius=search_radius,
        cylinder_height=cylinder_height,
        voxel_size_cm=voxel_size_cm,
        candidate_grid_override=candidate_grid_override,
    )
    candidate_positions = candidate_grid["candidate_positions"]
    device = get_cuda_device()
    system_matrix_start_time = perf_counter()
    system_matrix_tensor = build_system_matrix_torch(
        candidate_positions=candidate_positions,
        geometry=geometry,
        rotations=rotations,
        translations=translations,
        assumed_channel_scales=assumed_channel_scales,
        assumed_distance_power=assumed_distance_power,
        assumed_angular_peak_angle_deg=assumed_angular_peak_angle_deg,
        assumed_angular_width_deg=assumed_angular_width_deg,
        assumed_collimator_half_angle_deg=assumed_collimator_half_angle_deg,
        assumed_collimator_edge_width_deg=assumed_collimator_edge_width_deg,
        assumed_collimator_leakage=assumed_collimator_leakage,
        assumed_skin_thickness_cm=assumed_skin_thickness_cm,
        assumed_skin_mu_per_cm=assumed_skin_mu_per_cm,
        assumed_detector_intrinsic_efficiency=assumed_detector_intrinsic_efficiency,
        device=device,
        dtype=TORCH_DTYPE,
    )
    synchronize_if_cuda(device)
    system_matrix_elapsed_seconds = perf_counter() - system_matrix_start_time

    transfer_start_time = perf_counter()
    torch_device_name = str(device)
    counts_array = np.asarray(counts, dtype=float)
    counts_flat = to_tensor(counts_array.ravel(), device)
    backgrounds_flat = to_tensor(
        np.broadcast_to(assumed_backgrounds, counts_array.shape).astype(float).ravel(),
        device,
    )
    subsets = make_measurement_row_subsets(
        counts_shape=counts_array.shape,
        num_subsets=num_subsets,
        device=device,
    )
    synchronize_if_cuda(device)
    transfer_elapsed_seconds = perf_counter() - transfer_start_time

    reconstruction_priors = list(reconstruction_priors or [])

    sensitivity = torch.sum(system_matrix_tensor, dim=0)
    initial_signal = torch.clamp(counts_flat - backgrounds_flat, min=0.0)
    initial_activity_value = tensor_to_float(
        torch.sum(initial_signal) / torch.clamp(torch.sum(sensitivity), min=EPS)
    )
    activity = initialize_activity_tensor(
        initial_activity=initial_activity,
        candidate_positions=candidate_positions,
        initial_activity_value=initial_activity_value,
        device=device,
    )
    if prior_scales is None:
        prior_scales = compute_prior_scales(sensitivity, initial_activity_value)

    relaxation_initial = float(relaxation_initial)
    relaxation_decay = float(relaxation_decay)
    relaxation_power = float(relaxation_power)
    max_relative_update = float(max_relative_update)
    if relaxation_initial <= 0.0:
        raise ValueError("BSREM relaxation_initial must be > 0.")
    if relaxation_decay < 0.0:
        raise ValueError("BSREM relaxation_decay must be >= 0.")
    if relaxation_power < 0.0:
        raise ValueError("BSREM relaxation_power must be >= 0.")
    if max_relative_update <= 0.0:
        raise ValueError("BSREM max_relative_update must be > 0.")

    full_measurement_count = int(counts_array.shape[0])
    history = []
    activity_history = []
    iteration_start_time = perf_counter()
    with torch.no_grad():
        for iteration in range(1, num_iterations + 1):
            relaxation = relaxation_initial / (
                (1.0 + relaxation_decay * float(iteration - 1)) ** relaxation_power
            )
            for subset in subsets:
                row_indices = subset["row_indices"]
                subset_matrix = system_matrix_tensor[row_indices, :]
                subset_counts = counts_flat[row_indices]
                subset_backgrounds = backgrounds_flat[row_indices]
                predicted_counts = predict_counts_from_activity(
                    backgrounds_flat=subset_backgrounds,
                    system_matrix=subset_matrix,
                    activity=activity,
                )
                ratio = subset_counts / torch.clamp(predicted_counts, min=EPS)
                subset_scale = full_measurement_count / max(
                    int(subset["measurement_count"]),
                    1,
                )
                data_gradient = subset_scale * (subset_matrix.T @ (ratio - 1.0))
                prior_gradient = compute_reconstruction_prior_gradient(
                    activity=activity,
                    candidate_grid=candidate_grid,
                    reconstruction_priors=reconstruction_priors,
                    device=device,
                    prior_scales=prior_scales,
                )
                relative_update = (
                    relaxation
                    * (data_gradient - prior_gradient)
                    / torch.clamp(sensitivity, min=EPS)
                )
                relative_update = torch.clamp(
                    relative_update,
                    min=-0.95,
                    max=max_relative_update,
                )
                activity = activity * (1.0 + relative_update)
                activity = torch.clamp(activity, min=EPS)

            if iteration == 1 or iteration % history_interval == 0 or iteration == num_iterations:
                predicted_counts = predict_counts_from_activity(
                    backgrounds_flat=backgrounds_flat,
                    system_matrix=system_matrix_tensor,
                    activity=activity,
                )
                history.append(
                    {
                        "iteration": float(iteration),
                        "score": poisson_negative_log_likelihood_torch(
                            counts_flat,
                            predicted_counts,
                        ),
                        "total_activity": tensor_to_float(torch.sum(activity)),
                        "max_activity": tensor_to_float(torch.max(activity)),
                        "reconstruction_priors": [dict(prior) for prior in reconstruction_priors],
                        "bsrem_num_subsets": int(len(subsets)),
                        "bsrem_relaxation": float(relaxation),
                        "torch_device": torch_device_name,
                    }
                )
                activity_history.append(tensor_to_numpy(activity).copy())
    synchronize_if_cuda(device)
    iteration_elapsed_seconds = perf_counter() - iteration_start_time

    return {
        "candidate_positions": candidate_positions,
        "candidate_flat_indices": candidate_grid["candidate_flat_indices"].copy(),
        "grid_shape": tuple(candidate_grid["grid_shape"]),
        "voxel_size_cm": float(candidate_grid["voxel_size_cm"]),
        "activity": tensor_to_numpy(activity).copy(),
        "activity_history": [snapshot.copy() for snapshot in activity_history],
        "history": history,
        "system_matrix": tensor_to_numpy(system_matrix_tensor).copy(),
        "torch_device": torch_device_name,
        "timings": {
            "system_matrix_seconds": system_matrix_elapsed_seconds,
            "transfer_seconds": transfer_elapsed_seconds,
            "bsrem_iterations_seconds": iteration_elapsed_seconds,
        },
        "prior_scales": dict(prior_scales),
    }
