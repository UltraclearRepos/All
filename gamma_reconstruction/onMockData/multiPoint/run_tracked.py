"""
Gamma reconstruction on real inputs instead of the synthetic dataset:

- detector poses: probe poses tracked on the frozen camera map (IMU_Camera_Tracking
  tracking/tracking/poses/, one file per frame) composed with T_probe_detector,
- candidate voxels: thyroid from US_reconstruction labels.npz (same map frame),
- counts: detector measurements with timestamps.

The reconstruction algorithms are unchanged; the US voxels are passed as
candidate_grid_override, so the cylindrical search volume is not used.
"""

from pathlib import Path
import sys

import numpy as np

ON_MOCK_DATA_DIR = Path(__file__).resolve().parents[1]
if str(ON_MOCK_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(ON_MOCK_DATA_DIR))

from common.geometry import make_detector_geometry
from common.tracked_inputs import (
    detector_poses_from_probe,
    interpolate_probe_poses,
    load_detector_measurements,
    load_probe_pose_track,
    load_us_candidate_grid,
)
from common.visualization import activity_to_mbq
from reconstruction_algorithms import reconstruct_sources, refine_thresholded_reconstruction
from run_demo import make_default_config


def make_tracked_config():
    """Inputs of the real-data run; model/algorithm settings come from run_demo."""
    demo = make_default_config()
    return {
        "TRACKING_POSES_PATH": Path("tracking/tracking/poses"),  # IMU_Camera_Tracking output: per-frame pose folder.
        "US_LABELS_PATH": Path("labels.npz"),  # US_reconstruction segmentation output.
        "DETECTOR_COUNTS_PATH": Path("detector_counts.npz"),  # counts (M,C), timestamps (M,).
        "OUTPUT_PATH": Path("gamma_activity.npz"),
        # T_probe_detector [mm]: detector frame (diodes along x, normals +z, origin at
        # the middle of the diode line) in the probe frame (bottom of the US probe). Placeholder.
        "T_PROBE_DETECTOR_MM": np.eye(4),
        "MAX_POSE_GAP_S": 0.2,  # Drop measurements without a tracked pose this close in time.
        "THYROID_LABEL_IDS": (1, 2),  # US labels: thyroid=1, nodule=2.
        "VOXEL_SIZE_CM": 0.2,  # Isotropic gamma voxel resampled from the US mask.
        "MIN_VOXEL_FILL_FRACTION": 0.5,  # Fraction of a gamma voxel that must be thyroid.
        **{
            key: demo[key]
            for key in (
                "reconstruction_method",
                "NUM_CHANNELS",
                "DIODE_PITCH",
                "PHOTON_YIELD",
                "MEASUREMENT_DURATION_SECONDS",
                "ASSUMED_BACKGROUND_MEAN_PER_SECOND",
                "ASSUMED_CHANNEL_SCALE",
                "ASSUMED_DISTANCE_POWER",
                "ASSUMED_ANGULAR_PEAK_DEG",
                "ASSUMED_ANGULAR_WIDTH_DEG",
                "ASSUMED_COLLIMATOR_HALF_ANGLE_DEG",
                "ASSUMED_COLLIMATOR_EDGE_WIDTH_DEG",
                "ASSUMED_COLLIMATOR_LEAKAGE",
                "ASSUMED_SKIN_THICKNESS_CM",
                "ASSUMED_SKIN_MU_PER_CM",
                "ASSUMED_DETECTOR_INTRINSIC_EFFICIENCY",
                "NUM_ITERATIONS",
                "HISTORY_INTERVAL",
                "RECONSTRUCTION_PRIORS",
                "BSREM_NUM_SUBSETS",
                "BSREM_RELAXATION_INITIAL",
                "BSREM_RELAXATION_DECAY",
                "BSREM_RELAXATION_POWER",
                "ENABLE_THRESHOLD_REFINEMENT",
                "THRESHOLD_REFINEMENT_METHOD",
                "THRESHOLD_REFINEMENT_NUM_ITERATIONS",
                "THRESHOLD_REFINEMENT_HISTORY_INTERVAL",
                "THRESHOLD_REFINEMENT_PRIORS",
                "THRESHOLD_REFINEMENT_PADDING_CM",
                "ACTIVITY_COMPONENT_THRESHOLD_FRACTION",
                "ACTIVITY_COMPONENT_MIN_VOXELS",
                "ACTIVITY_COMPONENT_MIN_TOTAL_FRACTION",
            )
        },
    }


def build_tracked_config(overrides=None):
    config = make_tracked_config()
    overrides = overrides or {}
    unknown_keys = sorted(set(overrides) - set(config))
    if unknown_keys:
        raise KeyError(f"Unknown config keys: {unknown_keys}")
    config.update(overrides)
    return config


def run_tracked_reconstruction(overrides=None):
    config = build_tracked_config(overrides)

    counts, measurement_timestamps = load_detector_measurements(config["DETECTOR_COUNTS_PATH"])
    track_timestamps, track_poses, coordinate_frame = load_probe_pose_track(config["TRACKING_POSES_PATH"])
    probe_poses, has_pose = interpolate_probe_poses(
        track_timestamps, track_poses, measurement_timestamps, config["MAX_POSE_GAP_S"]
    )
    if not np.any(has_pose):
        raise RuntimeError("No detector measurement overlaps the tracked pose timeline.")
    print(f"[GAMMA TRACKED] measurements with pose: {int(has_pose.sum())}/{len(counts)}")
    counts = counts[has_pose]
    rotations, translations = detector_poses_from_probe(
        probe_poses[has_pose], config["T_PROBE_DETECTOR_MM"]
    )

    geometry = make_detector_geometry(
        num_channels=config["NUM_CHANNELS"],
        diode_pitch=config["DIODE_PITCH"],
    )
    if counts.shape[1] != len(geometry["diode_positions_local"]):
        raise ValueError(f"counts have {counts.shape[1]} channels, geometry has {config['NUM_CHANNELS']}.")

    candidate_grid = load_us_candidate_grid(
        config["US_LABELS_PATH"],
        voxel_size_cm=config["VOXEL_SIZE_CM"],
        label_ids=config["THYROID_LABEL_IDS"],
        min_fill_fraction=config["MIN_VOXEL_FILL_FRACTION"],
    )
    print(
        f"[GAMMA TRACKED] thyroid candidate voxels: {len(candidate_grid['candidate_positions'])}, "
        f"grid_shape={candidate_grid['grid_shape']}, voxel={candidate_grid['voxel_size_cm']} cm"
    )

    num_channels = counts.shape[1]
    assumed_model = {
        "assumed_backgrounds": np.full(
            num_channels,
            config["ASSUMED_BACKGROUND_MEAN_PER_SECOND"] * config["MEASUREMENT_DURATION_SECONDS"],
        ),
        "assumed_channel_scales": np.full(num_channels, config["ASSUMED_CHANNEL_SCALE"], dtype=float),
        "assumed_distance_power": config["ASSUMED_DISTANCE_POWER"],
        "assumed_angular_peak_angle_deg": config["ASSUMED_ANGULAR_PEAK_DEG"],
        "assumed_angular_width_deg": config["ASSUMED_ANGULAR_WIDTH_DEG"],
        "assumed_collimator_half_angle_deg": config["ASSUMED_COLLIMATOR_HALF_ANGLE_DEG"],
        "assumed_collimator_edge_width_deg": config["ASSUMED_COLLIMATOR_EDGE_WIDTH_DEG"],
        "assumed_collimator_leakage": config["ASSUMED_COLLIMATOR_LEAKAGE"],
        "assumed_skin_thickness_cm": config["ASSUMED_SKIN_THICKNESS_CM"],
        "assumed_skin_mu_per_cm": config["ASSUMED_SKIN_MU_PER_CM"],
        "assumed_detector_intrinsic_efficiency": config["ASSUMED_DETECTOR_INTRINSIC_EFFICIENCY"],
    }
    # The US grid replaces the cylinder, so the cylinder arguments are unused.
    no_cylinder = {"trajectory_center": None, "search_radius": None, "cylinder_height": None}
    algorithm = {
        "bsrem_num_subsets": config["BSREM_NUM_SUBSETS"],
        "bsrem_relaxation_initial": config["BSREM_RELAXATION_INITIAL"],
        "bsrem_relaxation_decay": config["BSREM_RELAXATION_DECAY"],
        "bsrem_relaxation_power": config["BSREM_RELAXATION_POWER"],
    }

    initial_result = reconstruct_sources(
        counts=counts,
        geometry=geometry,
        rotations=rotations,
        translations=translations,
        **assumed_model,
        **no_cylinder,
        **algorithm,
        method=config["reconstruction_method"],
        voxel_size_cm=candidate_grid["voxel_size_cm"],
        num_iterations=config["NUM_ITERATIONS"],
        history_interval=config["HISTORY_INTERVAL"],
        reconstruction_priors=config["RECONSTRUCTION_PRIORS"],
        candidate_grid_override=candidate_grid,
    )
    result = initial_result
    if config["ENABLE_THRESHOLD_REFINEMENT"]:
        result = refine_thresholded_reconstruction(
            initial_result=initial_result,
            counts=counts,
            geometry=geometry,
            rotations=rotations,
            translations=translations,
            **assumed_model,
            **no_cylinder,
            **algorithm,
            threshold_fraction=config["ACTIVITY_COMPONENT_THRESHOLD_FRACTION"],
            padding_cm=config["THRESHOLD_REFINEMENT_PADDING_CM"],
            min_component_voxels=config["ACTIVITY_COMPONENT_MIN_VOXELS"],
            min_total_activity_fraction=config["ACTIVITY_COMPONENT_MIN_TOTAL_FRACTION"],
            method=config["THRESHOLD_REFINEMENT_METHOD"],
            voxel_size_cm=candidate_grid["voxel_size_cm"],
            num_iterations=config["THRESHOLD_REFINEMENT_NUM_ITERATIONS"],
            history_interval=config["THRESHOLD_REFINEMENT_HISTORY_INTERVAL"],
            reconstruction_priors=config["THRESHOLD_REFINEMENT_PRIORS"],
        )

    activity_mbq = activity_to_mbq(
        result["activity"],
        {
            "measurement_duration_seconds": config["MEASUREMENT_DURATION_SECONDS"],
            "photon_yield": config["PHOTON_YIELD"],
        },
    )
    output_path = Path(config["OUTPUT_PATH"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        activity=np.asarray(result["activity"], dtype=float),
        activity_mbq=activity_mbq,
        candidate_positions_cm=np.asarray(result["candidate_positions"], dtype=float),
        candidate_flat_indices=np.asarray(result["candidate_flat_indices"], dtype=np.int64),
        grid_shape=np.asarray(result["grid_shape"], dtype=np.int64),
        grid_origin_cm=candidate_grid["grid_origin_cm"],
        voxel_size_cm=np.float64(candidate_grid["voxel_size_cm"]),
        coordinate_frame=np.array(coordinate_frame),
        measurement_timestamps=measurement_timestamps[has_pose],
    )
    print(f"[GAMMA TRACKED] total activity: {activity_mbq.sum():.3f} MBq -> {output_path}")
    return {
        "config": config,
        "initial_result": initial_result,
        "result": result,
        "activity_mbq": activity_mbq,
        "rotations": rotations,
        "translations": translations,
        "counts": counts,
        "candidate_grid": candidate_grid,
    }


if __name__ == "__main__":
    run_tracked_reconstruction()
