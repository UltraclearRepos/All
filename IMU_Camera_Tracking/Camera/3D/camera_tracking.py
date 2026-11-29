import csv
import json
import os
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CAMERA_DIR = SCRIPT_DIR.parent
PROJECT_DIR = CAMERA_DIR.parent
os.environ.setdefault("TORCH_HOME", str(PROJECT_DIR / ".venv" / "torch_cache"))

import cv2
import numpy as np
import torch
from evaluation.mapping_evaluation import evaluate_final_mapping_poses
from geometry.coordinate_frames import (
    get_camera_to_tcp_transform,
    get_tracked_point_offset_camera_mm,
)
from geometry.tcp_poses import save_tcp_pose_track, tcp_poses_from_camera
from mapping.adaptive_skin_mask import AdaptiveSkinMask
from mapping.feature_matching import DEVICE, LightGlueFeatureMatching
from mapping.skin_map_builder import SkinMapBuilder
from scipy.spatial.transform import Rotation
from tracking.skin_map_tracker import SkinMapTracker
from visualization.top_view_visualization import (
    create_tracking_top_view_state,
    save_map_build_top_view,
    save_tracking_top_view,
)
from visualization.tracking_visualization import (
    create_comparison_plots,
    diagnostic_frame,
    save_mapping_feature_video,
    save_skin_mask_initialization_diagnostics,
    save_3d_tracking_diagnostics,
    save_timing_diagnostics,
)

# 1. Improve how we select points from global map to be matched with currently detected. Currently we use all points that are visible in xy plate which are in front of camera
#   But these points can be on the other side of cylinder then. Of course LightGlue will not match them and PnP wont make them inliers but there is some potential computation gain here.

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

RECORDING_NAME = "warmlight_bright_room_60ma_Arc180-Speed-3_2026-10-22_17.31.18"
# RECORDING_NAME = "initial_50mm_Arc180-Speed-3_2026-08-20_15.30.28"
DATA_FOLDER = "NewCamera"
CYLINDER_ORIENTATION = "vertical"  # "horizontal" or "vertical".
CAMERA_CALIBRATION = "NewCamera_640_360_400focus"  # Approximate intrinsics from nominal FOV.
MAX_FRAMES = 1000000000000
FEATURE_ROI_BOTTOM_FRACTION = 0.85
# Skin seed quadrilateral. Each corner is [x, y]: fractions of frame width and
# height measured from that corner's nearest vertical and horizontal edges.
SEED_CORNERS_FRACTION = {
    "top_left": [0.10, 0.15],
    "top_right": [0.10, 0.15],
    "bottom_right": [0.10, 0.15],
    "bottom_left": [0.10, 0.15],
}
FEATURE_TYPE = "sift"  # "disk" or "sift".

MAPPING_START_FRAME = 60  # First frame used to build the frozen 3D map.
MAPPING_END_FRAME = 574  # Last frame used to build the frozen 3D map.
TRACKING_START_FRAME = 575  # First frame processed by frozen-map tracking.
RECONSTRUCTION_METHOD = "global"  # "global" (GLOMAP) or "incremental" (COLMAP).
KEYFRAME_INTERVAL = 5  # Use every Nth frame during map construction.
# Set these to offsets from the mapping boundaries. Frames in the boundary
# ranges use MAPPING_BOUNDARY_FRAME_INTERVAL; frames between them use
# KEYFRAME_INTERVAL. None preserves uniform KEYFRAME_INTERVAL sampling.
MAPPING_EVERY_FRAME_UNTIL_FRAME = 0
MAPPING_EVERY_FRAME_FROM_FRAME = 0
MAPPING_BOUNDARY_FRAME_INTERVAL = 1
# Keyframe offsets to match, e.g. [1, 2, 3, 5, 8].
MAPPING_RECENT_PAIR_COUNT = [1, 2, 3]
MAPPING_MOTION_TARGETS_PX = ()
MAPPING_DETECTED_MAX_FEATURES = 512  # Features detected per map frame.
MAPPING_MAX_FEATURES = 256  # Spatially distributed features retained per map frame.
TRACKING_MAX_FEATURES = 512  # Features extracted per tracked frame.
MAPPING_FEATURE_GRID_ROWS = 4  # Image grid rows used to distribute map features.
MAPPING_FEATURE_GRID_COLUMNS = 4  # Image grid columns used to distribute map features.
GLOBAL_MAP_REPROJECTION_ERROR_WEIGHT = 0.70  # Geometry error weight versus track length.
MASK_ARUCO_FEATURES = True  # Prevent the removable marker becoming a landmark.
ARUCO_MASK_MARGIN_MM = 3.0
ARUCO_SIZE_MM = 10.0
USE_ADAPTIVE_SKIN_MASK = True


SAVE_DIAGNOSTIC_VIDEO = True
SAVE_MAPPING_FEATURE_VIDEO = True
SAVE_MAPPING_PAIRING_VIDEO = True
MAPPING_FEATURE_VIDEO_FPS = 10.0
DIAGNOSTIC_VIDEO_FPS = MAPPING_FEATURE_VIDEO_FPS
SAVE_MAP_BUILD_TOP_VIEW = True
SAVE_TRACKING_TOP_VIEW = True
TOP_VIEW_VIDEO_FPS = 1.0
TOP_VIEW_VIDEO_SIZE_PX = 800
TOP_VIEW_PADDING_MM = 20.0
SHOW_PREVIEW = False

RESULTS_DIR = SCRIPT_DIR / "results" / DATA_FOLDER / FEATURE_TYPE / RECONSTRUCTION_METHOD / "newScaleEstimation"
CAMERA_MATRIX_PATH = (
    CAMERA_DIR
    / "calibrations"
    / CAMERA_CALIBRATION
    / "camera_matrix.npy"
)
DISTORTION_PATH = (
    CAMERA_DIR
    / "calibrations"
    / CAMERA_CALIBRATION
    / "dist_coeffs.npy"
)


def camera_position(R_map_to_camera, t_map_to_camera):
    R_camera_to_map = R_map_to_camera.T
    return -R_camera_to_map @ t_map_to_camera.reshape(3)


def pose_geometry_diagnostics(result, camera_matrix, distortion):
    """Measure the metric 3D support behind an accepted PnP pose."""
    values = {
        "pnp_reprojection_rmse_px": np.nan,
        "pnp_reprojection_p95_px": np.nan,
        "inlier_3d_primary_std_mm": np.nan,
        "inlier_3d_secondary_std_mm": np.nan,
        "inlier_3d_minor_std_mm": np.nan,
        "inlier_depth_median_mm": np.nan,
        "inlier_depth_std_mm": np.nan,
    }
    if result is None or not len(result["inlier_map_points"]):
        return values

    map_points = np.asarray(result["inlier_map_points"], dtype=np.float64)
    image_points = np.asarray(result["inlier_image_points"], dtype=np.float64)
    rvec = cv2.Rodrigues(result["R"])[0]
    projected, _ = cv2.projectPoints(
        map_points, rvec, result["t"], camera_matrix, distortion
    )
    reprojection_errors = np.linalg.norm(
        projected.reshape(-1, 2) - image_points, axis=1
    )
    values["pnp_reprojection_rmse_px"] = float(
        np.sqrt(np.mean(reprojection_errors**2))
    )
    values["pnp_reprojection_p95_px"] = float(
        np.percentile(reprojection_errors, 95)
    )

    centered = map_points - np.mean(map_points, axis=0)
    spreads = np.linalg.svd(centered, compute_uv=False) / np.sqrt(len(map_points))
    values["inlier_3d_primary_std_mm"] = float(spreads[0])
    values["inlier_3d_secondary_std_mm"] = float(spreads[1])
    values["inlier_3d_minor_std_mm"] = float(spreads[2])
    camera_points = (result["R"] @ map_points.T).T + result["t"]
    values["inlier_depth_median_mm"] = float(np.median(camera_points[:, 2]))
    values["inlier_depth_std_mm"] = float(np.std(camera_points[:, 2]))
    return values


def save_results_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_video_start_timestamp(path):
    with path.open(newline="", encoding="utf-8") as file:
        row = next(csv.DictReader(file))
    return float(row["start_timestamp"])


def build_map(
    video_path,
    output_dir,
    feature_roi_bottom_fraction,
    video_start_timestamp,
    *,
    reconstruction_method,
    mapping_start_frame,
    mapping_end_frame,
    feature_type,
    mapping_detected_max_features,
    mapping_max_features,
    keyframe_interval,
    every_frame_until_frame,
    every_frame_from_frame,
    boundary_frame_interval,
    mapping_recent_pair_count,
    mapping_motion_targets_px,
    aruco_size_mm,
    seed_corners_fraction,
    cylinder_orientation,
):
    """Build the frozen map: frame-by-frame mapping pass, then offline SfM/BA.

    Saves output_dir/map/global_map.npz and output_dir/poses_mapping.npz
    (TCP poses of the registered mapping frames, for US_reconstruction).
    """
    if aruco_size_mm <= 0.0:
        raise ValueError("aruco_size_mm must be positive")
    feature_type = feature_type.lower()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    camera_matrix = np.load(CAMERA_MATRIX_PATH)
    distortion = np.load(DISTORTION_PATH)
    mapping_adaptive_skin_mask = (
        AdaptiveSkinMask(seed_corners_fraction=seed_corners_fraction)
        if USE_ADAPTIVE_SKIN_MASK
        else None
    )
    mapping_feature_matching = LightGlueFeatureMatching(
        feature_roi_bottom_fraction,
        feature_type=feature_type,
        max_features=mapping_detected_max_features,
        mask_aruco_features=MASK_ARUCO_FEATURES,
        aruco_size_mm=aruco_size_mm,
        aruco_mask_margin_mm=ARUCO_MASK_MARGIN_MM,
        adaptive_skin_mask=mapping_adaptive_skin_mask,
    )
    map_builder = SkinMapBuilder(
        camera_matrix,
        distortion,
        mapping_feature_matching,
        mapping_start_frame,
        mapping_end_frame,
        reconstruction_method,
        keyframe_interval,
        every_frame_until_frame,
        every_frame_from_frame,
        boundary_frame_interval,
        mapping_recent_pair_count,
        mapping_motion_targets_px,
        mapping_max_features,
        MAPPING_FEATURE_GRID_ROWS,
        MAPPING_FEATURE_GRID_COLUMNS,
        GLOBAL_MAP_REPROJECTION_ERROR_WEIGHT,
        aruco_size_mm,
    )
    map_build_started = time.perf_counter()
    global_map = map_builder.build(
        video_path,
        output_dir / "map",
        diagnostics_output_dir=output_dir,
        save_pairing_video=SAVE_MAPPING_PAIRING_VIDEO,
    )
    map_build_wall_time_s = time.perf_counter() - map_build_started
    # TCP poses of the mapping pass (registered keyframes) -> US_reconstruction.
    mapping_poses_path = save_tcp_pose_track(
        output_dir / "poses_mapping.npz",
        timestamps=video_start_timestamp + global_map.mapping_times_s,
        frames=global_map.mapping_frames,
        map_to_tcp=tcp_poses_from_camera(
            global_map.mapping_camera_positions,
            global_map.mapping_camera_rotations,
            get_camera_to_tcp_transform(cylinder_orientation),
        ),
        valid=np.ones(len(global_map.mapping_frames), dtype=bool),
        source="mapping",
        coordinate_frame=global_map.coordinate_frame,
    )
    return {
        "global_map": global_map,
        "map_builder": map_builder,
        "mapping_feature_matching": mapping_feature_matching,
        "map_build_wall_time_s": map_build_wall_time_s,
        "mapping_poses_path": mapping_poses_path,
    }


def run_tracking(
    recording_name,
    output_dir,
    data_dir,
    feature_roi_bottom_fraction,
    *,
    reconstruction_method,
    mapping_start_frame,
    mapping_end_frame,
    tracking_start_frame,
    feature_type,
    mapping_detected_max_features,
    mapping_max_features,
    tracking_max_features,
    keyframe_interval,
    every_frame_until_frame,
    every_frame_from_frame,
    boundary_frame_interval,
    mapping_recent_pair_count,
    mapping_motion_targets_px,
    aruco_size_mm,
    seed_corners_fraction,
    cylinder_orientation,
):
    if aruco_size_mm <= 0.0:
        raise ValueError("aruco_size_mm must be positive")

    tracked_point_offset_camera_mm = get_tracked_point_offset_camera_mm(
        cylinder_orientation
    )
    camera_to_tcp_transform = get_camera_to_tcp_transform(
        cylinder_orientation
    )

    feature_type = feature_type.lower()
    if not torch.cuda.is_available() and DEVICE == "cuda":
        raise RuntimeError("CUDA is not available in the project .venv")

    data_dir = Path(data_dir)
    video_path = next(
        (data_dir / "video_cam1").glob(f"{recording_name}.*")
    )
    ground_truth_path = (
        data_dir / "dobot" / f"{recording_name}.csv"
    )
    video_timestamp_path = (
        data_dir
        / "video_timestamps"
        / f"{recording_name}.csv"
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_start_timestamp = load_video_start_timestamp(
        video_timestamp_path
    )
    camera_matrix = np.load(CAMERA_MATRIX_PATH)
    distortion = np.load(DISTORTION_PATH)
    mapping = build_map(
        video_path,
        output_dir,
        feature_roi_bottom_fraction,
        video_start_timestamp,
        reconstruction_method=reconstruction_method,
        mapping_start_frame=mapping_start_frame,
        mapping_end_frame=mapping_end_frame,
        feature_type=feature_type,
        mapping_detected_max_features=mapping_detected_max_features,
        mapping_max_features=mapping_max_features,
        keyframe_interval=keyframe_interval,
        every_frame_until_frame=every_frame_until_frame,
        every_frame_from_frame=every_frame_from_frame,
        boundary_frame_interval=boundary_frame_interval,
        mapping_recent_pair_count=mapping_recent_pair_count,
        mapping_motion_targets_px=mapping_motion_targets_px,
        aruco_size_mm=aruco_size_mm,
        seed_corners_fraction=seed_corners_fraction,
        cylinder_orientation=cylinder_orientation,
    )
    global_map = mapping["global_map"]
    map_builder = mapping["map_builder"]
    mapping_feature_matching = mapping["mapping_feature_matching"]
    map_build_wall_time_s = mapping["map_build_wall_time_s"]
    mapping_poses_path = mapping["mapping_poses_path"]
    (
        mapping_position_rmse,
        mapping_orientation_rmse,
        mapping_registered_percent,
    ) = evaluate_final_mapping_poses(
        global_map,
        video_start_timestamp,
        ground_truth_path,
        output_dir,
        recording_name,
        cylinder_orientation,
        tracked_point_offset_camera_mm,
    )
    if SAVE_MAPPING_FEATURE_VIDEO:
        save_mapping_feature_video(
            video_path,
            global_map,
            output_dir / "mapping_features.mp4",
            MAPPING_FEATURE_VIDEO_FPS,
            feature_roi_bottom_fraction,
        )
    save_skin_mask_initialization_diagnostics(
        mapping_feature_matching,
        output_dir,
    )
    if SAVE_MAP_BUILD_TOP_VIEW:
        map_build_top_view_path = output_dir / "map_build_top_view.mp4"
        save_map_build_top_view(
            global_map,
            map_build_top_view_path,
            TOP_VIEW_VIDEO_FPS,
            TOP_VIEW_VIDEO_SIZE_PX,
            TOP_VIEW_PADDING_MM,
        )
    tracker = SkinMapTracker(
        camera_matrix,
        distortion,
        feature_roi_bottom_fraction=feature_roi_bottom_fraction,
        global_map=global_map,
        feature_matching=LightGlueFeatureMatching(
            feature_roi_bottom_fraction,
            feature_type=feature_type,
            max_features=tracking_max_features,
            mask_aruco_features=MASK_ARUCO_FEATURES,
            aruco_size_mm=aruco_size_mm,
            aruco_mask_margin_mm=ARUCO_MASK_MARGIN_MM,
            adaptive_skin_mask=(
                AdaptiveSkinMask(seed_corners_fraction=seed_corners_fraction)
                if USE_ADAPTIVE_SKIN_MASK
                else None
            ),
        ),
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(video_path)

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_writer = None
    if SAVE_DIAGNOSTIC_VIDEO:
        video_path_output = output_dir / "tracking.mp4"
        video_writer = cv2.VideoWriter(
            str(video_path_output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            DIAGNOSTIC_VIDEO_FPS,
            (width, height),
        )

    rows = []
    positions = []
    tracking_top_view_states = []
    tracking_times_ms = []
    tracking_reference_position_map = None
    tracking_reference_camera_to_map_rotation = None
    tcp_pose_timestamps = []
    tcp_pose_frames = []
    tcp_poses_map = []

    print(
        f"Frozen 3D map ready. Starting tracking at frame "
        f"{tracking_start_frame}..."
    )

    tracking_wall_started = time.perf_counter()
    frame_index = -1
    while True:
        success, frame = capture.read()
        if not success:
            break

        frame_index += 1
        time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        if frame_index < tracking_start_frame:
            continue
        if frame_index >= MAX_FRAMES:
            break

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        tracking_started = time.perf_counter()
        was_initializing = not tracker.initialized
        result = tracker.track(frame)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        tracking_time_ms = 1000.0 * (
            time.perf_counter() - tracking_started
        )
        tracking_times_ms.append(tracking_time_ms)
        diagnostics = tracker.last_diagnostics

        position = np.full(3, np.nan)
        euler = np.full(3, np.nan)
        tcp_pose_map = np.full((4, 4), np.nan)

        if result is not None:
            camera_position_map = camera_position(result["R"], result["t"])
            camera_to_map_rotation = result["R"].T
            tcp_pose_map = tcp_poses_from_camera(
                camera_position_map,
                camera_to_map_rotation,
                camera_to_tcp_transform,
            )[0]
            tracked_point_position_map = camera_position_map + (
                camera_to_map_rotation @ tracked_point_offset_camera_mm
            )

            if tracking_reference_position_map is None:
                tracking_reference_position_map = tracked_point_position_map.copy()
                tracking_reference_camera_to_map_rotation = camera_to_map_rotation.copy()

            position = (
                tracking_reference_camera_to_map_rotation.T
                @ (tracked_point_position_map - tracking_reference_position_map)
            )
            relative_rotation = (
                tracking_reference_camera_to_map_rotation.T
                @ camera_to_map_rotation
            )
            euler = Rotation.from_matrix(relative_rotation).as_euler(
                "xyz", degrees=True
            )
        geometry = pose_geometry_diagnostics(
            result, tracker.camera_matrix, tracker.distortion
        )

        positions.append(position)
        tcp_pose_timestamps.append(video_start_timestamp + time_s)
        tcp_pose_frames.append(frame_index)
        tcp_poses_map.append(tcp_pose_map)
        if was_initializing and result is not None:
            print(
                f"Tracking initialized from global-map PnP at frame "
                f"{frame_index} ({time_s:.3f} s)."
            )
        rows.append(
            {
                "frame": frame_index,
                "time_s": time_s,
                "timestamp": video_start_timestamp + time_s,
                "tracking_time_ms": tracking_time_ms,
                "feature_extraction_ms": diagnostics[
                    "feature_extraction_ms"
                ],
                "global_map_projection_ms": diagnostics[
                    "global_map_projection_ms"
                ],
                "lightglue_ms": diagnostics["lightglue_ms"],
                "optical_flow_ms": diagnostics["optical_flow_ms"],
                "pnp_ransac_ms": diagnostics["pnp_ransac_ms"],
                "pnp_refine_ms": diagnostics["pnp_refine_ms"],
                "map_coverage_ms": diagnostics["map_coverage_ms"],
                "map_update_ms": diagnostics["map_update_ms"],
                "x_mm": position[0],
                "y_mm": position[1],
                "z_mm": position[2],
                "roll_deg": euler[0],
                "pitch_deg": euler[1],
                "yaw_deg": euler[2],
                "tracking_method": diagnostics["tracking_method"],
                "matches": diagnostics["matches"],
                "flow_tracks": diagnostics["flow_tracks"],
                "inliers": diagnostics["inliers"],
                "required_matches": diagnostics["required_matches"],
                "required_inliers": diagnostics["required_inliers"],
                "pnp_inlier_ratio": diagnostics["pnp_inlier_ratio"],
                **geometry,
                "new_features": diagnostics["new_features"],
                "nearby_associations": diagnostics["nearby_associations"],
                "new_landmarks": diagnostics["new_landmarks"],
                "removed_landmarks": diagnostics["removed_landmarks"],
                "visible_landmarks": diagnostics[
                    "visible_landmarks"
                ],
                "map_coverage_ratio": diagnostics[
                    "map_coverage_ratio"
                ],
                "map_expansion_coverage_threshold": diagnostics[
                    "map_expansion_coverage_threshold"
                ],
                "initialization_frames": diagnostics[
                    "initialization_frames"
                ],
                "initialization_candidates": diagnostics[
                    "initialization_candidates"
                ],
                "initialization_confirmed": diagnostics[
                    "initialization_confirmed"
                ],
                "initialization_matches": diagnostics[
                    "initialization_matches"
                ],
                "landmarks": len(tracker.landmarks),
                "keyframe_added": diagnostics["keyframe_added"],
                "keyframes": len(tracker.keyframes),
                "tracked": int(result is not None),
            }
        )

        if SAVE_TRACKING_TOP_VIEW:
            tracking_top_view_states.append(
                create_tracking_top_view_state(
                    tracker,
                    result,
                    frame.shape,
                    frame_index,
                )
            )

        if SAVE_DIAGNOSTIC_VIDEO or SHOW_PREVIEW:
            preview = diagnostic_frame(
                frame,
                tracker,
                result,
                positions,
                feature_roi_bottom_fraction,
                0,
                0,
                tracking_time_ms,
            )
            if video_writer is not None:
                video_writer.write(preview)
            if SHOW_PREVIEW:
                cv2.imshow("Camera skin tracking", preview)
                if cv2.waitKey(1) == 27:
                    break

        if frame_index % 100 == 0:
            print(f"Frame {frame_index}/{frame_count}, keyframes: {len(tracker.keyframes)}")
    tracking_wall_time_s = time.perf_counter() - tracking_wall_started

    capture.release()
    if video_writer is not None:
        video_writer.release()
    cv2.destroyAllWindows()

    if SAVE_TRACKING_TOP_VIEW:
        tracking_top_view_path = output_dir / "tracking_top_view.mp4"
        save_tracking_top_view(
            global_map,
            tracking_top_view_states,
            tracking_top_view_path,
            TOP_VIEW_VIDEO_FPS,
            TOP_VIEW_VIDEO_SIZE_PX,
            TOP_VIEW_PADDING_MM,
        )

    average_tracking_time_ms = np.mean(tracking_times_ms)
    median_tracking_time_ms = np.median(tracking_times_ms)
    p95_tracking_time_ms = np.percentile(tracking_times_ms, 95)
    tracking_fps = 1000.0 / average_tracking_time_ms

    csv_path = output_dir / "camera.csv"
    camera_gt_path = output_dir / "camera_gt.csv"
    position_plot_path = output_dir / "position.png"
    orientation_plot_path = output_dir / "orientation.png"
    timing_plot_path = output_dir / "timing_diagnostics.png"
    tracking_quality_plot_path = (
        output_dir / "tracking_quality_diagnostics.png"
    )
    save_results_csv(rows, csv_path)
    # TCP poses tracked on the frozen map -> gamma_reconstruction.
    tracking_poses_path = save_tcp_pose_track(
        output_dir / "poses_tracking.npz",
        timestamps=tcp_pose_timestamps,
        frames=tcp_pose_frames,
        map_to_tcp=np.asarray(tcp_poses_map).reshape(-1, 4, 4),
        valid=[row["tracked"] == 1 for row in rows],
        source="tracking",
        coordinate_frame=global_map.coordinate_frame,
    )
    save_timing_diagnostics(
        rows,
        timing_plot_path,
        recording_name,
    )
    save_3d_tracking_diagnostics(
        rows,
        ground_truth_path,
        tracking_quality_plot_path,
        recording_name,
        cylinder_orientation,
    )
    position_rmse, orientation_rmse = create_comparison_plots(
        rows,
        ground_truth_path,
        position_plot_path,
        orientation_plot_path,
        camera_gt_path,
        recording_name,
        cylinder_orientation,
    )
    tracked_frames = sum(row["tracked"] for row in rows)
    tracked_percent = 100.0 * tracked_frames / len(rows)
    metrics = {
        "recording": recording_name,
        "position_rmse_mm": float(position_rmse),
        "orientation_rmse_deg": float(orientation_rmse),
        "tracked_percent": tracked_percent,
        "mean_tracking_time_ms": float(average_tracking_time_ms),
        "median_tracking_time_ms": float(median_tracking_time_ms),
        "p95_tracking_time_ms": float(p95_tracking_time_ms),
        "tracking_fps": float(tracking_fps),
        "map_build_wall_time_s": float(map_build_wall_time_s),
        "mapping_online_wall_time_s": float(
            map_builder.last_online_wall_time_s
        ),
        "mapping_offline_wall_time_s": float(
            map_builder.last_offline_wall_time_s
        ),
        "tracking_wall_time_s": float(tracking_wall_time_s),
        "feature_roi_bottom_fraction": (
            feature_roi_bottom_fraction
        ),
        "mapping_start_frame": mapping_start_frame,
        "mapping_end_frame": mapping_end_frame,
        "tracking_start_frame": tracking_start_frame,
        "reconstruction_method": reconstruction_method,
        "feature_type": feature_type,
        "mapping_detected_max_features": mapping_detected_max_features,
        "mapping_max_features": mapping_max_features,
        "tracking_max_features": tracking_max_features,
        "keyframe_interval": keyframe_interval,
        "every_frame_until_frame": every_frame_until_frame,
        "every_frame_from_frame": every_frame_from_frame,
        "boundary_frame_interval": boundary_frame_interval,
        "mapping_recent_pair_count": mapping_recent_pair_count,
        "mapping_motion_targets_px": list(mapping_motion_targets_px),
        "aruco_size_mm": aruco_size_mm,
        "cylinder_orientation": cylinder_orientation,
        "map_landmarks": len(tracker.landmarks),
        "map_candidate_landmarks": len(global_map.candidate_positions),
        "mapping_position_rmse_mm": float(mapping_position_rmse),
        "mapping_orientation_rmse_deg": float(mapping_orientation_rmse),
        "mapping_registered_percent": float(mapping_registered_percent),
    }
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(f"Saved: {csv_path}")
    print(f"Saved: {mapping_poses_path}")
    print(f"Saved: {tracking_poses_path}")
    print(f"Saved: {camera_gt_path}")
    print(f"Saved: {position_plot_path}")
    print(f"Saved: {orientation_plot_path}")
    print(f"Saved: {timing_plot_path}")
    print(f"Saved: {tracking_quality_plot_path}")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {output_dir / 'mapping_camera_vs_gt.csv'}")
    print(f"Saved: {output_dir / 'mapping_position_vs_gt.png'}")
    print(f"Saved: {output_dir / 'mapping_orientation_vs_gt.png'}")
    if SAVE_DIAGNOSTIC_VIDEO:
        print(f"Saved: {video_path_output}")
    if SAVE_MAP_BUILD_TOP_VIEW:
        print(f"Saved: {map_build_top_view_path}")
    if SAVE_TRACKING_TOP_VIEW:
        print(f"Saved: {tracking_top_view_path}")
    print(f"Position RMSE: {position_rmse:.2f} mm")
    print(f"Orientation RMSE: {orientation_rmse:.2f} deg")
    print(
        "Final mapping BA RMSE: "
        f"{mapping_position_rmse:.2f} mm | "
        f"{mapping_orientation_rmse:.2f} deg"
    )
    print(
        f"Tracking time: mean {average_tracking_time_ms:.1f} ms/frame | "
        f"median {median_tracking_time_ms:.1f} ms | "
        f"p95 {p95_tracking_time_ms:.1f} ms | "
        f"{tracking_fps:.1f} FPS"
    )
    return metrics


def main():
    run_tracking(
        RECORDING_NAME,
        RESULTS_DIR / RECORDING_NAME,
        PROJECT_DIR / "Data" / DATA_FOLDER,
        FEATURE_ROI_BOTTOM_FRACTION,
        reconstruction_method=RECONSTRUCTION_METHOD,
        mapping_start_frame=MAPPING_START_FRAME,
        mapping_end_frame=MAPPING_END_FRAME,
        tracking_start_frame=TRACKING_START_FRAME,
        feature_type=FEATURE_TYPE,
        mapping_detected_max_features=MAPPING_DETECTED_MAX_FEATURES,
        mapping_max_features=MAPPING_MAX_FEATURES,
        tracking_max_features=TRACKING_MAX_FEATURES,
        keyframe_interval=KEYFRAME_INTERVAL,
        every_frame_until_frame=MAPPING_EVERY_FRAME_UNTIL_FRAME,
        every_frame_from_frame=MAPPING_EVERY_FRAME_FROM_FRAME,
        boundary_frame_interval=MAPPING_BOUNDARY_FRAME_INTERVAL,
        mapping_recent_pair_count=MAPPING_RECENT_PAIR_COUNT,
        mapping_motion_targets_px=MAPPING_MOTION_TARGETS_PX,
        aruco_size_mm=ARUCO_SIZE_MM,
        seed_corners_fraction=SEED_CORNERS_FRACTION,
        cylinder_orientation=CYLINDER_ORIENTATION,
    )


if __name__ == "__main__":
    main()
