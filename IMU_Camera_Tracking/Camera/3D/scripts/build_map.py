"""Build the frozen camera map: frame-by-frame mapping pass, then the offline SfM/BA part.

    <input-dir>/frames/*.png + <input-dir>/timestamps/*.csv  (all frames belong to the mapping pass)
        ->  <output-dir>/map/global_map.npz, <output-dir>/map/skin_model.npz (skin mask for tracking),
            <output-dir>/poses_mapping.npz,
            mapping diagnostics, build_map_summary.json

--watch: frames are still being recorded; each is processed as it arrives, until
<input-dir>/finished exists (then the offline SfM/BA part runs).

Settings: config_orchestrator.py.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = MODULE_DIR.parents[1]
sys.path.insert(0, str(MODULE_DIR))
os.environ.setdefault("TORCH_HOME", str(PROJECT_DIR / ".venv" / "torch_cache"))

import numpy as np

import config_orchestrator as config
from geometry.coordinate_frames import get_camera_to_probe_transform
from geometry.probe_poses import save_probe_pose_track, probe_poses_from_camera
from mapping.adaptive_skin_mask import SKIN_MODEL_FILE, AdaptiveSkinMask
from mapping.feature_matching import LightGlueFeatureMatching
from mapping.skin_map_builder import SkinMapBuilder
from visualization.pose_plot import save_pose_plot
from visualization.top_view_visualization import save_map_build_top_view
from visualization.tracking_visualization import (
    save_mapping_feature_video,
    save_skin_mask_initialization_diagnostics,
)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--watch", action="store_true", help="Process frames as they are recorded.")
    parser.add_argument("--no-videos", action="store_true", help="Save no videos, whatever the config says.")
    return parser.parse_args()


def create_feature_matching():
    return LightGlueFeatureMatching(
        config.FEATURE_ROI_BOTTOM_FRACTION,
        feature_type=config.FEATURE_TYPE,
        max_features=config.MAPPING_DETECTED_MAX_FEATURES,
        mask_aruco_features=config.MASK_ARUCO_FEATURES,
        aruco_size_mm=config.ARUCO_SIZE_MM,
        aruco_mask_margin_mm=config.ARUCO_MASK_MARGIN_MM,
        adaptive_skin_mask=(
            AdaptiveSkinMask(seed_corners_fraction=config.SEED_CORNERS_FRACTION)
            if config.USE_ADAPTIVE_SKIN_MASK
            else None
        ),
    )


def create_map_builder(feature_matching):
    return SkinMapBuilder(
        np.load(config.CAMERA_MATRIX_PATH),
        np.load(config.DISTORTION_PATH),
        feature_matching,
        config.RECONSTRUCTION_METHOD,
        config.KEYFRAME_INTERVAL,
        config.MAPPING_EVERY_FRAME_UNTIL_FRAME,
        config.MAPPING_BOUNDARY_FRAME_INTERVAL,
        config.MAPPING_RECENT_PAIR_COUNT,
        config.MAPPING_MOTION_TARGETS_PX,
        config.MAPPING_MAX_FEATURES,
        config.MAPPING_FEATURE_GRID_ROWS,
        config.MAPPING_FEATURE_GRID_COLUMNS,
        config.GLOBAL_MAP_REPROJECTION_ERROR_WEIGHT,
        config.ARUCO_SIZE_MM,
    )


def save_mapping_poses(global_map, path):
    """Probe poses of the registered mapping keyframes -> US_reconstruction (and their plot)."""
    map_to_probe = probe_poses_from_camera(
        global_map.mapping_camera_positions,
        global_map.mapping_camera_rotations,
        get_camera_to_probe_transform(
            config.PROBE_AXES_IN_CAMERA, config.CAMERA_ROTATION_IN_PROBE_DEG, config.CAMERA_POSITION_IN_PROBE_MM
        ),
    )
    save_pose_plot(
        path.with_suffix(".png"),
        global_map.mapping_times_s,
        map_to_probe[:, :3, 3],
        map_to_probe[:, :3, :3],
        "Mapping probe poses",
        "map frame",
    )
    return save_probe_pose_track(
        path,
        timestamps=global_map.mapping_times_s,
        frames=global_map.mapping_frames,
        map_to_probe=map_to_probe,
        valid=np.ones(len(global_map.mapping_frames), dtype=bool),
        source="mapping",
        coordinate_frame=global_map.coordinate_frame,
    )


def save_diagnostics(input_dir, output_dir, global_map, feature_matching, save_videos=True):
    if config.SAVE_MAPPING_FEATURE_VIDEO and save_videos:
        save_mapping_feature_video(
            input_dir,
            global_map,
            output_dir / "mapping_features.mp4",
            config.MAPPING_FEATURE_VIDEO_FPS,
            config.FEATURE_ROI_BOTTOM_FRACTION,
        )
    save_skin_mask_initialization_diagnostics(feature_matching, output_dir)
    if config.SAVE_MAP_BUILD_TOP_VIEW and save_videos:
        save_map_build_top_view(
            global_map,
            output_dir / "map_build_top_view.mp4",
            config.TOP_VIEW_VIDEO_FPS,
            config.TOP_VIEW_VIDEO_SIZE_PX,
            config.TOP_VIEW_PADDING_MM,
        )


def main():
    arguments = parse_arguments()
    input_dir, output_dir = arguments.input_dir, arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    feature_matching = create_feature_matching()
    map_builder = create_map_builder(feature_matching)
    global_map = map_builder.build(
        input_dir,
        output_dir / "map",
        diagnostics_output_dir=output_dir,
        save_pairing_video=config.SAVE_MAPPING_PAIRING_VIDEO and not arguments.no_videos,
        watch=arguments.watch,
    )
    # Skin model at the end of the mapping pass: tracking starts from it (track_on_map.py)
    skin_mask = feature_matching.adaptive_skin_mask
    skin_model_path = output_dir / "map" / SKIN_MODEL_FILE
    if skin_mask is not None and skin_mask.save(skin_model_path):
        print(f"Saved: {skin_model_path}")
    poses_path = save_mapping_poses(global_map, output_dir / "poses_mapping.npz")
    save_diagnostics(input_dir, output_dir, global_map, feature_matching, save_videos=not arguments.no_videos)

    summary = {
        "input": str(input_dir),
        "map_path": str(output_dir / "map" / "global_map.npz"),
        "mapping_poses_path": str(poses_path),
        "coordinate_frame": global_map.coordinate_frame,
        "registered_mapping_frames": int(len(global_map.mapping_frames)),
        "extracted_mapping_frames": int(global_map.mapping_extracted_image_count),
        "map_landmarks": int(len(global_map.positions)),
        "mapping_online_wall_time_s": float(map_builder.last_online_wall_time_s),
        "mapping_offline_wall_time_s": float(map_builder.last_offline_wall_time_s),
        "total_seconds": time.perf_counter() - started,
    }
    with (output_dir / "build_map_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Saved: {summary['map_path']}")
    print(f"Saved: {summary['mapping_poses_path']}")


if __name__ == "__main__":
    main()
