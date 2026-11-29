"""Build the frozen camera map only (no tracking, no Dobot ground truth).

Same mapping as camera_tracking.run_tracking: frame-by-frame mapping pass,
then the offline SfM/BA part.

    <input-dir>/<one video> + <input-dir>/video_timestamps.csv
        ->  <output-dir>/map/global_map.npz, <output-dir>/poses_mapping.npz,
            mapping diagnostics, build_map_summary.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MODULE_DIR = SCRIPT_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from camera_tracking import (
    ARUCO_SIZE_MM,
    CYLINDER_ORIENTATION,
    FEATURE_ROI_BOTTOM_FRACTION,
    FEATURE_TYPE,
    KEYFRAME_INTERVAL,
    MAPPING_BOUNDARY_FRAME_INTERVAL,
    MAPPING_DETECTED_MAX_FEATURES,
    MAPPING_EVERY_FRAME_FROM_FRAME,
    MAPPING_EVERY_FRAME_UNTIL_FRAME,
    MAPPING_FEATURE_VIDEO_FPS,
    MAPPING_MAX_FEATURES,
    MAPPING_MOTION_TARGETS_PX,
    MAPPING_RECENT_PAIR_COUNT,
    RECONSTRUCTION_METHOD,
    SAVE_MAP_BUILD_TOP_VIEW,
    SAVE_MAPPING_FEATURE_VIDEO,
    SEED_CORNERS_FRACTION,
    TOP_VIEW_PADDING_MM,
    TOP_VIEW_VIDEO_FPS,
    TOP_VIEW_VIDEO_SIZE_PX,
    build_map,
    load_video_start_timestamp,
)
from visualization.top_view_visualization import save_map_build_top_view
from visualization.tracking_visualization import (
    save_mapping_feature_video,
    save_skin_mask_initialization_diagnostics,
)

LAST_FRAME = 10**12  # "until the end of the video"
VIDEO_SUFFIXES = (".webm", ".mp4", ".avi", ".mkv")
VIDEO_TIMESTAMPS_FILENAME = "video_timestamps.csv"  # start_timestamp, same clock as US/detector


def find_camera_inputs(input_dir):
    videos = [path for path in sorted(input_dir.iterdir()) if path.suffix.lower() in VIDEO_SUFFIXES]
    if len(videos) != 1:
        raise FileNotFoundError(f"Expected exactly one camera video in {input_dir}, found {len(videos)}")
    return videos[0], input_dir / VIDEO_TIMESTAMPS_FILENAME


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mapping-start-frame", type=int, default=0)
    parser.add_argument("--mapping-end-frame", type=int, default=LAST_FRAME)
    parser.add_argument("--cylinder-orientation", choices=("horizontal", "vertical"),
                        default=CYLINDER_ORIENTATION)
    parser.add_argument("--feature-roi-bottom-fraction", type=float, default=FEATURE_ROI_BOTTOM_FRACTION)
    parser.add_argument("--reconstruction-method", choices=("global", "incremental"),
                        default=RECONSTRUCTION_METHOD)
    parser.add_argument("--aruco-size-mm", type=float, default=ARUCO_SIZE_MM)
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    output_dir = arguments.output_dir
    video_path, video_timestamps_path = find_camera_inputs(arguments.input_dir)
    started = time.perf_counter()
    mapping = build_map(
        video_path,
        output_dir,
        arguments.feature_roi_bottom_fraction,
        load_video_start_timestamp(video_timestamps_path),
        reconstruction_method=arguments.reconstruction_method,
        mapping_start_frame=arguments.mapping_start_frame,
        mapping_end_frame=arguments.mapping_end_frame,
        feature_type=FEATURE_TYPE,
        mapping_detected_max_features=MAPPING_DETECTED_MAX_FEATURES,
        mapping_max_features=MAPPING_MAX_FEATURES,
        keyframe_interval=KEYFRAME_INTERVAL,
        every_frame_until_frame=MAPPING_EVERY_FRAME_UNTIL_FRAME,
        every_frame_from_frame=MAPPING_EVERY_FRAME_FROM_FRAME,
        boundary_frame_interval=MAPPING_BOUNDARY_FRAME_INTERVAL,
        mapping_recent_pair_count=MAPPING_RECENT_PAIR_COUNT,
        mapping_motion_targets_px=MAPPING_MOTION_TARGETS_PX,
        aruco_size_mm=arguments.aruco_size_mm,
        seed_corners_fraction=SEED_CORNERS_FRACTION,
        cylinder_orientation=arguments.cylinder_orientation,
    )
    global_map = mapping["global_map"]

    if SAVE_MAPPING_FEATURE_VIDEO:
        save_mapping_feature_video(
            video_path,
            global_map,
            output_dir / "mapping_features.mp4",
            MAPPING_FEATURE_VIDEO_FPS,
            arguments.feature_roi_bottom_fraction,
        )
    save_skin_mask_initialization_diagnostics(mapping["mapping_feature_matching"], output_dir)
    if SAVE_MAP_BUILD_TOP_VIEW:
        save_map_build_top_view(
            global_map,
            output_dir / "map_build_top_view.mp4",
            TOP_VIEW_VIDEO_FPS,
            TOP_VIEW_VIDEO_SIZE_PX,
            TOP_VIEW_PADDING_MM,
        )

    map_builder = mapping["map_builder"]
    summary = {
        "video": str(video_path),
        "map_path": str(output_dir / "map" / "global_map.npz"),
        "mapping_poses_path": str(mapping["mapping_poses_path"]),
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
