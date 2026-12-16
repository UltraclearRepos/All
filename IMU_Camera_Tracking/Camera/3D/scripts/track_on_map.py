"""Track the probe on the frozen camera map, frame by frame.

    <map-dir>/map/global_map.npz                                (build_map.py)
    <map-dir>/map/skin_model.npz                                skin mask model of the mapping pass (build_map.py)
    <input-dir>/frames/*.png + <input-dir>/timestamps/*.csv     (frames after the mapping pass)
        ->  <output-dir>/poses/<timestamp>.npz  T_map_probe of one frame, written right after that frame
                                              (NaN + valid=False when lost)
            <output-dir>/tracking.csv         per-frame pose, matches, inliers and timings (row appended per frame)
            <output-dir>/poses_tracking.png, timing_diagnostics.png,
            tracking.mp4, tracking_top_view.mp4, track_on_map_summary.json

Poses are in the map frame of the mapping pass (same frame as poses_mapping.npz and
the US reconstruction), probe frame from T_camera_probe in coordinate_frames.py.

--watch: frames are still being recorded (real time): every step tracks only the newest
frame and skips those that arrived meanwhile, until <input-dir>/finished exists.

A run adds to the poses and tracking.csv rows of earlier runs in the output folder (plots and
summary cover this run only); frames up to the last one in tracking.csv are skipped, so new
frames must be numbered on after the earlier ones. A fresh run needs a new output folder.

Settings: config_orchestrator.py.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = MODULE_DIR.parents[1]
sys.path.insert(0, str(MODULE_DIR))
os.environ.setdefault("TORCH_HOME", str(PROJECT_DIR / ".venv" / "torch_cache"))

import cv2
import numpy as np

import config_orchestrator as config
from geometry.coordinate_frames import get_camera_to_probe_transform
from geometry.probe_poses import probe_poses_from_camera, save_probe_pose_frame
from mapping.adaptive_skin_mask import SKIN_MODEL_FILE, AdaptiveSkinMask
from mapping.feature_matching import LightGlueFeatureMatching
from mapping.frame_folder import iterate_frames, iterate_latest_frames
from mapping.mapping_data import load_frozen_map
from tracking.skin_map_tracker import SkinMapTracker, start_timer, elapsed_ms
from visualization.pose_plot import save_pose_plot
from visualization.top_view_visualization import (
    create_tracking_top_view_state,
    save_tracking_top_view,
)
from visualization.tracking_visualization import diagnostic_frame, save_timing_diagnostics

# Scalar tracker diagnostics copied to tracking.csv.
DIAGNOSTIC_FIELDS = (
    "tracking_method",
    "matches",
    "inliers",
    "pnp_inlier_ratio",
    "visible_landmarks",
    "map_coverage_ratio",
    "feature_extraction_ms",
    "global_map_projection_ms",
    "lightglue_ms",
    "optical_flow_ms",
    "pnp_ransac_ms",
    "pnp_refine_ms",
    "map_coverage_ms",
    "map_update_ms",
)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map-dir", type=Path, required=True, help="build_map.py output (contains map/global_map.npz).")
    parser.add_argument("--input-dir", type=Path, required=True, help="Frame folder of the tracking pass.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many frames (testing).")
    parser.add_argument("--watch", action="store_true", help="Track the newest frame while frames are recorded.")
    parser.add_argument("--no-videos", action="store_true", help="Save no videos, whatever the config says.")
    return parser.parse_args()


def create_skin_mask(skin_model_path):
    """The skin model learned while mapping (build_map.py), adapted further frame by frame."""
    if not config.USE_ADAPTIVE_SKIN_MASK:
        return None
    skin_mask = AdaptiveSkinMask(seed_corners_fraction=config.SEED_CORNERS_FRACTION)
    skin_mask.load(skin_model_path)
    return skin_mask


def create_tracker(global_map, skin_model_path):
    feature_matching = LightGlueFeatureMatching(
        config.FEATURE_ROI_BOTTOM_FRACTION,
        feature_type=config.FEATURE_TYPE,
        max_features=config.TRACKING_MAX_FEATURES,
        mask_aruco_features=config.MASK_ARUCO_FEATURES,
        aruco_size_mm=config.ARUCO_SIZE_MM,
        aruco_mask_margin_mm=config.ARUCO_MASK_MARGIN_MM,
        adaptive_skin_mask=create_skin_mask(skin_model_path),
    )
    return SkinMapTracker(
        np.load(config.CAMERA_MATRIX_PATH),
        np.load(config.DISTORTION_PATH),
        feature_roi_bottom_fraction=config.FEATURE_ROI_BOTTOM_FRACTION,
        global_map=global_map,
        feature_matching=feature_matching,
    )


def map_to_probe_pose(result, camera_to_probe):
    """T_map_probe from the PnP result (R, t map -> camera)."""
    camera_to_map_rotation = result["R"].T
    camera_position_map = -camera_to_map_rotation @ result["t"].reshape(3)
    return probe_poses_from_camera(camera_position_map, camera_to_map_rotation, camera_to_probe)[0]


def main():
    arguments = parse_arguments()
    output_dir = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    save_video = config.SAVE_TRACKING_VIDEO and not arguments.no_videos
    save_top_view = config.SAVE_TRACKING_TOP_VIEW and not arguments.no_videos

    map_path = arguments.map_dir / "map" / "global_map.npz"
    global_map = load_frozen_map(map_path)
    tracker = create_tracker(global_map, arguments.map_dir / "map" / SKIN_MODEL_FILE)
    camera_to_probe = get_camera_to_probe_transform(
        config.PROBE_AXES_IN_CAMERA, config.CAMERA_ROTATION_IN_PROBE_DEG, config.CAMERA_POSITION_IN_PROBE_MM
    )
    print(f"Map: {map_path} ({len(global_map.positions)} landmarks, frame '{global_map.coordinate_frame}')")

    poses_dir = output_dir / "poses"
    poses_dir.mkdir(exist_ok=True)
    csv_path = output_dir / "tracking.csv"
    appending = csv_path.exists() and csv_path.stat().st_size > 0
    # Frames up to the last one tracked before belong to earlier runs (the recording
    # numbers on after them); they are not tracked again.
    last_earlier_frame = -1
    if appending:
        with csv_path.open(newline="", encoding="utf-8") as file:
            last_earlier_frame = max((int(row["frame"]) for row in csv.DictReader(file)), default=-1)
    csv_file = csv_path.open("a" if appending else "w", newline="", encoding="utf-8")
    csv_writer = None

    timestamps, frames, poses, rows = [], [], [], []
    top_view_states = []
    video_writer = None
    frame_files = iterate_latest_frames(arguments.input_dir) if arguments.watch else iterate_frames(arguments.input_dir)
    for frame_file in frame_files:
        if arguments.max_frames is not None and len(frames) >= arguments.max_frames:
            break
        if frame_file.index <= last_earlier_frame:
            continue
        image = frame_file.read_image()
        timestamp = frame_file.read_timestamp()

        was_initialized = tracker.initialized
        tracking_started = start_timer()
        result = tracker.track(image)
        tracking_time_ms = elapsed_ms(tracking_started)
        if result is not None and not was_initialized:
            print(f"Tracking initialized at frame {frame_file.index}")

        pose = np.full((4, 4), np.nan) if result is None else map_to_probe_pose(result, camera_to_probe)
        timestamps.append(timestamp)
        frames.append(frame_file.index)
        poses.append(pose)
        diagnostics = tracker.last_diagnostics
        rows.append({
            "frame": frame_file.index,
            "timestamp": timestamp,
            "tracked": int(result is not None),
            "x_mm": pose[0, 3],
            "y_mm": pose[1, 3],
            "z_mm": pose[2, 3],
            "tracking_time_ms": tracking_time_ms,
            **{field: diagnostics.get(field, np.nan) for field in DIAGNOSTIC_FIELDS},
        })

        # Saved before the next frame is read, so the pose is available while tracking runs.
        save_probe_pose_frame(
            poses_dir, timestamp, frame_file.index, pose, result is not None,
            "tracking", global_map.coordinate_frame,
        )
        if csv_writer is None:
            csv_writer = csv.DictWriter(csv_file, fieldnames=rows[-1].keys())
            if not appending:  # appended rows go under the header of the earlier run
                csv_writer.writeheader()
        csv_writer.writerow(rows[-1])
        csv_file.flush()

        if save_top_view:
            top_view_states.append(create_tracking_top_view_state(tracker, result, image.shape, frame_file.index))
        if save_video:
            if video_writer is None:
                height, width = image.shape[:2]
                video_writer = cv2.VideoWriter(
                    str(output_dir / "tracking.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    config.TRACKING_VIDEO_FPS,
                    (width, height),
                )
            # diagnostic_frame prints only the last position.
            video_writer.write(diagnostic_frame(
                image, tracker, result, [pose[:3, 3]],
                config.FEATURE_ROI_BOTTOM_FRACTION, 0, 0, tracking_time_ms,
            ))
        if len(frames) % 100 == 0:
            tracked = sum(row["tracked"] for row in rows)
            print(f"Frame {frame_file.index}: tracked {tracked}/{len(rows)}")

    csv_file.close()
    if video_writer is not None:
        video_writer.release()
    if not frames:
        raise RuntimeError(f"No frames tracked from {arguments.input_dir}")

    poses = np.asarray(poses)
    valid = np.isfinite(poses).all(axis=(1, 2))
    save_pose_plot(
        output_dir / "poses_tracking.png", timestamps, poses[:, :3, 3], poses[:, :3, :3],
        "Tracking probe poses", "map frame",
    )
    save_timing_diagnostics(rows, output_dir / "timing_diagnostics.png", arguments.input_dir.name)
    if save_top_view:
        save_tracking_top_view(
            global_map, top_view_states, output_dir / "tracking_top_view.mp4",
            config.TOP_VIEW_VIDEO_FPS, config.TOP_VIEW_VIDEO_SIZE_PX, config.TOP_VIEW_PADDING_MM,
        )

    tracking_times = np.array([row["tracking_time_ms"] for row in rows])
    summary = {
        "input": str(arguments.input_dir),
        "map_path": str(map_path),
        "tracking_pose_frames_dir": str(poses_dir),
        "coordinate_frame": global_map.coordinate_frame,
        "frames": len(frames),
        "tracked_frames": int(valid.sum()),
        "tracked_percent": float(100.0 * valid.mean()),
        "mean_tracking_time_ms": float(tracking_times.mean()),
        "p95_tracking_time_ms": float(np.percentile(tracking_times, 95)),
        "total_seconds": time.perf_counter() - started,
    }
    with (output_dir / "track_on_map_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Tracked {summary['tracked_frames']}/{summary['frames']} frames ({summary['tracked_percent']:.1f} %)")
    print(f"Saved: {poses_dir}")


if __name__ == "__main__":
    main()
