"""Unpack a saved camera recording into the frame folders read by tracking.

    raw/camera/<recording>.<video> + raw/camera/<recording>.csv (start_timestamp)
        ->  input/camera/mapping/frames/*.png  + timestamps/*.csv   frames start..end
            input/camera/tracking/frames/*.png + timestamps/*.csv   frames after end

Files are named by the frame index in the video. Frames are assumed to be evenly
spaced: timestamp = start_timestamp + index / CAMERA_FPS.

Usage:
    python unpack_camera.py 2026-11-28_patient01 --mapping-start-frame 60 --mapping-end-frame 574
"""

import csv
from pathlib import Path

from run_session import CAMERA_MAPPING_DIR
from unpack_common import (
    FrameWriter,
    create_parser,
    find_recording,
    read_video_frames,
    session_path,
)

# Session folders, relative to the session root.
RAW_CAMERA_DIR = Path("raw/camera")                  # <recording>.<video> + <recording>.csv (start_timestamp)
CAMERA_TRACKING_DIR = Path("input/camera/tracking")  # frames for the later tracking on the map

CAMERA_FPS = 15.0


def load_start_timestamp(path):
    with path.open(newline="", encoding="utf-8") as file:
        return float(next(csv.DictReader(file))["start_timestamp"])


def main():
    parser = create_parser(__doc__)
    parser.add_argument("--mapping-start-frame", type=int, default=0, help="First mapping frame.")
    parser.add_argument("--mapping-end-frame", type=int, default=None,
                        help="Last mapping frame (inclusive); later frames go to tracking. Default: whole video.")
    arguments = parser.parse_args()
    session = session_path(arguments)
    start, end = arguments.mapping_start_frame, arguments.mapping_end_frame
    if end is not None and end < start:
        parser.error("--mapping-end-frame must not be before --mapping-start-frame")

    video_path, timestamps_path = find_recording(session / RAW_CAMERA_DIR)
    start_timestamp = load_start_timestamp(timestamps_path)

    mapping = FrameWriter(session / CAMERA_MAPPING_DIR)
    tracking = FrameWriter(session / CAMERA_TRACKING_DIR)
    for index, frame in enumerate(read_video_frames(video_path)):
        if index < start:
            continue
        writer = mapping if end is None or index <= end else tracking
        writer.write(index, frame, start_timestamp + index / CAMERA_FPS)
        if index % 500 == 0:
            print(f"Frame {index}")
    if mapping.count == 0:
        raise RuntimeError(f"No mapping frames read from {video_path}")
    print(f"Mapping:  {mapping.count} frames -> {session / CAMERA_MAPPING_DIR}")
    print(f"Tracking: {tracking.count} frames -> {session / CAMERA_TRACKING_DIR}")


if __name__ == "__main__":
    main()
