"""Unpack a saved US recording into the frame folder read by segment_frames.py.

    raw/us/<recording>.<video> + raw/us/<recording>.csv (timestamp,frame_index)
        ->  input/us/mapping/frames/000000.png, ... (grayscale, sides cropped) + input/us/mapping/timestamps/000000.csv, ...
            frames 0..end-frame (default: the whole video)

Usage:
    python unpack_us.py 2026-11-28_patient01
    python unpack_us.py 2026-11-28_patient01 --end-frame 856
"""

import csv
from pathlib import Path

import cv2

from run_session import US_MAPPING_DIR
from unpack_common import (
    FrameWriter,
    create_parser,
    find_recording,
    read_video_frames,
    session_path,
)

# Session folder, relative to the session root.
RAW_US_DIR = Path("raw/us")  # <recording>.<video> + <recording>.csv (timestamp,frame_index)

# Columns of the US image in the video: first and one past the last (the rest are black bars).
CROP_COLUMNS = (113, 400)


def crop_sides(frame):
    first, end = CROP_COLUMNS
    if frame.shape[1] < end:
        raise ValueError(f"CROP_COLUMNS {CROP_COLUMNS} do not fit a frame {frame.shape[1]} px wide")
    return frame[:, first:end]


def load_timestamps(path):
    """Return {frame_index: timestamp} of the recording."""
    with path.open(newline="", encoding="utf-8") as file:
        return {int(row["frame_index"]): float(row["timestamp"]) for row in csv.DictReader(file)}


def main():
    parser = create_parser(__doc__)
    parser.add_argument("--end-frame", type=int, default=None,
                        help="Last US frame to unpack (inclusive). Default: whole video.")
    arguments = parser.parse_args()
    if arguments.end_frame is not None and arguments.end_frame < 0:
        parser.error("--end-frame must not be negative")
    session = session_path(arguments)
    video_path, timestamps_path = find_recording(session / RAW_US_DIR)
    timestamps = load_timestamps(timestamps_path)

    writer = FrameWriter(session / US_MAPPING_DIR)
    for index, frame in enumerate(read_video_frames(video_path)):
        if arguments.end_frame is not None and index > arguments.end_frame:
            break
        if index not in timestamps:
            raise RuntimeError(f"{video_path} has more frames than the CSV has timestamps ({len(timestamps)})")
        writer.write(index, crop_sides(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)), timestamps[index])
        if index % 500 == 0:
            print(f"Frame {index}")
    if arguments.end_frame is None and writer.count != len(timestamps):
        raise RuntimeError(f"{video_path} has {writer.count} frames, the CSV has {len(timestamps)} timestamps")
    print(f"US: {writer.count} frames -> {session / US_MAPPING_DIR}")


if __name__ == "__main__":
    main()
