"""Shared by unpack_camera.py, unpack_us.py and unpack_detector.py."""

import argparse
import os
import shutil
from pathlib import Path

import cv2

from run_session import DATA_DIR

VIDEO_SUFFIXES = (".webm", ".mp4", ".avi", ".mkv")


def create_parser(description):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path, help="Session name in All/data (or a full path).")
    return parser


def session_path(arguments):
    return (DATA_DIR / arguments.session).resolve()


def find_recording(input_dir):
    """Return the only video in the folder and its timestamps: <video name>.csv."""
    videos = [path for path in sorted(input_dir.iterdir()) if path.suffix.lower() in VIDEO_SUFFIXES]
    if len(videos) != 1:
        raise FileNotFoundError(f"Expected exactly one video in {input_dir}, found {len(videos)}")
    timestamps_path = videos[0].with_suffix(".csv")
    if not timestamps_path.is_file():
        raise FileNotFoundError(f"Missing timestamps of the video: {timestamps_path}")
    return videos[0], timestamps_path


def read_video_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))
    while True:
        success, frame = capture.read()
        if not success:
            break
        yield frame
    capture.release()


class FrameWriter:
    """Writes <output-dir>/frames/<index>.png and <output-dir>/timestamps/<index>.csv."""

    def __init__(self, output_dir, append=False):
        """append=False: the folders are emptied first. append=True: the frames already there
        stay; next_index continues after the last of them."""
        self.frames_dir = output_dir / "frames"
        self.timestamps_dir = output_dir / "timestamps"
        self.count = 0
        for directory in (self.frames_dir, self.timestamps_dir):  # no leftovers of a longer recording
            if directory.exists() and not append:
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)
        self.next_index = 1 + max((int(path.stem) for path in self.timestamps_dir.glob("*.csv")), default=-1)

    def write(self, index, frame, timestamp):
        path = self.frames_dir / f"{index:06d}.png"
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError(f"Could not write {path}")
        # The timestamp goes last: a frame with a timestamp is complete. Written to a temporary
        # file and renamed, so a script watching the folder never reads it half-written.
        timestamp_path = self.timestamps_dir / f"{index:06d}.csv"
        temporary_path = timestamp_path.with_name(timestamp_path.name + ".tmp")
        temporary_path.write_text(f"{timestamp:.6f}\n", encoding="utf-8")
        os.replace(temporary_path, timestamp_path)
        self.count += 1
