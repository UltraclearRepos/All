"""Camera frames stored as separate files.

    <input-dir>/frames/000000.png, 000001.png, ...      file name = frame index
    <input-dir>/timestamps/000000.csv, 000001.csv, ...  one number: frame time [s]
    <input-dir>/finished                                watch modes: the recording is over

A frame is complete once its timestamp file exists (it is written after the image).
"""

import time
from pathlib import Path
from typing import NamedTuple

import cv2

FINISHED_MARKER = "finished"  # same name in orchestrator/run_session_online.py
WATCH_POLL_S = 0.05


class FrameFile(NamedTuple):
    index: int
    image_path: Path
    timestamp_path: Path

    def read_image(self):
        image = cv2.imread(str(self.image_path))
        if image is None:
            raise RuntimeError(f"Could not read frame: {self.image_path}")
        return image

    def read_timestamp(self):
        return float(self.timestamp_path.read_text(encoding="utf-8"))


def iterate_frames(input_dir, watch=False):
    """Yield frames in index order. Nothing is decoded here, so skipped frames cost nothing.

    watch=False: the frames in the folder now are the whole recording.
    watch=True:  frames still being recorded; wait for each next one until
                 <input-dir>/finished exists and every frame has been yielded.
    """
    input_dir = Path(input_dir)
    if watch:
        yield from _watch_frames(input_dir)
        return
    paths = sorted((input_dir / "frames").glob("*.png"), key=lambda path: int(path.stem))
    if not paths:
        raise FileNotFoundError(f"No PNG frames in {input_dir / 'frames'}")
    for path in paths:
        yield FrameFile(int(path.stem), path, input_dir / "timestamps" / f"{path.stem}.csv")


def _watch_frames(input_dir):
    last_index = -1
    while True:
        finished = (input_dir / FINISHED_MARKER).exists()  # before listing: no frame is missed
        new = sorted(
            (path for path in (input_dir / "timestamps").glob("*.csv") if int(path.stem) > last_index),
            key=lambda path: int(path.stem),
        )
        for path in new:
            last_index = int(path.stem)
            yield FrameFile(last_index, input_dir / "frames" / f"{path.stem}.png", path)
        if new:
            continue
        if finished:
            return
        time.sleep(WATCH_POLL_S)


def iterate_latest_frames(input_dir):
    """Frames still being recorded, for real-time use: every step yields only the newest complete
    frame and skips those that arrived meanwhile, so the delay stays at one frame. Ends when
    <input-dir>/finished exists and the newest frame has been yielded."""
    input_dir = Path(input_dir)
    last_index = -1
    while True:
        finished = (input_dir / FINISHED_MARKER).exists()  # before listing: the last frame is not missed
        newest = max((input_dir / "timestamps").glob("*.csv"), key=lambda path: int(path.stem), default=None)
        if newest is not None and int(newest.stem) > last_index:
            last_index = int(newest.stem)
            yield FrameFile(last_index, input_dir / "frames" / f"{newest.stem}.png", newest)
            continue
        if finished:
            return
        time.sleep(WATCH_POLL_S)
