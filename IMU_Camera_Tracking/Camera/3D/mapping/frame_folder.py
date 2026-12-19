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
LISTING_FALLBACK_S = 5.0  # watch: no next frame for this long -> one folder listing (gap in the numbering)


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


def _next_indices(timestamps_dir, last_index):
    """Indices after last_index whose timestamp file exists, probed one by one: the writer numbers
    the frames without gaps, so the cost does not grow with the number of frames in the folder."""
    indices = []
    while (timestamps_dir / f"{last_index + 1 + len(indices):06d}.csv").exists():
        indices.append(last_index + 1 + len(indices))
    return indices


def _listed_indices(timestamps_dir, last_index):
    """Fallback for a gap in the numbering: indices after last_index from a folder listing."""
    return sorted(index for index in (int(path.stem) for path in timestamps_dir.glob("*.csv")) if index > last_index)


def _frame_file(input_dir, index):
    return FrameFile(index, input_dir / "frames" / f"{index:06d}.png", input_dir / "timestamps" / f"{index:06d}.csv")


def _watch_frames(input_dir):
    timestamps_dir = input_dir / "timestamps"
    last_index, idle_since = -1, time.monotonic()
    while True:
        finished = (input_dir / FINISHED_MARKER).exists()  # before looking: no frame is missed
        new = _next_indices(timestamps_dir, last_index)
        if not new and (finished or time.monotonic() - idle_since > LISTING_FALLBACK_S):
            new = _listed_indices(timestamps_dir, last_index)
            idle_since = time.monotonic()
        for index in new:
            last_index = index
            yield _frame_file(input_dir, index)
        if new:
            idle_since = time.monotonic()
            continue
        if finished:
            return
        time.sleep(WATCH_POLL_S)


def iterate_latest_frames(input_dir):
    """Frames still being recorded, for real-time use: every step yields only the newest complete
    frame and skips those that arrived meanwhile, so the delay stays at one frame. Ends when
    <input-dir>/finished exists and the newest frame has been yielded."""
    input_dir = Path(input_dir)
    timestamps_dir = input_dir / "timestamps"
    last_index, idle_since = -1, time.monotonic()
    while True:
        finished = (input_dir / FINISHED_MARKER).exists()  # before looking: the last frame is not missed
        new = _next_indices(timestamps_dir, last_index)
        if not new and (finished or time.monotonic() - idle_since > LISTING_FALLBACK_S):
            new = _listed_indices(timestamps_dir, last_index)
            idle_since = time.monotonic()
        if new:
            last_index = new[-1]
            idle_since = time.monotonic()
            yield _frame_file(input_dir, last_index)
            continue
        if finished:
            return
        time.sleep(WATCH_POLL_S)
