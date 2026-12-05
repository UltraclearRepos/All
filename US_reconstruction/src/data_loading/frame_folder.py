"""US frames stored as separate files.

    <input-dir>/frames/000000.png, 000001.png, ...      file name = frame index
    <input-dir>/timestamps/000000.csv, 000001.csv, ...  one number: frame time [s]
    <input-dir>/finished                                watch mode: the recording is over

A frame is complete once its timestamp file exists (it is written after the image).
"""

import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

FINISHED_MARKER = "finished"  # same name in orchestrator/run_session_online.py
WATCH_POLL_S = 0.05


class FrameFile(NamedTuple):
    index: int
    image_path: Path
    timestamp_path: Path

    def read_image(self):
        """Return the grayscale image (H,W) as float32, values 0-255."""
        with Image.open(self.image_path) as image:
            return np.asarray(image.convert("L"), dtype=np.float32)

    def read_timestamp(self):
        return float(self.timestamp_path.read_text(encoding="utf-8"))


def iterate_frames(input_dir, watch=False):
    """Yield frames in index order.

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
            if last_index < 0:
                raise FileNotFoundError(f"No frames in {input_dir} (recording finished)")
            return
        time.sleep(WATCH_POLL_S)
