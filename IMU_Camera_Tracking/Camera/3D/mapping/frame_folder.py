"""Camera frames stored as separate files.

    <input-dir>/frames/000000.png, 000001.png, ...      file name = frame index
    <input-dir>/timestamps/000000.csv, 000001.csv, ...  one number: frame time [s]
"""

from pathlib import Path
from typing import NamedTuple

import cv2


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


def iterate_frames(input_dir):
    """Yield frames in index order; the end of the folder is the end of the recording.

    Nothing is decoded here, so skipped frames cost nothing. Waiting for frames that
    are still being recorded belongs in this function.
    """
    input_dir = Path(input_dir)
    paths = sorted((input_dir / "frames").glob("*.png"), key=lambda path: int(path.stem))
    if not paths:
        raise FileNotFoundError(f"No PNG frames in {input_dir / 'frames'}")
    for path in paths:
        yield FrameFile(int(path.stem), path, input_dir / "timestamps" / f"{path.stem}.csv")
