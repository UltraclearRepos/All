"""2D segmentation of tracked US frames (no poses needed).

    <input-dir>/frames/*.png + <input-dir>/timestamps/*.csv
        ->  <output-dir>/us_labels.npz  (+ <output-dir>/overlays/ with --overlays)

--watch: frames are still being recorded; each is segmented as it arrives, until
<input-dir>/finished exists.

Settings: config_orchestrator.py.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from config_orchestrator import SPACING_XY_MM
from src.segmentation.runner import segment_frames_folder

OUTPUT_FILENAME = "us_labels.npz"  # labels (N,H,W) 0/1/2, timestamps, spacing_xy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overlays", action="store_true", help="Save PNG overlays of every frame.")
    parser.add_argument("--watch", action="store_true", help="Segment frames as they are recorded.")
    arguments = parser.parse_args()

    if SPACING_XY_MM is None:
        raise ValueError("Set SPACING_XY_MM in config_orchestrator.py")
    segment_frames_folder(
        arguments.input_dir,
        arguments.output_dir / OUTPUT_FILENAME,
        SPACING_XY_MM,
        images_dir=arguments.output_dir / "overlays" if arguments.overlays else None,
        watch=arguments.watch,
    )


if __name__ == "__main__":
    main()
