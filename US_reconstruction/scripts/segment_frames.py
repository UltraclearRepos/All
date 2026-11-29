"""2D segmentation of tracked US frames (no poses needed).

    <input-dir>/us_frames.npz  ->  <output-dir>/us_labels.npz  (+ <output-dir>/overlays/ with --overlays)
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src.segmentation.runner import segment_frames_file

INPUT_FILENAME = "us_frames.npz"   # frames (N,H,W), timestamps (N,) [s], spacing_xy (2,) [mm/px]
OUTPUT_FILENAME = "us_labels.npz"  # labels (N,H,W) 0/1/2, timestamps, spacing_xy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overlays", action="store_true", help="Save PNG overlays of every frame.")
    arguments = parser.parse_args()

    segment_frames_file(
        arguments.input_dir / INPUT_FILENAME,
        arguments.output_dir / OUTPUT_FILENAME,
        images_dir=arguments.output_dir / "overlays" if arguments.overlays else None,
    )


if __name__ == "__main__":
    main()
