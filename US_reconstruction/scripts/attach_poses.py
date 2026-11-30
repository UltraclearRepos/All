"""Give every segmented US frame its pose from the camera map.

Mapping probe poses are interpolated to the US timestamps and multiplied by
T_PROBE_IMAGE (config_orchestrator.py); frames without a tracked pose are dropped.

    <labels-dir>/us_labels.npz + <poses-dir>/poses_mapping.npz  ->  <output-dir>/labels.h5, pose_matching.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loading.prepare_tracked import prepare_tracked_labels

LABELS_FILENAME = "us_labels.npz"      # output of segment_frames.py
POSES_FILENAME = "poses_mapping.npz"   # output of IMU_Camera_Tracking build_map.py
OUTPUT_FILENAME = "labels.h5"          # labels (N,H,W) + poses (N,4,4) + spacing
MATCHING_FILENAME = "pose_matching.csv"  # which camera keyframes gave the pose of every US frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--poses-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()

    prepare_tracked_labels(
        arguments.labels_dir / LABELS_FILENAME,
        arguments.poses_dir / POSES_FILENAME,
        arguments.output_dir / OUTPUT_FILENAME,
        arguments.output_dir / MATCHING_FILENAME,
    )


if __name__ == "__main__":
    main()
