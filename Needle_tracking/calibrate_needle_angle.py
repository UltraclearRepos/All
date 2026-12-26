"""Calibration of the needle angle, from recordings of the needle at known angles.

Put the recordings in one folder and name each one with its angle [deg]: 20.webm, 32.5.webm. Several
recordings of the same angle: 20_1.webm, 20_2.webm. 0 = straight into the tissue, positive = the tip
goes towards the probe centre. At least two different angles are needed, better 3-5.

    python calibrate_needle_angle.py video/angles

The result, calibration/needle_angle.json, holds the needle direction in the camera frame at 0 deg
and at 90 deg. Repeat the calibration when the camera or the marker moves on its mount.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from needle_displacement import ANGLE_FILE, MarkerDetector, needle_angle, read_video


def mean_direction(detector, video):
    """Mean needle direction in the camera frame over the recording."""
    detections = [detector.detect(frame) for _, frame in read_video(video)]
    directions = [detection[1] for detection in detections if detection is not None]
    if not directions:
        raise SystemExit(f"Marker not found in {video}")
    mean = np.mean(directions, axis=0)
    return mean / np.linalg.norm(mean)


def fit_axes(directions, angles_deg):
    """Perpendicular unit vectors (at 0 deg, at 90 deg) for which cos(angle) * axes[0] + sin(angle) * axes[1]
    is closest to the measured directions (orthogonal Procrustes problem)."""
    angles = np.radians(angles_deg)
    u, _, vt = np.linalg.svd(np.array([np.cos(angles), np.sin(angles)]) @ directions, full_matrices=False)
    return u @ vt


def main():
    parser = argparse.ArgumentParser(description="Calibrate the needle angle from recordings at known angles.")
    parser.add_argument("folder", type=Path, help="folder with recordings named with the angle, e.g. 30.webm")
    args = parser.parse_args()

    recordings = sorted((float(path.stem.split("_")[0]), path) for path in args.folder.glob("*.webm"))
    angles = [angle for angle, _ in recordings]
    if len(set(angles)) < 2:
        raise SystemExit(f"{args.folder} needs .webm recordings of at least two different angles")

    detector = MarkerDetector()
    directions = np.array([mean_direction(detector, path) for _, path in recordings])
    axes = fit_axes(directions, angles)

    for (angle, path), direction in zip(recordings, directions):
        computed = needle_angle(direction, axes)
        print(f"{path.name}: computed {computed:.1f} deg, error {computed - angle:+.1f} deg")

    ANGLE_FILE.write_text(json.dumps({"direction_0deg": axes[0].tolist(),
                                      "direction_90deg": axes[1].tolist()}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {ANGLE_FILE}")


if __name__ == "__main__":
    main()
