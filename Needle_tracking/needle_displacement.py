"""Needle displacement and angle from the ArUco marker on the needle.

A camera mounted on the US probe looks at the marker. The marker is glued with its x axis along the
needle, so its orientation gives the needle direction. The camera must not move relative to the probe.

    tracker = NeedleTracker()
    state = tracker.update(frame)      # NeedleState, or None when the marker is not visible

Print the displacement and the angle for every frame of a recording:

    python needle_displacement.py video/pos4_1_2026-12-23_14.01.12.webm

In the live app track_needle.py runs the tracker on the frames of the needle camera.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import cv2.aruco as aruco
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))  # All/settings.py: the settings changed between sessions
import settings  # noqa: E402

MARKER_DICTIONARY = aruco.DICT_4X4_50
MARKER_ID = 0
MARKER_LENGTH_MM = 20.0  # side of the black square

CALIBRATION_DIR = Path(__file__).parent / "calibration"
CAMERA_DIR = CALIBRATION_DIR / "NewCamera_640_480_50focus"  # valid only for 640x480 images at this focus
ANGLE_FILE = CALIBRATION_DIR / "needle_angle.json"          # made by calibrate_needle_angle.py

# Tip at displacement 0, in the probe frame: middle of the probe bottom, x along the array, y into the tissue.
GUIDE_IN_PROBE_MM = np.array(settings.NEEDLE_GUIDE_IN_PROBE_MM, dtype=float)


@dataclass
class NeedleState:
    displacement_mm: float  # along the needle from the first visible position, + = insertion
    angle_deg: float        # between the needle and the probe axis (0 = straight into the tissue)
    corners: np.ndarray     # marker corners in the image, 4x2 [px]


def read_video(path):
    """Yield (time [s], frame) for every frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video {path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frame
    cap.release()


def needle_angle(direction, axes):
    """Angle [deg] of a needle direction; axes = needle directions at 0 deg and at 90 deg."""
    along, across = axes @ direction
    return float(np.degrees(np.arctan2(across, along)))


def needle_in_probe(state):
    """(tip [mm], direction) of the needle in the probe frame. The needle leaves the guide in the
    US plane; a positive angle points towards the middle of the probe."""
    angle = np.radians(state.angle_deg)
    direction = np.array([-np.sign(GUIDE_IN_PROBE_MM[0]) * np.sin(angle), np.cos(angle), 0.0])
    return GUIDE_IN_PROBE_MM + direction * state.displacement_mm, direction


class MarkerDetector:
    def __init__(self):
        self.camera_matrix = np.load(CAMERA_DIR / "camera_matrix.npy")
        self.dist_coeffs = np.load(CAMERA_DIR / "dist_coeffs.npy")
        self.detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(MARKER_DICTIONARY))
        half = MARKER_LENGTH_MM / 2
        self.marker_points = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])

    def detect(self, frame):
        """(marker centre [mm], needle direction, corners [px]), the first two in the camera frame; or None."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        all_corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None or MARKER_ID not in ids:
            return None
        corners = all_corners[list(ids.ravel()).index(MARKER_ID)]
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 300, 0.001))
        corners = corners.reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(self.marker_points, corners.astype(np.float64), self.camera_matrix,
                                      self.dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        rotation = cv2.Rodrigues(rvec)[0]
        return tvec.ravel(), rotation[:, 0], corners  # first column = marker x axis = needle


class NeedleTracker:
    def __init__(self):
        self.detector = MarkerDetector()
        calibration = json.loads(ANGLE_FILE.read_text(encoding="utf-8"))
        self.angle_axes = np.array([calibration["direction_0deg"], calibration["direction_90deg"]])
        self.start = None  # position and direction in the first frame with the marker

    def update(self, frame):
        """NeedleState for the frame, or None when the marker is not visible."""
        detection = self.detector.detect(frame)
        if detection is None:
            return None
        position, direction, corners = detection
        if self.start is None:
            self.start = position, direction
        start_position, start_direction = self.start
        # Both directions are used so that turning the needle in the guide does not count as displacement.
        movement = position - start_position
        displacement = float(movement @ (start_direction + direction) / (1 + start_direction @ direction))
        return NeedleState(displacement, needle_angle(direction, self.angle_axes), corners)


def main():
    parser = argparse.ArgumentParser(description="Print the needle displacement and angle for every frame.")
    parser.add_argument("video", type=Path)
    args = parser.parse_args()

    tracker = NeedleTracker()
    print("time_s,displacement_mm,angle_deg")
    for time_s, frame in read_video(args.video):
        state = tracker.update(frame)
        print(f"{time_s:.3f}," + (f"{state.displacement_mm:.2f},{state.angle_deg:.1f}" if state else ","))


if __name__ == "__main__":
    main()
