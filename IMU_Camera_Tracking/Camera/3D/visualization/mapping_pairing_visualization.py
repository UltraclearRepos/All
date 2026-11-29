"""Render actual mapping pair attempts as a 1 FPS diagnostic video."""

import cv2
import numpy as np


def pairing_frame(previous_frame, current_frame, previous, current, matches, inliers, status):
    canvas = np.hstack((previous_frame, current_frame))
    width = previous_frame.shape[1]
    previous_points = np.rint(previous.features.keypoints).astype(int)
    current_points = np.rint(current.features.keypoints).astype(int) + (width, 0)
    for points in (previous_points, current_points):
        for point in points:
            cv2.circle(canvas, tuple(point), 2, (180, 180, 180), 1, cv2.LINE_AA)
    for pairs, color in ((matches, (0, 165, 255)), (inliers, (0, 255, 0))):
        for previous_index, current_index in pairs:
            first = tuple(previous_points[previous_index])
            second = tuple(current_points[current_index])
            cv2.line(canvas, first, second, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, first, 3, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, second, 3, color, -1, cv2.LINE_AA)
    canvas = cv2.copyMakeBorder(canvas, 96, 0, 0, 0, cv2.BORDER_CONSTANT)
    offset = current.database_image_id - previous.database_image_id
    labels = (
        (f"Previous: {previous.frame_index} | keyframes back: {offset}", (10, 22)),
        (f"Current: {current.frame_index}", (width + 10, 22)),
        (f"Features: {len(previous_points)} / {len(current_points)} | "
         f"Matches: {len(matches)} | Inliers: {len(inliers)} | {status}", (10, 48)),
        ("Gray: all features | Orange: LightGlue matches | Green: geometry inliers", (10, 76)),
    )
    for label, position in labels:
        cv2.putText(canvas, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


class MappingPairingVideo:
    def __init__(self, output_path, images_directory, enabled=True):
        self.output_path = output_path
        self.images_directory = images_directory
        self.enabled = enabled
        self.writer = None

    def __enter__(self):
        return self.write if self.enabled else None

    def __exit__(self, *args):
        if self.writer is not None:
            self.writer.release()

    def write(self, previous, current, matches, geometry, accepted):
        inliers = (geometry.inlier_matches if geometry is not None
                   else np.empty((0, 2), dtype=np.uint32))
        status = "ACCEPTED" if accepted else (
            "REJECTED" if geometry is not None else "TOO FEW MATCHES; geometry not run"
        )
        canvas = pairing_frame(
            cv2.imread(str(self.images_directory / previous.name)),
            cv2.imread(str(self.images_directory / current.name)),
            previous, current, matches, inliers, status,
        )
        if self.writer is None:
            height, width = canvas.shape[:2]
            self.writer = cv2.VideoWriter(
                str(self.output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                1.0, (width, height),
            )
            if not self.writer.isOpened():
                raise RuntimeError(f"Could not open video writer: {self.output_path}")
        self.writer.write(canvas)
