import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from recording_video import build_camera_video


def write_frames(session, source, samples):
    source = session / source
    (source / "frames").mkdir(parents=True)
    (source / "timestamps").mkdir()
    for index, (timestamp, value) in enumerate(samples):
        image = np.full((20, 32, 3), value, dtype=np.uint8)
        if not cv2.imwrite(str(source / "frames" / f"{index:06}.png"), image):
            raise RuntimeError("Could not write test frame")
        (source / "timestamps" / f"{index:06}.csv").write_text(str(timestamp))


class RecordingVideoTests(unittest.TestCase):
    def test_video_synchronizes_streams_with_different_start_times_and_rates(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            write_frames(session, "input/camera/mapping", [(10.0, 60), (10.4, 180), (11.0, 180)])
            write_frames(session, "input/us", [(10.2, 100), (10.7, 220), (11.0, 220)])
            video = build_camera_video(session)
            info = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
                capture_output=True, text=True, check=True,
            )
            self.assertGreater(float(info.stdout), 1.0)
            capture = cv2.VideoCapture(str(video))
            try:
                self.assertTrue(capture.isOpened())
                for position, left, right in ((80, 60, 0), (280, 60, 100),
                                              (520, 180, 100), (800, 180, 220)):
                    capture.set(cv2.CAP_PROP_POS_MSEC, position)
                    ok, frame = capture.read()
                    self.assertTrue(ok)
                    self.assertAlmostEqual(float(frame[240, 320].mean()), left, delta=12)
                    self.assertAlmostEqual(float(frame[240, 960].mean()), right, delta=12)
            finally:
                capture.release()

    def test_missing_and_invalid_streams_fail_without_creating_video(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            with self.assertRaisesRegex(ValueError, "No camera frames"):
                build_camera_video(session)
            write_frames(session, "input/camera/mapping", [(10.0, 20)])
            with self.assertRaisesRegex(ValueError, "No ultrasound frames"):
                build_camera_video(session)
            write_frames(session, "input/us", [(10.0, 30)])
            timestamp = session / "input/us/timestamps/000000.csv"
            timestamp.write_text("nan")
            with self.assertRaisesRegex(ValueError, "Invalid ultrasound timestamp"):
                build_camera_video(session)
            self.assertFalse((session / "camera_recording.mp4").exists())

    def test_ultrasound_starts_first_and_camera_ends_first(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            write_frames(session, "input/camera/mapping", [(10.2, 80), (10.4, 80)])
            write_frames(session, "input/us", [(10.0, 160), (10.8, 160)])
            capture = cv2.VideoCapture(str(build_camera_video(session)))
            try:
                for position, left in ((80, 0), (280, 80), (600, 0)):
                    capture.set(cv2.CAP_PROP_POS_MSEC, position)
                    ok, frame = capture.read()
                    self.assertTrue(ok)
                    self.assertAlmostEqual(float(frame[240, 320].mean()), left, delta=12)
                    self.assertAlmostEqual(float(frame[240, 960].mean()), 160, delta=12)
            finally:
                capture.release()
