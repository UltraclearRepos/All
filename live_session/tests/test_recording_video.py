import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from recording_video import build_camera_video


class RecordingVideoTests(unittest.TestCase):
    def test_seekable_video_is_created_from_timed_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            source = session / "input/camera/mapping"
            for name in ("frames", "timestamps"):
                (source / name).mkdir(parents=True)
            for i, timestamp in enumerate((10.0, 10.5, 11.0)):
                frame = np.full((20, 31, 3), i * 100, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(source / "frames" / f"{i:06}.png"), frame))
                (source / "timestamps" / f"{i:06}.csv").write_text(str(timestamp))

            video = build_camera_video(session)
            info = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
                capture_output=True, text=True, check=True,
            )
            self.assertGreater(float(info.stdout), 0.9)
            capture = cv2.VideoCapture(str(video))
            try:
                self.assertTrue(capture.isOpened())
                self.assertTrue(capture.read()[0])
                capture.set(cv2.CAP_PROP_POS_MSEC, 500)
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()

    def test_no_frames_fails_without_creating_video(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No camera frames"):
                build_camera_video(directory)
            self.assertFalse((Path(directory) / "camera_recording.mp4").exists())

    def test_single_frame_and_invalid_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            source = session / "input/camera/mapping"
            (source / "frames").mkdir(parents=True)
            (source / "timestamps").mkdir()
            cv2.imwrite(str(source / "frames/000000.png"), np.zeros((20, 20, 3), dtype=np.uint8))
            timestamp = source / "timestamps/000000.csv"
            timestamp.write_text("nan")
            with self.assertRaisesRegex(ValueError, "Invalid camera timestamp"):
                build_camera_video(session)
            timestamp.write_text("10")
            video = build_camera_video(session)
            capture = cv2.VideoCapture(str(video))
            try:
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()
