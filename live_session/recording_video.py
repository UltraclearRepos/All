"""Build a seekable synchronized camera and ultrasound recording."""

import math
import subprocess
import tempfile
from pathlib import Path

from orchestrator_link import CAMERA_MAPPING_DIR, US_FRAMES_DIR


def _read_frames(source, name):
    timestamps = sorted((source / "timestamps").glob("*.csv"), key=lambda p: int(p.stem))
    if not timestamps:
        raise ValueError(f"No {name} frames were received")
    frames = []
    for path in timestamps:
        image = source / "frames" / f"{path.stem}.png"
        if not image.is_file():
            raise FileNotFoundError(f"Missing {name} frame: {image}")
        timestamp = float(path.read_text(encoding="utf-8").strip())
        if not math.isfinite(timestamp):
            raise ValueError(f"Invalid {name} timestamp: {path.name}")
        frames.append((image.resolve(), timestamp))
    if any(b[1] <= a[1] for a, b in zip(frames, frames[1:])):
        raise ValueError(f"{name.capitalize()} timestamps must be strictly increasing")
    return frames


def _write_listing(path, frames):
    with path.open("w", encoding="utf-8") as listing:
        listing.write("ffconcat version 1.0\n")
        for index, (image, timestamp) in enumerate(frames):
            escaped = str(image).replace("'", "'\\''")
            listing.write(f"file '{escaped}'\noption framerate 1000\n")
            if index + 1 < len(frames):
                listing.write(f"duration {frames[index + 1][1] - timestamp:.9f}\n")


def build_camera_video(session):
    session = Path(session)
    camera = _read_frames(session / CAMERA_MAPPING_DIR, "camera")
    ultrasound = _read_frames(session / US_FRAMES_DIR, "ultrasound")
    start = min(camera[0][1], ultrasound[0][1])
    duration = max(camera[-1][1], ultrasound[-1][1]) - start + 0.04
    camera_start, camera_end = camera[0][1] - start, camera[-1][1] - start + 0.04
    us_start, us_end = ultrasound[0][1] - start, ultrasound[-1][1] - start + 0.04
    output = session / "camera_recording.mp4"
    temporary_output = session / "camera_recording.tmp.mp4"
    with tempfile.TemporaryDirectory() as directory:
        camera_list = Path(directory) / "camera.ffconcat"
        us_list = Path(directory) / "ultrasound.ffconcat"
        _write_listing(camera_list, camera)
        _write_listing(us_list, ultrasound)
        filters = (
            f"[0:v]setpts=PTS-STARTPTS+{camera_start:.9f}/TB,"
            "scale=640:480:force_original_aspect_ratio=decrease,"
            "pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1[camera];"
            f"[1:v]setpts=PTS-STARTPTS+{us_start:.9f}/TB,"
            "scale=640:480:force_original_aspect_ratio=decrease,"
            "pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1[us];"
            f"color=black:s=1280x480:r=25:d={duration:.9f}[base];"
            f"[base][camera]overlay=0:0:enable='between(t,{camera_start:.9f},{camera_end:.9f})'[left];"
            f"[left][us]overlay=640:0:enable='between(t,{us_start:.9f},{us_end:.9f})'[out]"
        )
        try:
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-safe", "0", "-f", "concat", "-i", str(camera_list),
                    "-safe", "0", "-f", "concat", "-i", str(us_list),
                    "-filter_complex_threads", "1", "-filter_complex", filters,
                    "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(temporary_output),
                ],
                check=True, capture_output=True, text=True,
            )
            temporary_output.replace(output)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Failed to encode camera and ultrasound video: {exc.stderr.strip()}") from exc
        finally:
            temporary_output.unlink(missing_ok=True)
    return output
