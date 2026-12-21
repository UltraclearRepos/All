"""Build a seekable camera recording from the frames received in phase 1."""

import subprocess
import tempfile
import math
from pathlib import Path

from orchestrator_link import CAMERA_MAPPING_DIR


def build_camera_video(session):
    session = Path(session)
    source = session / CAMERA_MAPPING_DIR
    timestamps = sorted((source / "timestamps").glob("*.csv"), key=lambda p: int(p.stem))
    if not timestamps:
        raise ValueError("No camera frames were received")

    frames = []
    for path in timestamps:
        image = source / "frames" / f"{path.stem}.png"
        if not image.is_file():
            raise FileNotFoundError(f"Missing camera frame: {image}")
        timestamp = float(path.read_text(encoding="utf-8").strip())
        if not math.isfinite(timestamp):
            raise ValueError(f"Invalid camera timestamp: {path.name}")
        frames.append((image.resolve(), timestamp))
    if any(b[1] <= a[1] for a, b in zip(frames, frames[1:])):
        raise ValueError("Camera timestamps must be strictly increasing")

    output = session / "camera_recording.mp4"
    temporary_output = session / "camera_recording.tmp.mp4"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".ffconcat") as listing:
        listing.write("ffconcat version 1.0\n")
        for index, (image, timestamp) in enumerate(frames):
            escaped = str(image).replace("'", "'\\''")
            listing.write(f"file '{escaped}'\n")
            if index + 1 < len(frames):
                listing.write(f"duration {frames[index + 1][1] - timestamp:.9f}\n")
        listing.flush()
        try:
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y", "-safe", "0",
                    "-f", "concat", "-i", listing.name, "-vsync", "vfr",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(temporary_output),
                ],
                check=True, capture_output=True, text=True,
            )
            temporary_output.replace(output)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Failed to encode camera video: {exc.stderr.strip()}") from exc
        finally:
            temporary_output.unlink(missing_ok=True)
    return output
