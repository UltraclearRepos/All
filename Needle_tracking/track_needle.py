"""Track the needle on the frames of the needle camera, frame by frame (phase 2 of the live app).

    <input-dir>/frames/*.png + <input-dir>/timestamps/*.csv
        ->  <output-dir>/needle.csv   one row per tracked frame, written right after it:
            frame, timestamp, visible (0 = marker not visible, the rest is empty), displacement_mm,
            angle_deg, tip_*_mm and direction_* (needle tip and direction in the probe frame)

The first frame of the run with the marker visible is the zero position: the needle tip is then
at the guide (NEEDLE_GUIDE_IN_PROBE_MM in All/settings.py).

--watch: frames are still being recorded: every step takes only the newest frame and skips those
that arrived meanwhile, until <input-dir>/finished exists.

A run adds to the rows of earlier runs; frames up to the last one in needle.csv are skipped.

    python track_needle.py --input-dir <session>/input/camera/needle --output-dir <session>/needle/tracking
"""

import argparse
import csv
import sys
from pathlib import Path

from needle_displacement import NeedleTracker, needle_in_probe

sys.path.append(str(Path(__file__).resolve().parents[1] / "IMU_Camera_Tracking" / "Camera" / "3D"))
from mapping.frame_folder import iterate_frames, iterate_latest_frames  # noqa: E402

COLUMNS = ("frame", "timestamp", "visible", "displacement_mm", "angle_deg",
           "tip_x_mm", "tip_y_mm", "tip_z_mm", "direction_x", "direction_y", "direction_z")


def needle_row(state):
    """Columns after "timestamp"."""
    if state is None:
        return [0] + [""] * (len(COLUMNS) - 3)
    tip, direction = needle_in_probe(state)
    return [1, *(f"{value:.4f}" for value in (state.displacement_mm, state.angle_deg, *tip, *direction))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True, help="Frame folder of the needle camera.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--watch", action="store_true", help="Track the newest frame while frames are recorded.")
    arguments = parser.parse_args()

    tracker = NeedleTracker()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = arguments.output_dir / "needle.csv"
    appending = csv_path.exists() and csv_path.stat().st_size > 0
    last_earlier_frame = -1  # frames of earlier runs are not tracked again
    if appending:
        with csv_path.open(newline="", encoding="utf-8") as file:
            last_earlier_frame = max((int(row["frame"]) for row in csv.DictReader(file)), default=-1)

    frames = visible = 0
    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        if not appending:
            writer.writerow(COLUMNS)
            file.flush()
        frame_files = (iterate_latest_frames if arguments.watch else iterate_frames)(arguments.input_dir)
        for frame_file in frame_files:
            if frame_file.index <= last_earlier_frame:
                continue
            state = tracker.update(frame_file.read_image())
            if state is not None and not visible:
                print(f"Zero position at frame {frame_file.index}, angle {state.angle_deg:.1f} deg")
            writer.writerow([frame_file.index, f"{frame_file.read_timestamp():.6f}", *needle_row(state)])
            file.flush()  # the live app reads the rows as they come
            frames += 1
            visible += state is not None
    print(f"Marker visible in {visible}/{frames} frames, saved {csv_path}")


if __name__ == "__main__":
    main()
