"""Unpack a saved detector recording into one file per measurement, read by reconstruct_gamma.py.

Two kinds of recordings, in this order:

    raw/detector/<timestamp>.csv   acquisition tool (contents of uclr_acquisition gamma_detector/<recording>/),
                                   one file per measurement: timestamp (PC time right after the result
                                   was received = clock of the camera and US), window_s, ch1..ch6

    raw/detector/<recording>.txt   console output of gamma_test.py: one line per measurement window
                                   "[   3.0s] counts=[1, 3, 0, 4, 0, 2]  x= ..."
                                   (time = end of the window, seconds since the Teensy START)
    raw/camera/<recording>.csv     start_timestamp of the camera video: the detector is assumed
                                   to start together with the camera
        ->  input/detector/<timestamp>.csv   timestamp = end of the window [s];
                                             inside: D1..D6 counts and window_s

Usage:
    python unpack_detector.py robin_recordings/session_1
"""

import csv
import re
from pathlib import Path

from run_session import DETECTOR_DIR
from unpack_camera import RAW_CAMERA_DIR
from unpack_camera import load_start_timestamp as load_camera_start_timestamp
from unpack_common import create_parser, find_recording, session_path

# Session folder, relative to the session root.
RAW_DETECTOR_DIR = Path("raw/detector")  # <recording>.txt

DETECTOR_COUNT = 6
# "[   3.0s] counts=[1, 3, 0, 4, 0, 2]"; other lines (START, warnings) are skipped.
WINDOW_LINE = re.compile(r"^\[\s*(?P<time>[\d.]+)s\]\s+counts=\[(?P<counts>[^\]]*)\]")


def find_log(raw_dir):
    logs = sorted(raw_dir.glob("*.txt"))
    if len(logs) != 1:
        raise FileNotFoundError(f"Expected exactly one detector log (*.txt) in {raw_dir}, found {len(logs)}")
    return logs[0]


def load_start_timestamp(session):
    """Detector start [s] = camera start_timestamp (the detector starts with the camera)."""
    _, camera_timestamps_path = find_recording(session / RAW_CAMERA_DIR)
    return load_camera_start_timestamp(camera_timestamps_path)


def read_windows(log_path):
    """Return [(end time since START [s], counts [6])] in recording order."""
    windows = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        match = WINDOW_LINE.match(line.strip())
        if not match:
            continue
        counts = [int(value) for value in match["counts"].split(",")]
        if len(counts) != DETECTOR_COUNT:
            raise ValueError(f"Expected {DETECTOR_COUNT} counts, got {len(counts)}: {line}")
        windows.append((float(match["time"]), counts))
    if not windows:
        raise ValueError(f"No measurement lines in {log_path}")
    return windows


def measurements_from_acquisition(paths):
    """Acquisition-tool measurement files -> [(end timestamp [s], counts [6], window_s)], in time order."""
    measurements = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as file:
            measurements += [(float(row["timestamp"]), [int(row[f"ch{i + 1}"]) for i in range(DETECTOR_COUNT)],
                              float(row["window_s"])) for row in csv.DictReader(file)]
    print(f"{len(measurements)} measurements from {len(paths)} files (PC timestamps)")
    return sorted(measurements)


def measurements_from_log(session, log_path):
    """gamma_test.py console log: consecutive windows, timed from the camera start."""
    start_timestamp = load_start_timestamp(session)
    measurements, previous_end_s = [], 0.0
    for end_s, counts in read_windows(log_path):
        measurements.append((start_timestamp + end_s, counts, round(end_s - previous_end_s, 6)))
        previous_end_s = end_s
    print(f"{len(measurements)} windows of {log_path.name} (start {start_timestamp:.6f} = camera start)")
    return measurements


def main():
    arguments = create_parser(__doc__).parse_args()
    session = session_path(arguments)

    raw_dir = session / RAW_DETECTOR_DIR
    acquisition_files = sorted(raw_dir.glob("*.csv"))
    if acquisition_files:
        measurements = measurements_from_acquisition(acquisition_files)
    else:
        measurements = measurements_from_log(session, find_log(raw_dir))

    output_dir = session / DETECTOR_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.csv"):  # no leftovers of another recording
        old.unlink()

    for timestamp, counts, window_s in measurements:
        with (output_dir / f"{timestamp:.6f}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([*(f"D{i + 1}" for i in range(DETECTOR_COUNT)), "window_s"])
            writer.writerow([*counts, round(window_s, 6)])

    print(f"{len(measurements)} measurements -> {output_dir}")


if __name__ == "__main__":
    main()
