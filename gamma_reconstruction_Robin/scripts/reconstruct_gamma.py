"""Gamma source for every detector measurement of a session, in the map frame of the tracking.

    <detector-dir>/<timestamp>.csv   one detector measurement per file (unpack_detector.py),
                                     name = end of the window [s]; inside D1..D6 counts, window_s
    <poses-dir>/<timestamp>.npz      tracked probe poses (track_on_map.py), one per camera frame:
                                     timestamp, frame, T_map_probe (4x4, mm, map frame), valid
    [<surfaces-dir>/class_*_surface.npz]   US surfaces (reconstruct_segmentation.py), map frame
        ->  <output-dir>/results/<timestamp>.json   source of one measurement, written right after it
            <output-dir>/plots/<timestamp>.png      US surface (transparent) + this and earlier sources
            <output-dir>/pose_matching.csv          which pose was taken for which measurement

For every measurement, in time order:
  1. the tracked pose closest to the middle of the measurement window; no valid pose within
     MAX_POSE_GAP_S -> the measurement is skipped (the estimator is not run),
  2. Robin's MAP estimator (estimator.py): one point source (x, y, z, A) in the detector frame
     (config.json + calibration; z = distance in front of the diode plane), with tracking as
     gamma_test.py without --no-tracking: each window starts from the estimate of the previous
     one (estimator.track, in the detector frame). Every window with counts updates the tracker,
     also one without a usable pose (it then gets no result). The covariance is the tracker's,
     inflated as gamma_test.py shows it (SIGMA_INFLATE),
  3. source to the map: p_map = T_map_probe @ T_PROBE_HOLDER @ p_detector.

--watch: measurements and poses are still being recorded (track_on_map.py --watch tracks the
newest frame). Each measurement is processed as it arrives, once a pose at or after its pose
time exists (at most POSE_WAIT_S of waiting); the run ends when <detector-dir>/finished exists
and every measurement is done.

A run adds to the results of earlier runs in the output folder (a measurement with a result is
not processed again; the tracker continues from the state saved in that result). A fresh run
needs a new output folder.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROBIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROBIN_DIR))
sys.path.append(str(ROBIN_DIR.parent))  # All/settings.py: the settings changed between sessions
import settings  # noqa: E402

from estimator import MAPEstimator  # noqa: E402
from laden import load_cal, load_geometry  # noqa: E402
from source_plot import SourcePlotter  # noqa: E402

# ---------------------------------------------------------------- settings
# Calibration, nominal activity and detector mount come from All/settings.py.
DETECTOR_CONFIG_PATH = ROBIN_DIR / "config.json"
CALIBRATION_PATH = ROBIN_DIR / "cal" / settings.GAMMA_CALIBRATION

# Detector frame (config.json) expressed in the probe frame of the tracking [mm]:
# p_probe = T_PROBE_HOLDER @ p_detector.
T_PROBE_HOLDER = np.array(settings.DETECTOR_IN_PROBE, dtype=float)

# Pose time inside the measurement window: 0 = start, 0.5 = middle, 1 = end (file name).
POSE_TIME_IN_WINDOW = 0.5
# A measurement whose closest pose is further away in time is skipped.
MAX_POSE_GAP_S = 1.0  # also read by live_session (its pose check after a measurement)

# Estimator settings (as in Robin's Start_Gamma_Test.bat / gamma_test.py defaults).
LIKELIHOOD = "poisson"
# (nominal activity [Bq], sigma of ln A); None = off
ACTIVITY_PRIOR = None if settings.GAMMA_ACTIVITY_BQ is None else (float(settings.GAMMA_ACTIVITY_BQ), 0.5)
Z_PRIOR = (40.0, 0.5)              # (z0 [mm], sigma of ln z); None = off
XY_PRIOR = (38.5, 21.8, 30.0)      # (centre x, centre y, sigma) [mm] working-volume prior; None = off
MAX_DIODE_DISPERSION = 10.0        # diodes with calibration phi above this are not used
ESTIMATOR_STARTS = 2
# Factor on the Laplace standard deviation, as gamma_test.py (--inflate); None = "inflate" of the
# calibration file (gamma_test.py default 2.0 when it has none).
SIGMA_INFLATE = None
# Tracking as gamma_test.py without --no-tracking; False = every window on its own (--no-tracking).
TRACKING = True
# --q-static; None = gamma_test.py default: 2 for an M4 calibration (geom "corr"), otherwise 0 (off).
# --q-pos follows gamma_test.py: 15 with q-static, 10 without. q_a and rho as in gamma_test.py.
TRACKING_Q_STATIC = None
TRACKING_Q_ACTIVITY = 0.05
TRACKING_JUMP_WEIGHT = 0.05

SAVE_PLOTS = True  # plots/<timestamp>.png after every measurement

FINISHED_MARKER = "finished"  # --watch: <detector-dir>/finished = no more measurements will come
WATCH_POLL_S = 0.1
POSE_WAIT_S = 2.0             # --watch: longest wait for a pose at or after the pose time


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector-dir", type=Path, required=True, help="Folder of detector measurements <timestamp>.csv.")
    parser.add_argument("--poses-dir", type=Path, required=True, help="Folder of tracked poses <timestamp>.npz.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--surfaces-dir", type=Path, default=None,
                        help="US surfaces (class_*_surface.npz) drawn under the sources; optional.")
    parser.add_argument("--watch", action="store_true", help="Process measurements as they are recorded.")
    return parser.parse_args()


# ---------------------------------------------------------------- inputs
def files_by_timestamp(directory, suffix):
    """Return (timestamps (N,), paths) of <timestamp><suffix> files, sorted by time."""
    paths = sorted(Path(directory).glob(f"*{suffix}"), key=lambda path: float(path.stem))
    return np.array([float(path.stem) for path in paths]), paths


def nearest_index(sorted_timestamps, timestamp):
    """Index of the timestamp closest to the given one."""
    right = int(np.searchsorted(sorted_timestamps, timestamp))
    candidates = [i for i in (right - 1, right) if 0 <= i < len(sorted_timestamps)]
    return min(candidates, key=lambda i: abs(sorted_timestamps[i] - timestamp))


def iterate_measurements(detector_dir, watch):
    """Yield (timestamp, path) of the measurement files in time order; watch: also the ones still
    to come, until <detector-dir>/finished exists."""
    detector_dir = Path(detector_dir)
    if not watch:
        timestamps, paths = files_by_timestamp(detector_dir, ".csv")
        if not len(paths):
            raise FileNotFoundError(f"No detector measurements in {detector_dir}")
        print(f"{len(paths)} measurements")
        yield from zip(timestamps, paths)
        return
    print(f"Watching {detector_dir} for measurements")
    done = set()
    while True:
        finished = (detector_dir / FINISHED_MARKER).exists()  # before listing: no file is missed
        timestamps, paths = files_by_timestamp(detector_dir, ".csv")
        new = [(timestamp, path) for timestamp, path in zip(timestamps, paths) if path.name not in done]
        for timestamp, path in new:
            done.add(path.name)
            yield timestamp, path
        if new:
            continue
        if finished:
            return
        time.sleep(WATCH_POLL_S)


class TrackedPoses:
    """Pose files of the tracking; with watch they are still being written."""

    def __init__(self, poses_dir, watch):
        self.poses_dir = Path(poses_dir)
        self.watch = watch
        self.timestamps, self.paths = files_by_timestamp(self.poses_dir, ".npz")
        if not watch:
            if not len(self.paths):
                raise FileNotFoundError(f"No tracked poses in {self.poses_dir}")
            print(f"{len(self.paths)} poses")

    def covering(self, timestamp):
        """Return (timestamps, paths) of the poses; watch: first waits until a pose at or after
        the timestamp exists (no closer one can come), at most POSE_WAIT_S (tracking lags by
        about one frame; after that the poses written so far are used)."""
        deadline = time.time() + POSE_WAIT_S
        while self.watch:
            self.timestamps, self.paths = files_by_timestamp(self.poses_dir, ".npz")
            if (len(self.timestamps) and self.timestamps[-1] >= timestamp) or time.time() >= deadline:
                break
            time.sleep(WATCH_POLL_S)
        return self.timestamps, self.paths


def load_pose(path):
    """Return (T_map_probe (4,4) [mm], valid, coordinate_frame) of one pose file."""
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["T_map_probe"], dtype=np.float64), bool(data["valid"]), str(data["coordinate_frame"])


def load_measurement(path):
    """Return (counts (6,), window_s) of one measurement file written by unpack_detector.py:
    header D1..D6,window_s and one row; the file name is the end of the window."""
    with path.open(newline="", encoding="utf-8") as file:
        row = next(csv.DictReader(file))
    counts = np.array([float(row[f"D{i}"]) for i in range(1, 7)])
    return counts, float(row["window_s"])


# ---------------------------------------------------------------- estimation
def create_estimator():
    calibration = load_cal(CALIBRATION_PATH)
    used_diodes = [i for i, phi in enumerate(calibration["phi"]) if phi <= MAX_DIODE_DISPERSION]
    if len(used_diodes) < 4:
        raise ValueError("Fewer than 4 usable diodes: x, y, z and A cannot be estimated.")
    estimator = MAPEstimator(
        load_geometry(DETECTOR_CONFIG_PATH), calibration, dt=1.0,
        likelihood=LIKELIHOOD, prior_A=ACTIVITY_PRIOR, prior_z=Z_PRIOR, prior_xy=XY_PRIOR,
        use=used_diodes, nstarts=ESTIMATOR_STARTS,
    )
    inflate = SIGMA_INFLATE
    if inflate is None:
        inflate = float(json.loads(CALIBRATION_PATH.read_text(encoding="utf-8")).get("inflate", 2.0))
    return estimator, used_diodes, inflate


def tracking_options():
    """estimator.track keyword arguments as gamma_test.py sets them (without --no-tracking)."""
    q_static = TRACKING_Q_STATIC
    if q_static is None:
        q_static = 2.0 if load_cal(CALIBRATION_PATH)["geom"].get("corr") is not None else 0.0
    return dict(q_pos=15.0 if q_static > 0 else 10.0, q_a=TRACKING_Q_ACTIVITY, rho=TRACKING_JUMP_WEIGHT,
                q_static=q_static if q_static > 0 else None)


def estimate_source(estimator, counts, window_s, inflate):
    """One measurement on its own (--no-tracking) -> (position (3,) [mm], covariance (3,3) [mm^2],
    activity [Bq], expected counts (6,)) in the detector frame; covariance inflated by inflate^2."""
    estimator.dt = window_s
    theta, _ = estimator.estimate(counts)
    covariance = np.linalg.inv(estimator.hessian(theta, counts))[:3, :3] * inflate ** 2
    return theta[:3], covariance, float(np.exp(theta[3])), estimator.lam(theta)


def track_source(estimator, counts, window_s, inflate, options):
    """One tracking step of gamma_test.py -> as estimate_source, plus the tracking mode of the
    adaptive tracking ("" otherwise); estimator.tracker holds the state for the next window."""
    estimator.dt = window_s
    estimator.last_mode = ""
    theta = estimator.track(counts, **options)
    covariance = estimator.tracker[1][:3, :3] * inflate ** 2
    return theta[:3], covariance, float(np.exp(theta[3])), estimator.lam(theta), estimator.last_mode


def restore_tracker(estimator, result_path):
    """Tracker state saved in an earlier result; none saved (result without tracking) -> fresh start."""
    state = json.loads(result_path.read_text(encoding="utf-8")).get("tracker_state")
    estimator.tracker = None if state is None else (np.array(state["theta"]), np.array(state["covariance"]))


def detector_to_map(position, covariance, T_map_probe):
    """Detector-frame position and covariance -> map frame."""
    T_map_holder = T_map_probe @ T_PROBE_HOLDER
    rotation, translation = T_map_holder[:3, :3], T_map_holder[:3, 3]
    return rotation @ position + translation, rotation @ covariance @ rotation.T


def save_result(path, result):
    """JSON written to a temporary file and renamed: a watcher never sees a half-written file."""
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(temporary_path, path)


def rounded(values, digits=3):
    return np.round(np.asarray(values, dtype=float), digits).tolist()


# ---------------------------------------------------------------- main
def main():
    arguments = parse_arguments()
    results_dir = arguments.output_dir / "results"
    plots_dir = arguments.output_dir / "plots"
    for directory in (results_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)

    poses = TrackedPoses(arguments.poses_dir, arguments.watch)

    estimator, used_diodes, inflate = create_estimator()
    options = tracking_options() if TRACKING else None
    print(f"Estimator: diodes {[f'D{i + 1}' for i in used_diodes]}, calibration {CALIBRATION_PATH.name}, "
          f"sigma x {inflate:g}, " + (f"tracking {options}" if TRACKING else "no tracking"))
    plotter = SourcePlotter(arguments.surfaces_dir) if SAVE_PLOTS else None
    if plotter is not None and not plotter.surfaces:
        print(f"No US surfaces in {arguments.surfaces_dir}: plots show the sources only")
    # Sources of earlier runs, in time order (drawn in the plots like this run's)
    earlier_sources = [np.asarray(json.loads(path.read_text(encoding="utf-8"))["source_map"])
                       for path in files_by_timestamp(results_dir, ".json")[1]]

    matches = []
    for measurement_time, measurement_path in iterate_measurements(arguments.detector_dir, arguments.watch):
        result_path = results_dir / f"{measurement_time:.6f}.json"
        if result_path.exists():  # done in an earlier run
            if TRACKING:
                restore_tracker(estimator, result_path)
            continue
        counts, window_s = load_measurement(measurement_path)

        # 1. Pose: without one the measurement cannot be placed in the map.
        pose_time_target = measurement_time - (1.0 - POSE_TIME_IN_WINDOW) * window_s
        pose_times, pose_paths = poses.covering(pose_time_target)
        if len(pose_paths):
            pose_index = nearest_index(pose_times, pose_time_target)
            gap_s = pose_times[pose_index] - pose_time_target
            T_map_probe, valid, coordinate_frame = load_pose(pose_paths[pose_index])
            usable = valid and abs(gap_s) <= MAX_POSE_GAP_S
            reason = "pose not tracked" if not valid else f"closest pose {gap_s:+.3f} s away"
            matches.append({
                "measurement": measurement_path.name,
                "measurement_timestamp": f"{measurement_time:.6f}",
                "pose": pose_paths[pose_index].name,
                "pose_timestamp": f"{pose_times[pose_index]:.6f}",
                "gap_s": round(float(gap_s), 6),
                "pose_valid": int(valid),
                "used": int(usable),
            })
        else:
            usable, reason = False, "no tracked poses"
        if counts[used_diodes].sum() <= 0:  # skipped by gamma_test.py too (tracker unchanged)
            print(f"{measurement_path.name}: skipped (no counts)")
            if len(pose_paths):
                matches[-1]["used"] = 0
            continue
        if not usable and not TRACKING:
            print(f"{measurement_path.name}: skipped ({reason})")
            continue

        # 2. Robin's estimator: source in the detector frame. With tracking every window with
        # counts updates the tracker, as in gamma_test.py, also one that gets no result.
        if TRACKING:
            position_detector, covariance_detector, activity_bq, expected_counts, mode = track_source(
                estimator, counts, window_s, inflate, options
            )
        else:
            position_detector, covariance_detector, activity_bq, expected_counts = estimate_source(
                estimator, counts, window_s, inflate
            )
            mode = ""
        if not usable:
            print(f"{measurement_path.name}: skipped ({reason}); tracker updated")
            continue
        # 3. Source in the map frame.
        position_map, covariance_map = detector_to_map(position_detector, covariance_detector, T_map_probe)

        save_result(result_path, {
            "measurement_timestamp": measurement_time,
            "window_s": window_s,
            "counts": counts.astype(int).tolist(),
            "pose_file": pose_paths[pose_index].name,
            "pose_timestamp": float(pose_times[pose_index]),
            "pose_gap_s": float(gap_s),
            "coordinate_frame": coordinate_frame,
            "units": "mm, Bq",
            "source_map": rounded(position_map),
            "covariance_map": rounded(covariance_map),
            "sigma_map": rounded(np.sqrt(np.clip(np.diag(covariance_map), 0.0, None))),
            "activity_bq": round(activity_bq, 1),
            "source_detector": rounded(position_detector),
            "sigma_detector": rounded(np.sqrt(np.clip(np.diag(covariance_detector), 0.0, None))),
            "expected_counts": rounded(expected_counts),
            "T_map_probe": rounded(T_map_probe, 6),
            "tracking": TRACKING,
            "tracking_mode": mode,
            # State after this window (x, y, z, ln A and covariance), for a later run to continue.
            "tracker_state": None if not TRACKING else {
                "theta": estimator.tracker[0].tolist(), "covariance": estimator.tracker[1].tolist(),
            },
        })
        if plotter is not None:
            sigma = np.sqrt(np.clip(np.diag(covariance_map), 0.0, None))
            plotter.save(
                plots_dir / f"{measurement_time:.6f}.png", position_map, covariance_map, T_map_probe[:3, 3],
                earlier_sources,
                f"{measurement_path.stem}: source ({', '.join(f'{v:.1f}' for v in position_map)}) mm, "
                f"sigma ({', '.join(f'{v:.0f}' for v in sigma)}) mm, A {activity_bq / 1e3:.1f} kBq",
            )
        earlier_sources.append(position_map)
        print(f"{measurement_path.name}: counts {counts.astype(int).tolist()} -> "
              f"detector ({', '.join(f'{v:.1f}' for v in position_detector)}) "
              f"map ({', '.join(f'{v:.1f}' for v in position_map)}) mm, A {activity_bq / 1e3:.1f} kBq")

    if not matches:
        print("No measurements with tracked poses")
        return
    matching_path = arguments.output_dir / "pose_matching.csv"
    if matching_path.exists():  # rows of earlier runs, unless redone now
        with matching_path.open(newline="", encoding="utf-8") as file:
            redone = {match["measurement"] for match in matches}
            earlier = [row for row in csv.DictReader(file) if row["measurement"] not in redone]
        matches = sorted(earlier + matches, key=lambda match: float(match["measurement_timestamp"]))
    with matching_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=matches[0].keys())
        writer.writeheader()
        writer.writerows(matches)
    used = sum(int(match["used"]) for match in matches)  # rows read from the CSV hold strings
    print(f"Sources for {used}/{len(matches)} measurements -> {results_dir}")
    print(f"Saved: {matching_path}")


if __name__ == "__main__":
    main()
