"""
Online session orchestrator: camera map + US segmentation -> thyroid in the map frame, then
tracking + gamma, while the input folders are still being written (live_session/ tool).

Every project script runs as its own process (the projects' module names collide), with
--watch: it takes every new file as it appears and ends once the folder it reads holds the
marker file "finished" (FINISHED_MARKER), written when the recording into it stops.
Sessions live in All/data/<session>/.

    stage "mapping"       build_map --watch --no-videos  ||  segment --watch     (input/camera/mapping, input/us/mapping)
    stage "attach_poses"  mapping poses interpolated to the US timestamps
    stage "reconstruct"   3D reconstruction of the segmentation + surface meshes (no napari window)
    stage "tracking"      track_on_map --watch --no-videos  ||  reconstruct_gamma --watch  ||  track_needle --watch
                          (input/camera/tracking, input/detector, input/camera/needle; probe and
                          needle tracking take the newest frame, gamma ends with
                          input/detector/finished; all add to the results of earlier runs, so
                          phase 2 resumes)

Used by live_session/: OnlineSession(session) builds the stage map once,
.run_stage("tracking") runs one stage.
"""

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ALL_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ALL_DIR / "data"  # one subfolder per session with all its inputs and outputs

# Project scripts.
BUILD_MAP_SCRIPT = ALL_DIR / "IMU_Camera_Tracking" / "Camera" / "3D" / "scripts" / "build_map.py"
SEGMENT_SCRIPT = ALL_DIR / "US_reconstruction" / "scripts" / "segment_frames.py"
ATTACH_POSES_SCRIPT = ALL_DIR / "US_reconstruction" / "scripts" / "attach_poses.py"
RECONSTRUCT_SCRIPT = ALL_DIR / "US_reconstruction" / "scripts" / "reconstruct_segmentation.py"
TRACK_ON_MAP_SCRIPT = ALL_DIR / "IMU_Camera_Tracking" / "Camera" / "3D" / "scripts" / "track_on_map.py"
GAMMA_SCRIPT = ALL_DIR / "gamma_reconstruction_Robin" / "scripts" / "reconstruct_gamma.py"
TRACK_NEEDLE_SCRIPT = ALL_DIR / "Needle_tracking" / "track_needle.py"

# Session folders, relative to the session root.
CAMERA_MAPPING_DIR = Path("input/camera/mapping")  # frames/*.png + timestamps/*.csv, written live
CAMERA_TRACKING_DIR = Path("input/camera/tracking")  # frames after the mapping pass, written live
CAMERA_NEEDLE_DIR = Path("input/camera/needle")    # frames of the needle camera in phase 2, written live
US_MAPPING_DIR = Path("input/us/mapping")          # frames/*.png + timestamps/*.csv, written live
US_TRACKING_DIR = Path("input/us/tracking")        # US frames of phase 2, written live (not processed yet)
DETECTOR_DIR = Path("input/detector")              # <timestamp>.csv, one detector measurement per file
MAPPING_DIR = Path("tracking/mapping")             # map/global_map.npz, poses_mapping.npz, diagnostics
TRACKING_DIR = Path("tracking/tracking")           # poses/<timestamp>.npz (one per tracked frame, map frame), tracking.csv
US_SEGMENTATION_DIR = Path("us/segmentation")      # us_labels.npz (2D, no poses) [+ overlays/]
US_POSED_DIR = Path("us/posed")                    # labels.h5 (2D labels + poses), pose_matching.csv
US_RECONSTRUCTION_DIR = Path("us/reconstruction")  # thyroid_labels.npz (3D, map frame) + surfaces/
GAMMA_DIR = Path("gamma/reconstruction")           # results/<timestamp>.json (source, map frame), plots/, pose_matching.csv
NEEDLE_DIR = Path("needle/tracking")               # needle.csv: needle displacement, angle and tip per frame (probe frame)
LOGS_DIR = Path("logs")                            # <step>.log for every step
SUMMARY_FILE = Path("session.json")                # status, duration, command and log of every step
FINISHED_MARKER = "finished"                       # <input folder>/finished: the recording into it is over

PRINT_LOCK = threading.Lock()


def say(name, text):
    with PRINT_LOCK:
        print(f"[{name}] {text}", end="" if text.endswith("\n") else "\n", flush=True)


def run_step(name, script, arguments, session, output=say, on_process=None):
    """Run one project script with this interpreter (the shared venv); pass its output lines
    to output(name, line) and write them to logs/<name>.log. on_process(process) gets the
    started process (e.g. to kill it)."""
    log_path = session / LOGS_DIR / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(script), *(str(argument) for argument in arguments)]
    environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}

    output(name, "started")
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=script.parent, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        if on_process is not None:
            on_process(process)
        for line in process.stdout:
            log.write(line)
            output(name, line)
        return_code = process.wait()
    seconds = round(time.perf_counter() - started, 1)
    ok = return_code == 0
    output(name, f"{'ok' if ok else 'FAILED'} in {seconds} s, log: {log_path}")
    return {"ok": ok, "return_code": return_code, "seconds": seconds, "command": command, "log": str(log_path)}


class OnlineSession:
    """The stage map of one session, built once; run_stage(name) runs one stage of it."""

    def __init__(self, session, overlays=False):
        self.session = session = Path(session)
        self.stages = {  # stage -> its steps (name, script, arguments), run at the same time
            "mapping": [
                ("build_map", BUILD_MAP_SCRIPT, [
                    "--input-dir", session / CAMERA_MAPPING_DIR,
                    "--output-dir", session / MAPPING_DIR,
                    "--watch",
                    # "--no-videos",  # diagnostics only: the live_session page shows the result
                ]),
                ("segment", SEGMENT_SCRIPT, [
                    "--input-dir", session / US_MAPPING_DIR,
                    "--output-dir", session / US_SEGMENTATION_DIR,
                    "--watch",
                    *(["--overlays"] if overlays else []),
                ]),
            ],
            "attach_poses": [
                ("attach_poses", ATTACH_POSES_SCRIPT, [
                    "--labels-dir", session / US_SEGMENTATION_DIR,
                    "--poses-dir", session / MAPPING_DIR,
                    "--output-dir", session / US_POSED_DIR,
                ]),
            ],
            "reconstruct": [
                ("reconstruct", RECONSTRUCT_SCRIPT, [
                    "--input-dir", session / US_POSED_DIR,
                    "--output-dir", session / US_RECONSTRUCTION_DIR,
                    "--no-viewer",  # the live_session page shows the reconstruction
                ]),
            ],
            "tracking": [
                ("track_on_map", TRACK_ON_MAP_SCRIPT, [
                    "--map-dir", session / MAPPING_DIR,
                    "--input-dir", session / CAMERA_TRACKING_DIR,
                    "--output-dir", session / TRACKING_DIR,
                    "--watch",
                    "--no-videos",
                ]),
                ("reconstruct_gamma", GAMMA_SCRIPT, [
                    "--detector-dir", session / DETECTOR_DIR,
                    "--poses-dir", session / TRACKING_DIR / "poses",
                    "--output-dir", session / GAMMA_DIR,
                    "--surfaces-dir", session / US_RECONSTRUCTION_DIR / "surfaces",
                    "--watch",
                ]),
                ("track_needle", TRACK_NEEDLE_SCRIPT, [
                    "--input-dir", session / CAMERA_NEEDLE_DIR,
                    "--output-dir", session / NEEDLE_DIR,
                    "--watch",
                ]),
            ],
        }

    def run_stage(self, stage, output=say, on_process=None):
        """Run one stage and record its steps in session.json; output and on_process: see
        run_step. Returns True when every step succeeded."""
        steps = self.stages[stage]

        with ThreadPoolExecutor(max_workers=len(steps)) as pool:
            results = list(pool.map(lambda step: run_step(*step, self.session, output, on_process), steps))

        summary_path = self.session / SUMMARY_FILE
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"steps": {}}
        summary.update(session=str(self.session), last_run_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        summary["steps"].update({name: result for (name, _, _), result in zip(steps, results)})
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return all(result["ok"] for result in results)

