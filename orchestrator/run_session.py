"""
Session orchestrator: camera map + US segmentation -> thyroid in the map frame.

Every project script runs as its own process (the projects' module names
collide) and gets input/output folders of one session, defined below.
Sessions live in All/data/<session>/.

    stage "mapping"       build_map  ||  segment     (two threads at once)
    stage "attach_poses"  mapping poses interpolated to the US timestamps
    stage "reconstruct"   3D reconstruction of the segmentation + surface meshes

Usage:
    python run_session.py 2026-11-28_patient01
    python run_session.py 2026-11-28_patient01 --from-stage attach_poses
"""

import argparse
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

# Session folders, relative to the session root.
CAMERA_DIR = Path("raw/camera")                    # input: one camera video + video_timestamps.csv
US_FRAMES_DIR = Path("raw/us")                     # input: us_frames.npz
MAPPING_DIR = Path("tracking/mapping")             # map/global_map.npz, poses_mapping.npz, diagnostics
US_SEGMENTATION_DIR = Path("us/segmentation")      # us_labels.npz (2D, no poses) [+ overlays/]
US_POSED_DIR = Path("us/posed")                    # labels.h5 (2D labels + poses)
US_RECONSTRUCTION_DIR = Path("us/reconstruction")  # thyroid_labels.npz (3D, map frame) + surfaces/
LOGS_DIR = Path("logs")                            # <step>.log for every step
SUMMARY_FILE = Path("session.json")                # status, duration, command and log of every step

STAGES = ("mapping", "attach_poses", "reconstruct")
PRINT_LOCK = threading.Lock()


def say(name, text):
    with PRINT_LOCK:
        print(f"[{name}] {text}", end="" if text.endswith("\n") else "\n", flush=True)


def run_step(name, script, arguments, session):
    """Run one project script with this interpreter (the shared venv); stream its
    output with a [name] prefix and to logs/<name>.log."""
    log_path = session / LOGS_DIR / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(script), *(str(argument) for argument in arguments)]
    environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}

    say(name, "started")
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=script.parent, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        for line in process.stdout:
            log.write(line)
            say(name, line)
        return_code = process.wait()
    seconds = round(time.perf_counter() - started, 1)
    ok = return_code == 0
    say(name, f"{'ok' if ok else 'FAILED'} in {seconds} s, log: {log_path}")
    return {"ok": ok, "return_code": return_code, "seconds": seconds, "command": command, "log": str(log_path)}


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path, help="Session name in All/data (or a full path) with raw/camera and raw/us.")
    parser.add_argument("--from-stage", choices=STAGES, default=STAGES[0], help="Resume from this stage.")
    parser.add_argument("--mapping-start-frame", type=int, default=None)
    parser.add_argument("--mapping-end-frame", type=int, default=None)
    parser.add_argument("--voxel-mm", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--overlays", action="store_true", help="Save PNG overlays of the segmentation.")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    session = (DATA_DIR / arguments.session).resolve()  # an absolute path overrides DATA_DIR

    def optional(flag, value):
        if value is None:
            return []
        return [flag, *value] if isinstance(value, list) else [flag, value]

    stages = {
        "mapping": [
            ("build_map", BUILD_MAP_SCRIPT, [
                "--input-dir", session / CAMERA_DIR,
                "--output-dir", session / MAPPING_DIR,
                *optional("--mapping-start-frame", arguments.mapping_start_frame),
                *optional("--mapping-end-frame", arguments.mapping_end_frame),
            ]),
            ("segment", SEGMENT_SCRIPT, [
                "--input-dir", session / US_FRAMES_DIR,
                "--output-dir", session / US_SEGMENTATION_DIR,
                *(["--overlays"] if arguments.overlays else []),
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
                *optional("--voxel-mm", arguments.voxel_mm),
            ]),
        ],
    }

    summary_path = session / SUMMARY_FILE
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"steps": {}}
    summary.update(session=str(session), last_run_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    for stage in STAGES[STAGES.index(arguments.from_stage):]:
        steps = stages[stage]
        # Steps of one stage are independent and run at the same time.
        with ThreadPoolExecutor(max_workers=len(steps)) as pool:
            results = list(pool.map(lambda step: run_step(*step, session), steps))
        summary["steps"].update({name: result for (name, _, _), result in zip(steps, results)})
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if not all(result["ok"] for result in results):
            say("session", f"stage '{stage}' failed; fix it and rerun with --from-stage {stage}")
            sys.exit(1)

    say("session", f"done: {session / US_RECONSTRUCTION_DIR}")


if __name__ == "__main__":
    main()
