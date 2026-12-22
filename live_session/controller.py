"""Phases of a live session: streams into input/ + stages of run_session_online.OnlineSession.

    Phase 1 start   camera -> input/camera/mapping, US -> input/us;  stage "mapping"
    Phase 1 stop    streams stop (finished markers), then stages "attach_poses" "reconstruct"
    Phase 2 start   camera -> input/camera/tracking, detector -> input/detector;  stage "tracking"
    Phase 2 stop    streams stop (finished markers); tracking (newest frame only) and gamma end

The session folder (in All/data, e.g. online/session_1) is created when a phase starts.
"""

import json
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import psutil
import cv2

import live_config as config
import settings  # All/settings.py (on the path through live_config)
from orchestrator_link import (
    CAMERA_MAPPING_DIR,
    CAMERA_TRACKING_DIR,
    DATA_DIR,
    DETECTOR_DIR,
    FINISHED_MARKER,
    GAMMA_DIR,
    GAMMA_MAX_POSE_GAP_S,
    MAPPING_DIR,
    TRACKING_DIR,
    US_FRAMES_DIR,
    US_RECONSTRUCTION_DIR,
    OnlineSession,
    print_line,
)
from streams import (
    CameraStream,
    DetectorStream,
    ReplayClock,
    ReplayDetectorStream,
    ReplayFrameStream,
    USGStream,
    first_timestamp,
    mark_finished,
)


def session_path(name):
    name = str(name).strip()
    if not name:
        raise ValueError("Give the session folder, e.g. online/session_1")
    return (DATA_DIR / name).resolve()  # an absolute path overrides DATA_DIR


# ------------------------------------------------------------------ orchestrator jobs
class Log:
    """Output of all jobs; the UI asks for the lines after the last one it has."""

    def __init__(self, size=3000):
        self.lines = deque(maxlen=size)
        self.total = 0
        self.lock = threading.Lock()

    def add(self, line):
        with self.lock:
            self.lines.append(line.rstrip("\n"))
            self.total += 1

    def since(self, start):
        with self.lock:
            first = self.total - len(self.lines)
            return self.total, list(self.lines)[max(0, start - first):]


def kill_tree(process):
    """Kill a script process and everything it started."""
    try:
        parent = psutil.Process(process.pid)
        for child in [*parent.children(recursive=True), parent]:
            child.kill()
    except psutil.NoSuchProcess:
        pass


class Job:
    """Stages of the session's OnlineSession run one after another in a background thread;
    every step of a stage is a script process."""

    def __init__(self, online, stages, log):
        self.name = " + ".join(stages)
        self.state = "running"
        self.processes = []  # script processes started so far
        self.lock = threading.Lock()
        self._done = threading.Event()
        threading.Thread(target=self._run, args=(online, stages, log), daemon=True).start()

    def _run(self, online, stages, log):
        def output(name, text):  # every script line: the server terminal (as run_session.py) + the page log
            print_line(name, text)
            log.add(f"[{name}] {text}")

        ok = True
        try:
            for stage in stages:
                if self.state != "running":
                    break
                output("live", f"stage {stage}")
                ok = online.run_stage(stage, output=output, on_process=self._started)
                if not ok:
                    break
        except Exception as exc:
            log.add(f"[live] {self.name}: {exc!r}")
            ok = False
        with self.lock:
            if self.state == "running":
                self.state = "ok" if ok else "failed"
        log.add(f"[live] {self.name}: {self.state}")
        self._done.set()

    def _started(self, process):
        with self.lock:
            self.processes.append(process)
            aborted = self.state == "aborted"
        if aborted:  # started while the job was being killed
            kill_tree(process)

    def wait(self):
        self._done.wait()
        return self.state == "ok"

    @property
    def running(self):
        return not self._done.is_set()

    def kill(self):
        with self.lock:
            if not self.running:
                return
            self.state = "aborted"
            processes = list(self.processes)
        for process in processes:
            kill_tree(process)

    def status(self):
        return {"name": self.name, "state": self.state}


# ------------------------------------------------------------------ devices
class Devices:
    """The real devices, or replay streams over the input/ folders of an earlier session."""

    def __init__(self, replay_session=None):
        self.replay_session = replay_session
        self.clock = ReplayClock()
        self._replay_streams = {}
        if replay_session is None:
            self._camera, self._us, self._detector = CameraStream(), USGStream(), DetectorStream()

    def camera(self, folder):
        if self.replay_session is None:
            return self._camera
        return self._replay("camera", folder, lambda: ReplayFrameStream("camera", self.replay_session / folder, self.clock))

    def us(self):
        if self.replay_session is None:
            return self._us
        return self._replay("us", US_FRAMES_DIR, lambda: ReplayFrameStream("us", self.replay_session / US_FRAMES_DIR, self.clock))

    def detector(self):
        if self.replay_session is None:
            return self._detector
        return self._replay("detector", DETECTOR_DIR, lambda: ReplayDetectorStream(self.replay_session / DETECTOR_DIR, self.clock))

    def _replay(self, name, folder, create):
        key = (name, str(folder))
        if key not in self._replay_streams:
            self._replay_streams[key] = create()
        return self._replay_streams[key]

    def start_replay_clock(self, folders):
        if self.replay_session is None:
            return
        starts = [first_timestamp(self.replay_session / folder) for folder in folders]
        starts = [start for start in starts if start is not None]
        if starts:
            self.clock.start(min(starts))

    def all(self):
        if self.replay_session is None:
            return [self._camera, self._us, self._detector]
        return list(self._replay_streams.values())

    def now(self):
        """Time on the clock of the frame timestamps (replay: the recorded time being played)."""
        return time.time() if self.replay_session is None else self.clock.now()


# ------------------------------------------------------------------ 3D view data
def surface_to_ply(vertices, faces, max_faces):
    """Binary PLY of a surface (vtk), quadric-decimated to at most max_faces faces."""
    import vtk  # heavy import, only when a surface is shown
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float32), deep=True))
    polygons = vtk.vtkCellArray()
    polygons.SetData(3, numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces, dtype=np.int64).ravel(), deep=True))
    surface = vtk.vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(polygons)
    if len(faces) > max_faces:
        decimation = vtk.vtkQuadricDecimation()
        decimation.SetInputData(surface)
        decimation.SetTargetReduction(1.0 - max_faces / len(faces))
        decimation.Update()
        surface = decimation.GetOutput()
    with tempfile.TemporaryDirectory() as directory:  # vtk's in-memory PLY output is empty in Python
        path = Path(directory) / "surface.ply"
        writer = vtk.vtkPLYWriter()
        writer.SetInputData(surface)
        writer.SetFileTypeToBinary()
        writer.SetFileName(str(path))
        writer.Write()
        return path.read_bytes()


class SceneReader:
    """US surfaces, tracked probe poses and gamma sources of the session, read as they appear."""

    TRAIL = 300  # probe positions kept for the trail

    def __init__(self):
        self.surface_version = 0  # never reset: the page must notice the surfaces of another session
        self.reset(None)

    def reset(self, session):
        self.session = session
        self.surfaces_key = None
        self.surfaces = {}        # class_id -> PLY bytes
        self.volumes_key = None
        self.volumes = None       # volumes.json of the reconstruction: {"thyroid_with_nodules_ml", "nodules_ml"}
        self.seen_poses = set()
        self.trail = deque(maxlen=self.TRAIL)
        self.pose = None
        self.sources = {}
        self.earlier_poses = set()  # pose files written before the current phase 2 started
        self.newest_pose = None     # newest pose of the current phase 2: {"timestamp", "valid"}
        self.found_probe = False    # the current phase 2 has had a valid pose

    def mark_phase_start(self):
        """Phase 2 starts: the tracking state looks only at poses written from now on."""
        directory = self.session / TRACKING_DIR / "poses"
        self.earlier_poses = {entry.name for entry in os.scandir(directory)} if directory.is_dir() else set()
        self.newest_pose, self.found_probe = None, False

    def tracking_state(self, now):
        """starting: no pose yet (track_on_map is loading); searching: poses, but the probe was
        never found; tracking: the newest pose is valid and fresh; lost: the probe was found but
        the newest pose is not valid; stalled: no new pose for TRACKING_FRESH_S."""
        if self.newest_pose is None:
            return {"state": "starting", "age_s": None}
        age_s = now - self.newest_pose["timestamp"]
        if age_s > config.TRACKING_FRESH_S:
            state = "stalled"
        elif self.newest_pose["valid"]:
            state = "tracking"
        else:
            state = "lost" if self.found_probe else "searching"
        return {"state": state, "age_s": round(age_s, 1)}

    def _surfaces(self):
        directory = self.session / US_RECONSTRUCTION_DIR / "surfaces"
        paths = sorted(directory.glob("class_*_surface.npz"))
        try:
            key = tuple((path.name, path.stat().st_mtime) for path in paths)
        except OSError:  # replaced while listing
            return
        if key == self.surfaces_key:
            return
        surfaces = {}
        for path in paths:
            try:
                with np.load(path, allow_pickle=False) as data:
                    # Same placement as source_plot.py / napari: local mesh mm + mesh_to_mapping translation.
                    vertices = data["verts"].astype(np.float64) + data["mesh_to_mapping"][:3, 3]
                    class_id, faces = int(data["class_id"]), data["faces"]
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                return  # reconstruct is still writing it: read again at the next poll
            surfaces[class_id] = surface_to_ply(vertices, faces, config.VIEW_MAX_FACES)
        self.surfaces_key, self.surfaces = key, surfaces
        self.surface_version += 1

    def _volumes(self):
        path = self.session / US_RECONSTRUCTION_DIR / "volumes.json"
        try:
            key = path.stat().st_mtime
            if key != self.volumes_key:
                self.volumes = json.loads(path.read_text(encoding="utf-8"))
                self.volumes_key = key
        except FileNotFoundError:
            self.volumes_key, self.volumes = None, None
        except (OSError, ValueError):
            pass  # reconstruct is still writing it: read again at the next poll

    def _poses(self):
        directory = self.session / TRACKING_DIR / "poses"
        if not directory.is_dir():
            return
        new = sorted((entry.name for entry in os.scandir(directory)
                      if entry.name.endswith(".npz") and entry.name not in self.seen_poses),
                     key=lambda name: float(name[:-4]))
        self.seen_poses.update(new)
        for name in new[-self.TRAIL:]:
            try:
                with np.load(directory / name, allow_pickle=False) as data:
                    pose, valid = np.asarray(data["T_map_probe"], dtype=float), bool(data["valid"])
            except (OSError, ValueError, KeyError):
                continue
            timestamp = float(name[:-4])
            if name not in self.earlier_poses and (self.newest_pose is None or timestamp >= self.newest_pose["timestamp"]):
                self.newest_pose = {"timestamp": timestamp, "valid": valid}
                self.found_probe = self.found_probe or valid
            if valid:
                self.trail.append(np.round(pose[:3, 3], 2).tolist())
                self.pose = {"timestamp": timestamp, "valid": True, "T_map_probe": np.round(pose, 5).tolist()}
            elif self.pose is not None:
                self.pose = {**self.pose, "valid": False, "lost_at": timestamp}

    def _gamma(self):
        directory = self.session / GAMMA_DIR / "results"
        if not directory.is_dir():
            return
        for path in directory.glob("*.json"):
            if path.name in self.sources:
                continue
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            self.sources[path.name] = {key: result[key] for key in (
                "measurement_timestamp", "source_map", "sigma_map", "activity_bq", "counts", "window_s")}

    def snapshot(self, session):
        if session != self.session:
            self.reset(session)
        if session is None:
            return {"session": None}
        self._surfaces()
        self._volumes()
        self._poses()
        self._gamma()
        return {
            "session": str(session),
            "surface_version": self.surface_version,
            "surfaces": sorted(self.surfaces),  # class ids; PLY from /api/surface/<class_id>.ply
            "volumes": self.volumes,
            "pose": self.pose,
            "trail": list(self.trail),
            "sources": sorted(self.sources.values(), key=lambda source: source["measurement_timestamp"]),
        }


# ------------------------------------------------------------------ phases
class Controller:
    def __init__(self, replay_session=None):
        self.devices = Devices(replay_session)
        self.log = Log()
        self.lock = threading.RLock()
        self.session = None
        self.online = None       # OnlineSession: stage map of the session
        self.phases = {"1": "idle", "2": "idle"}
        self.recording = []      # streams recording now
        self.jobs = []
        self.preview = {"camera": None, "us": None}
        self.cloud_previews = {"camera": None, "us": None}
        self.cloud_previews_lock = threading.Lock()
        self.scene = SceneReader()
        self.scene_lock = threading.Lock()

    # ---------------------------------------------------------------- helpers
    def say(self, text):
        print_line("live", text)
        self.log.add(f"[live] {text}")

    def _busy(self):
        return bool(self.recording) or any(job.running for job in self.jobs)

    def _start_job(self, stages):
        job = Job(self.online, stages, self.log)
        self.jobs.append(job)
        return job

    def _set_session(self, name):
        session = session_path(name)
        session.mkdir(parents=True, exist_ok=True)
        self.session = session
        self.online = OnlineSession(session, overlays=True)
        self.say(f"session {session}")
        return session

    def _record(self, stream, output_dir):
        stream.connect()
        stream.start_recording(output_dir)
        self.recording.append(stream)

    def _stop_recording(self):
        streams, self.recording = self.recording, []
        for stream in streams:
            stream.stop_recording()

    def _finish_in_background(self, phase, jobs_after):
        """Wait for the job of the phase; then run the given stages one job after another."""
        phase_job = self.jobs[-1]
        phase_session = self.session

        def run():
            ok = phase_job.wait()
            for stages in jobs_after:
                if not ok:
                    break
                with self.lock:
                    if self.session != phase_session or self.phases[phase] != "processing":
                        break
                    next_job = self._start_job(stages)
                ok = next_job.wait()
            with self.lock:
                if self.session == phase_session and self.phases[phase] == "processing":
                    self.phases[phase] = "done" if ok else "failed"
                    self.say(f"phase {phase}: {self.phases[phase]}")
        threading.Thread(target=run, daemon=True).start()

    def discard_web_session(self, name):
        """Stop processing and remove only the currently owned web recording."""
        if not re.fullmatch(r"online/web/(?:[0-9a-f]{32}/phase1/)?[0-9a-f]{32}", name):
            raise ValueError("Invalid web recording session")
        session = session_path(name)
        root = (DATA_DIR / "online" / "web").resolve()
        relative = Path(name).relative_to("online/web")
        if session.parent != root / relative.parent:
            raise ValueError("Web session resolves outside its designated directory")
        with self.lock:
            if self.session is None and not session.exists():
                return
            if self.session != session:
                raise RuntimeError("The recording is no longer the active cloud session")
            self.abort()
            jobs = list(self.jobs)
        for job in jobs:
            job.wait()
        with self.lock:
            if self.session != session:
                raise RuntimeError("The active cloud session changed during cleanup")
            if session.exists():
                shutil.rmtree(session)
            self.session = None
            self.online = None
            self.phases = {"1": "idle", "2": "idle"}
            with self.scene_lock:
                self.scene.reset(None)
            with self.cloud_previews_lock:
                self.cloud_previews = {"camera": None, "us": None}

    # ---------------------------------------------------------------- remote ingestion
    def _validate_ingest(self, session, phase):
        if self.session != session:
            raise RuntimeError("Incoming data does not belong to the active cloud session")
        if self.phases[phase] != "recording":
            raise RuntimeError(f"Phase {phase} is not recording")

    def ingest_frame(self, session_name, stream_type, index, timestamp, frame_bytes):
        """Save a frame received from an edge client into the session's input folder."""
        session = session_path(session_name)
        if stream_type == "mapping":
            output_dir = session / CAMERA_MAPPING_DIR
        elif stream_type == "tracking":
            output_dir = session / CAMERA_TRACKING_DIR
        elif stream_type == "us":
            output_dir = session / US_FRAMES_DIR
        else:
            raise ValueError(f"Unknown stream type: {stream_type}")

        with self.lock:
            self._validate_ingest(session, "2" if stream_type == "tracking" else "1")
            frames_dir = output_dir / "frames"
            timestamps_dir = output_dir / "timestamps"
            frames_dir.mkdir(parents=True, exist_ok=True)
            timestamps_dir.mkdir(parents=True, exist_ok=True)

            preview_name = "camera" if stream_type in ("mapping", "tracking") else "us"
            decoded = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is None:
                raise ValueError(f"Cannot decode uploaded {stream_type} frame {index}")
            ok, encoded = cv2.imencode(".jpg", decoded, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError(f"Cannot encode uploaded {stream_type} preview {index}")
            frame_path = frames_dir / f"{int(index):06d}.png"
            frame_path.write_bytes(frame_bytes)
            with self.cloud_previews_lock:
                self.cloud_previews[preview_name] = encoded.tobytes()

            timestamp_path = timestamps_dir / f"{int(index):06d}.csv"
            temporary_path = timestamp_path.with_suffix(".csv.tmp")
            temporary_path.write_text(f"{float(timestamp):.6f}\n", encoding="utf-8")
            os.replace(temporary_path, timestamp_path)

    def ingest_detector(self, session_name, timestamp, counts, window_s):
        """Save a detector measurement received from an edge client."""
        session = session_path(session_name)
        with self.lock:
            self._validate_ingest(session, "2")
            detector_dir = session / DETECTOR_DIR
            detector_dir.mkdir(parents=True, exist_ok=True)

            from streams import write_measurement
            write_measurement(detector_dir, float(timestamp), counts, float(window_s))

    def start_cloud_phase1(self, session_name):
        with self.lock:
            if self._busy() or any(state in ("recording", "processing") for state in self.phases.values()):
                raise RuntimeError("Something is still recording or running")
            session = session_path(session_name)
            if session.exists():
                raise RuntimeError(f"Session folder {session} already exists: choose a new one")
            self._set_session(session_name)
            with self.scene_lock:
                self.scene.reset(session)
            with self.cloud_previews_lock:
                self.cloud_previews = {"camera": None, "us": None}
            self._start_job(["mapping"])
            self.phases.update({"1": "recording", "2": "idle"})
            self.say("Cloud Phase 1 started: receiving mapping/us frames")

    def stop_cloud_phase1(self):
        with self.lock:
            if self.phases["1"] != "recording":
                raise RuntimeError("Phase 1 is not recording")
            mark_finished(self.session / CAMERA_MAPPING_DIR)
            mark_finished(self.session / US_FRAMES_DIR)
            self.phases["1"] = "processing"
            self.say("Cloud Phase 1: data finished, mapping finishes before attach_poses + reconstruct")
            self._finish_in_background("1", [["attach_poses", "reconstruct"]])

    def start_cloud_phase2(self, session_name):
        with self.lock:
            session = session_path(session_name)
            if self._busy() or any(state in ("recording", "processing") for state in self.phases.values()):
                raise RuntimeError("A phase is still recording or processing")
            if self.session == session and self.phases["1"] in ("failed", "aborted"):
                raise RuntimeError(f"Phase 1 {self.phases['1']}; inspect the session logs")
            map_path = session / MAPPING_DIR / "map" / "global_map.npz"
            if not map_path.is_file():
                raise RuntimeError(f"No map of phase 1: {map_path}")
            if self.session != session:
                self.phases["1"] = "idle"
            self._set_session(session_name)
            tracking_dir = session / CAMERA_TRACKING_DIR
            detector_dir = session / DETECTOR_DIR
            for directory in (tracking_dir, detector_dir):
                directory.mkdir(parents=True, exist_ok=True)
                (directory / FINISHED_MARKER).unlink(missing_ok=True)
            frames_dir = tracking_dir / "frames"
            indices = [int(path.stem) for path in frames_dir.glob("*.png") if path.stem.isdigit()]
            next_index = max(indices, default=0) + 1
            with self.scene_lock:
                self.scene.reset(session)
                self.scene.mark_phase_start()
            with self.cloud_previews_lock:
                self.cloud_previews["camera"] = None
            self._start_job(["tracking"])
            self.phases["2"] = "recording"
            self.say("Cloud Phase 2 started: receiving tracking/detector data")
            return {"ok": True, "next_index": next_index}

    def stop_cloud_phase2(self):
        with self.lock:
            if self.phases["2"] != "recording":
                raise RuntimeError("Phase 2 is not recording")
            mark_finished(self.session / DETECTOR_DIR)
            mark_finished(self.session / CAMERA_TRACKING_DIR)
            self.phases["2"] = "processing"
            self.say("Cloud Phase 2: data finished")
            self._finish_in_background("2", [])

    # ---------------------------------------------------------------- actions
    def connect(self):
        """Open the camera and the US for the preview (the phases also connect what they need)."""
        with self.lock:
            camera, us = self.devices.camera(CAMERA_MAPPING_DIR), self.devices.us()
            errors = []
            for stream in (camera, us):
                try:
                    stream.connect()
                except Exception as exc:
                    errors.append(f"{stream.name}: {exc}")
            self.preview = {"camera": camera, "us": us}
            if errors:
                raise RuntimeError("; ".join(errors))

    def start_phase1(self, session_name):
        with self.lock:
            if self._busy():
                raise RuntimeError("Something is still recording or running")
            # Phase 1 starts a new session: no stream or stage may find files of an earlier run.
            if session_path(session_name).exists():
                raise RuntimeError(f"Session folder {session_path(session_name)} already exists: "
                                   "choose a new one (or remove it)")
            camera, us = self.devices.camera(CAMERA_MAPPING_DIR), self.devices.us()
            self.preview = {"camera": camera, "us": us}
            camera.connect()  # before the folder is created: a device error leaves no folder behind
            us.connect()
            session = self._set_session(session_name)
            with self.scene_lock:
                self.scene.reset(session)
            self.devices.start_replay_clock([CAMERA_MAPPING_DIR, US_FRAMES_DIR])
            try:
                self._record(camera, session / CAMERA_MAPPING_DIR)
                self._record(us, session / US_FRAMES_DIR)
            except Exception:
                self._stop_recording()
                raise
            self._start_job(["mapping"])
            self.phases.update({"1": "recording", "2": "idle"})
            self.say("phase 1: recording camera + US, mapping running")

    def stop_phase1(self):
        with self.lock:
            if self.phases["1"] != "recording":
                raise RuntimeError("Phase 1 is not recording")
            self._stop_recording()
            self.phases["1"] = "processing"
            self.say("phase 1: streams stopped; mapping finishes, then attach_poses + reconstruct")
            self._finish_in_background("1", [["attach_poses", "reconstruct"]])

    def start_phase2(self, session_name, use_detector=True):
        with self.lock:
            if self._busy():
                raise RuntimeError("Something is still recording or running")
            session = session_path(session_name)
            map_path = session / MAPPING_DIR / "map" / "global_map.npz"
            if not map_path.is_file():
                raise RuntimeError(f"No map of phase 1: {map_path}")
            self._set_session(session_name)
            # Phase 2 resumes: poses, measurements and gamma results of earlier phase-2 runs of
            # this session stay and new ones are added (a new phase 1 removes them).
            detector_dir = session / DETECTOR_DIR
            detector_dir.mkdir(parents=True, exist_ok=True)
            (detector_dir / FINISHED_MARKER).unlink(missing_ok=True)
            with self.scene_lock:
                self.scene.reset(session)
                self.scene.mark_phase_start()

            camera = self.devices.camera(CAMERA_TRACKING_DIR)
            self.preview = {"camera": camera, "us": None}
            camera.connect()
            detector = self.devices.detector() if use_detector else None
            if detector is not None:
                detector.connect()
            self.devices.start_replay_clock([CAMERA_TRACKING_DIR])
            try:
                self._record(camera, session / CAMERA_TRACKING_DIR)
                if detector is not None:
                    self._record(detector, detector_dir)
            except Exception:
                self._stop_recording()
                raise
            if self.devices.replay_session is None and self.devices.us().connected:
                self.devices.us().disconnect()  # the US is not used in phase 2
            self._start_job(["tracking"])
            self.phases["2"] = "recording"
            self.say("phase 2: recording camera" + (" + detector" if detector else "") + ", tracking + gamma running")
            if detector is not None and self.devices.replay_session is not None:
                # Replay: the recorded measurements, each at its recorded time (no Measure)
                detector.start_measuring(None, self._on_measurement)
                self.say("detector: replaying the recorded measurements at their times")

    def start_measuring(self, window_s):
        """The detector counts without a break until stop_measuring(); every window_s seconds
        one measurement -> input/detector/<timestamp>.csv (gamma picks each one up)."""
        if self.devices.replay_session is not None:
            raise RuntimeError("Replay plays the recorded measurements at their times (no Measure)")
        if not 0.5 <= window_s <= 600:
            raise ValueError("Measurement window must be 0.5-600 s")
        with self.lock:
            detector = self.devices.detector()
            if self.phases["2"] != "recording" or detector not in self.recording:
                raise RuntimeError("Measurements are taken during phase 2 with the detector enabled")
            tracking = self.tracking_status()["state"]
            if tracking != "tracking":
                raise RuntimeError(f"Tracking is not ready ({tracking}): measure once it shows 'tracking'")
            detector.start_measuring(window_s, self._on_measurement)
            self.say(f"detector: measuring, one measurement every {window_s:g} s")

    def stop_measuring(self):
        with self.lock:
            detector = self.devices.detector()
            if not detector.measuring:
                raise RuntimeError("The detector is not measuring")
            detector.stop_measuring()
            self.say(f"detector: measuring stopped, {detector.measurements} measurements saved")

    def _on_measurement(self, result):
        """Each saved window (detector thread; must not take self.lock: stop_measuring holds it
        while it waits for that thread)."""
        pose_check = self._pose_check(result["timestamp"] - result["window_s"] / 2)
        self.say(f"detector: counts {result['counts']} in {result['window_s']:g} s"
                 + ("" if pose_check["ok"] else f" - {pose_check['message']}"))
        return {**result, "pose_check": pose_check}

    def _pose_check(self, pose_time):
        """Will gamma place the measurement? Same rule as reconstruct_gamma.py: the pose closest
        to the middle of the window must be valid and at most MAX_POSE_GAP_S (read from it) away."""
        poses_dir = self.session / TRACKING_DIR / "poses"
        names = [entry.name for entry in os.scandir(poses_dir) if entry.name.endswith(".npz")] \
            if poses_dir.is_dir() else []
        if not names:
            return {"ok": False, "message": "measurement will be skipped: no tracked pose"}
        closest = min(names, key=lambda name: abs(float(name[:-4]) - pose_time))
        gap_s = float(closest[:-4]) - pose_time
        try:
            with np.load(poses_dir / closest, allow_pickle=False) as data:
                valid = bool(data["valid"])
        except (OSError, ValueError, KeyError):
            valid = True  # unreadable (still written): leave the verdict to gamma
        if abs(gap_s) > GAMMA_MAX_POSE_GAP_S:
            return {"ok": False, "message": f"measurement will be skipped: closest pose {gap_s:+.2f} s from the window middle"}
        if not valid:
            return {"ok": False, "message": "measurement will be skipped: probe lost in the middle of the window"}
        return {"ok": True, "message": "pose OK"}

    def stop_phase2(self):
        with self.lock:
            if self.phases["2"] != "recording":
                raise RuntimeError("Phase 2 is not recording")
            self._stop_recording()
            mark_finished(self.session / DETECTOR_DIR)  # also without the detector: gamma ends
            self.phases["2"] = "processing"
            self.say("phase 2: streams stopped; tracking and gamma end")
            self._finish_in_background("2", [])

    def abort(self):
        with self.lock:
            self._stop_recording()
            for job in self.jobs:
                job.kill()
            for phase, state in self.phases.items():
                if state in ("recording", "processing"):
                    self.phases[phase] = "aborted"
            self.say("aborted: streams stopped, jobs killed")

    def shutdown(self):
        self.abort()
        for stream in self.devices.all():
            try:
                if stream.connected:
                    stream.disconnect()
            except Exception as exc:
                print(f"[live] closing {stream.name}: {exc}")

    # ---------------------------------------------------------------- status
    def tracking_status(self):
        """Tracking state of the running phase 2 (None otherwise), from its pose files."""
        if self.phases["2"] != "recording":
            return None
        with self.scene_lock:
            self.scene.snapshot(self.session)  # reads the new pose files
            return self.scene.tracking_state(self.devices.now())

    def status(self, log_from=0):
        log_total, log_lines = self.log.since(log_from)
        streams = {}
        for name, stream in (("camera", self.preview["camera"]), ("us", self.preview["us"])):
            streams[name] = stream.status() if stream is not None else None
        streams["detector"] = self.devices.detector().status()
        return {
            "session": str(self.session) if self.session else None,
            "session_name": (self.session.relative_to(DATA_DIR).as_posix()
                             if self.session and DATA_DIR in self.session.parents else None),
            "data_dir": str(DATA_DIR),
            "default_session": config.DEFAULT_SESSION,
            "replay": str(self.devices.replay_session) if self.devices.replay_session else None,
            "phases": self.phases,
            "busy": self._busy(),
            "jobs": [job.status() for job in self.jobs[-6:]],
            "streams": streams,
            "tracking": self.tracking_status(),
            "detector_window_s": settings.DETECTOR_WINDOW_S,
            "log_total": log_total,
            "log": log_lines,
        }

    def scene_snapshot(self):
        with self.scene_lock:
            return self.scene.snapshot(self.session)

    def surface_ply(self, class_id):
        with self.scene_lock:
            return self.scene.surfaces.get(class_id)

    def preview_jpeg(self, name):
        with self.cloud_previews_lock:
            remote = self.cloud_previews.get(name)
        if remote is not None:
            return remote
        stream = self.preview.get(name)
        return stream.preview_jpeg() if stream is not None else None
