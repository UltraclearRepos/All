"""Edge client script: runs on the local machine connected to physical sensors
(USB Camera, Telemed US probe, Teensy gamma detector) and streams captured data
over HTTP to the cloud server backend.

Usage:
    python edge_client.py --server http://<cloud-ip>:5050 --session online/session_1
"""

import argparse
import os
import sys
import tempfile
import threading
import time
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_config as config
from streams import CameraStream, USGStream, DetectorStream


class FrameUploader:
    def __init__(self, client, stream_type, directory, session_name, next_index):
        self.client = client
        self.stream_type = stream_type
        self.directory = directory
        self.session_name = session_name
        self.next_index = next_index
        self.done = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name=f"{stream_type}-uploader", daemon=True)

    def start(self):
        self.thread.start()

    def finish(self):
        self.done.set()
        self.thread.join()
        return self.error

    def _run(self):
        index = 0
        completed = False
        try:
            with requests.Session() as transport:
                while True:
                    name = f"{index:06d}"
                    timestamp_path = self.directory / "timestamps" / f"{name}.csv"
                    if not timestamp_path.is_file():
                        if self.done.is_set():
                            completed = True
                            return
                        self.done.wait(0.05)
                        continue
                    frame_path = self.directory / "frames" / f"{name}.png"
                    data = {
                        "session": self.session_name,
                        "stream_type": self.stream_type,
                        "index": self.next_index + index,
                        "timestamp": float(timestamp_path.read_text(encoding="utf-8").strip()),
                    }
                    files = {"frame": (f"{data['index']:06d}.png", frame_path.read_bytes(), "image/png")}
                    response = transport.post(
                        f"{self.client.server_url}/api/ingest/frame", data=data, files=files,
                        timeout=5, headers=self.client._headers(),
                    )
                    response.raise_for_status()
                    timestamp_path.unlink()
                    frame_path.unlink()
                    index += 1
        except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
            self.error = f"{self.stream_type} frame {self.next_index + index}: {type(exc).__name__}: {exc}"
            print(f"[edge] Failed uploading {self.error}")
        finally:
            if not completed and self.error is None:
                self.error = f"{self.stream_type} uploader stopped unexpectedly"


class EdgeClient:
    def __init__(self, server_url, session_name):
        self.server_url = server_url.rstrip("/")
        self.session_name = session_name
        self.camera = CameraStream()
        self.us = USGStream()
        self.detector = DetectorStream()
        self.active_stream = None
        self._spool = None
        self._uploaders = {}

    def _post(self, endpoint, json_data=None, files=None):
        url = f"{self.server_url}{endpoint}"
        try:
            response = requests.post(url, json=json_data, files=files, timeout=10, headers=self._headers())
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            print(f"[edge] Request failed ({endpoint}): {exc}")
            raise

    def _headers(self):
        if not self.server_url.startswith("https://"):
            raise RuntimeError("Edge credentials require an HTTPS server URL")
        token = os.environ.get("ULTRACLEAR_EDGE_TOKEN")
        if not token:
            raise RuntimeError("ULTRACLEAR_EDGE_TOKEN is not configured")
        headers = {"X-Edge-Token": token}
        device_id = os.environ.get("ULTRACLEAR_EDGE_DEVICE_ID")
        if device_id:
            headers["X-Edge-Id"] = device_id
        return headers

    def start_phase1(self):
        print(f"[edge] Starting Phase 1 for session '{self.session_name}'...")
        started = False
        try:
            self._spool = tempfile.TemporaryDirectory(prefix="ultraclear-frames-")
            self.camera.error = None
            self.us.error = None
            self.camera.connect()
            self.us.connect()
            self._post("/api/cloud/phase1/start", {"session": self.session_name})
            started = True
            self._start_frame_upload("mapping", self.camera)
            self._start_frame_upload("us", self.us)
        except Exception:
            self.camera.disconnect()
            self.us.disconnect()
            self._finish_frame_uploads()
            if started:
                self._post("/api/cloud/phase1/stop")
            raise
        print("[edge] Phase 1 streaming active.")

    def stop_phase1(self):
        print("[edge] Stopping Phase 1...")
        self.camera.stop_recording()
        self.us.stop_recording()
        self.camera.disconnect()
        self.us.disconnect()
        errors = self._finish_frame_uploads()
        self._post("/api/cloud/phase1/stop")
        for stream in (self.camera, self.us):
            if stream.error:
                errors.append(f"{stream.name} capture stopped: {stream.error}")
        if errors:
            raise RuntimeError(f"Some frames could not be captured or uploaded: {errors[0]}")
        print("[edge] Phase 1 recording stopped; cloud processing continues.")

    def wait_for_phase1(self):
        print("[edge] Waiting for cloud Phase 1 processing...")
        while True:
            response = requests.get(f"{self.server_url}/api/edge/status", timeout=10, headers=self._headers())
            response.raise_for_status()
            status = response.json()
            if (status["session_name"] != Path(self.session_name).as_posix()
                    and status["session"] != str(Path(self.session_name))):
                raise RuntimeError("Cloud session changed while waiting for Phase 1")
            phase = status["phases"]["1"]
            if phase == "done":
                print("[edge] Cloud Phase 1 finished.")
                return
            if phase != "processing":
                raise RuntimeError(f"Cloud Phase 1 is {phase}; inspect the cloud logs")
            time.sleep(2)

    def start_phase2(self, use_detector=True):
        print(f"[edge] Starting Phase 2 for session '{self.session_name}'...")
        result = self._post("/api/cloud/phase2/start", {"session": self.session_name, "detector": use_detector})

        self.camera = CameraStream() # tracking camera stream
        self._spool = tempfile.TemporaryDirectory(prefix="ultraclear-frames-")
        self.camera.connect()
        self._start_frame_upload("tracking", self.camera, result["next_index"])

        if use_detector:
            self.detector.connect()
            self.detector.start_recording(Path("local_tmp_det"))
            # Configure detector measurement callback to upload measurements
            self.detector.start_measuring(config.DETECTOR_WINDOW_S, self._on_detector_measurement)

        print("[edge] Phase 2 streaming active.")

    def stop_phase2(self):
        print("[edge] Stopping Phase 2...")
        self.camera.stop_recording()
        if self.detector.recording:
            self.detector.stop_recording()
        self.camera.disconnect()
        if self.detector.connected:
            self.detector.disconnect()
        errors = self._finish_frame_uploads()
        self._post("/api/cloud/phase2/stop")
        if self.camera.error:
            errors.append(f"{self.camera.name} capture stopped: {self.camera.error}")
        if errors:
            raise RuntimeError(f"Some frames could not be captured or uploaded: {errors[0]}")
        print("[edge] Phase 2 finished.")

    def _start_frame_upload(self, stream_type, stream, next_index=1):
        directory = Path(self._spool.name) / stream_type
        stream.start_recording(directory)
        uploader = FrameUploader(self, stream_type, directory, self.session_name, next_index)
        self._uploaders[stream_type] = uploader
        uploader.start()

    def _finish_frame_uploads(self):
        errors = []
        for uploader in self._uploaders.values():
            error = uploader.finish()
            if error:
                errors.append(error)
        self._uploaders.clear()
        if self._spool is not None:
            self._spool.cleanup()
            self._spool = None
        return errors

    def _on_detector_measurement(self, result):
        data = {
            "session": self.session_name,
            "timestamp": result["timestamp"],
            "counts": result["counts"],
            "window_s": result["window_s"]
        }
        try:
            response = requests.post(f"{self.server_url}/api/ingest/detector", json=data, timeout=5,
                                     headers=self._headers())
            response.raise_for_status()
        except Exception as exc:
            print(f"[edge] Failed uploading detector measurement: {exc}")
        return result

    def run_remote(self):
        if not self.server_url.startswith("https://"):
            raise ValueError("Remote control requires an HTTPS server URL")
        self._headers()
        completed = {}
        previous_code = None
        print("[edge] Waiting for recording commands from cloud.")
        while True:
            try:
                response = requests.get(f"{self.server_url}/api/edge/command", headers=self._headers(), timeout=10)
                response.raise_for_status()
                state = response.json()
                code = state.get("pairing_code")
                if code and code != previous_code:
                    print(f"[edge] Pairing code: {code}")
                previous_code = code
                command = state["command"]
                if command:
                    command_id = command["id"]
                    if command_id not in completed:
                        error = None
                        try:
                            if command["action"] == "start":
                                self._post("/api/edge/prepare", {"id": command_id})
                                self.session_name = command["session"]
                                self.start_phase1()
                            elif command["action"] == "stop":
                                if self.session_name != command["session"]:
                                    raise RuntimeError("Stop command does not match the edge session")
                                self.stop_phase1()
                            else:
                                raise ValueError(f"Unknown command: {command['action']}")
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"
                            print(f"[edge] {error}")
                        completed[command_id] = error
                    self._post("/api/edge/complete", {"id": command_id, "error": completed[command_id]})
                    completed = {command_id: completed[command_id]}
            except requests.RequestException as exc:
                print(f"[edge] Cloud connection failed: {exc}")
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True, help="Cloud server URL, e.g. http://192.168.1.50:5050")
    parser.add_argument("--session", default=config.DEFAULT_SESSION, help="Session name in cloud data directory")
    parser.add_argument("--no-detector", action="store_true", help="Disable gamma detector in phase 2")
    parser.add_argument("--remote-control", action="store_true", help="Wait for browser recording commands")
    args = parser.parse_args()

    client = EdgeClient(args.server, args.session)
    if args.remote_control:
        from edge_webrtc import EdgeWebRTC

        webrtc = EdgeWebRTC(client, config.CAMERA_FPS)
        webrtc.start()
        try:
            client.run_remote()
        except KeyboardInterrupt:
            print("\n[edge] Interrupted by user.")
        finally:
            webrtc.stop()
        return
    print("Edge client ready. Press Ctrl+C to stop.")
    try:
        # Example interactive workflow or manual orchestration
        client.start_phase1()
        input("Press Enter to stop Phase 1 and start processing...")
        client.stop_phase1()
        client.wait_for_phase1()

        input("Press Enter to start Phase 2 (Tracking + Gamma)...")
        client.start_phase2(use_detector=not args.no_detector)
        
        if not args.no_detector:
            print(f"Starting detector measurements ({config.DETECTOR_WINDOW_S}s window)...")
            # Measurements will be automatically uploaded via callback

        input("Press Enter to stop Phase 2 and finish session...")
        client.stop_phase2()
    except KeyboardInterrupt:
        print("\n[edge] Interrupted by user.")
    except Exception as exc:
        print(f"[edge] Error: {exc}")


if __name__ == "__main__":
    main()
