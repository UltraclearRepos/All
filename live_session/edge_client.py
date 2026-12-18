"""Edge client script: runs on the local machine connected to physical sensors
(USB Camera, Telemed US probe, Teensy gamma detector) and streams captured data
over HTTP to the cloud server backend.

Usage:
    python edge_client.py --server http://<cloud-ip>:5050 --session online/session_1
"""

import argparse
import sys
import threading
import time
import requests
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_config as config
from streams import CameraStream, USGStream, DetectorStream


class EdgeClient:
    def __init__(self, server_url, session_name):
        self.server_url = server_url.rstrip("/")
        self.session_name = session_name
        self.camera = CameraStream()
        self.us = USGStream()
        self.detector = DetectorStream()
        self.active_stream = None
        self._upload_locks = {}

    def _post(self, endpoint, json_data=None, files=None):
        url = f"{self.server_url}{endpoint}"
        try:
            response = requests.post(url, json=json_data, files=files, timeout=10)
            if not response.ok:
                raise RuntimeError(f"Server error {response.status_code}: {response.text}")
            return response.json()
        except requests.RequestException as exc:
            print(f"[edge] Request failed ({endpoint}): {exc}")
            raise

    def start_phase1(self):
        print(f"[edge] Starting Phase 1 for session '{self.session_name}'...")
        self._post("/api/cloud/phase1/start", {"session": self.session_name})
        
        # Connect devices
        self.camera.connect()
        self.us.connect()

        # Hook stream publishing to upload to cloud
        self.camera._publish = self._make_publisher("mapping", self.camera)
        self.us._publish = self._make_publisher("us", self.us)

        # Start recording queues (dummy output dirs for local tracking)
        self.camera.start_recording(Path("local_tmp_cam"))
        self.us.start_recording(Path("local_tmp_us"))
        print("[edge] Phase 1 streaming active.")

    def stop_phase1(self):
        print("[edge] Stopping Phase 1...")
        with self._upload_locks["mapping"]:
            self.camera.stop_recording()
        with self._upload_locks["us"]:
            self.us.stop_recording()
        self.camera.disconnect()
        self.us.disconnect()
        self._post("/api/cloud/phase1/stop")
        print("[edge] Phase 1 recording stopped; cloud processing continues.")

    def wait_for_phase1(self):
        print("[edge] Waiting for cloud Phase 1 processing...")
        while True:
            response = requests.get(f"{self.server_url}/api/status", timeout=10)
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
        self.camera.connect()
        self.camera._publish = self._make_publisher("tracking", self.camera, result["next_index"])
        self.camera.start_recording(Path("local_tmp_track"))

        if use_detector:
            self.detector.connect()
            self.detector.start_recording(Path("local_tmp_det"))
            # Configure detector measurement callback to upload measurements
            self.detector.start_measuring(config.DETECTOR_WINDOW_S, self._on_detector_measurement)

        print("[edge] Phase 2 streaming active.")

    def stop_phase2(self):
        print("[edge] Stopping Phase 2...")
        with self._upload_locks["tracking"]:
            self.camera.stop_recording()
        if self.detector.recording:
            self.detector.stop_recording()
        self.camera.disconnect()
        if self.detector.connected:
            self.detector.disconnect()
        self._post("/api/cloud/phase2/stop")
        print("[edge] Phase 2 finished.")

    def _make_publisher(self, stream_type, stream_obj, next_index=1):
        index = next_index - 1
        lock = self._upload_locks[stream_type] = threading.Lock()
        def publish(frame, timestamp):
            nonlocal index
            with lock:
                if not stream_obj.recording:
                    return
                index += 1
                ok, encoded = cv2.imencode(".png", frame)
                if not ok:
                    print(f"[edge] Failed encoding {stream_type} frame {index}")
                    return
                files = {"frame": (f"{index:06d}.png", encoded.tobytes(), "image/png")}
                data = {
                    "session": self.session_name,
                    "stream_type": stream_type,
                    "index": index,
                    "timestamp": timestamp
                }
                try:
                    response = requests.post(f"{self.server_url}/api/ingest/frame", data=data, files=files, timeout=5)
                    response.raise_for_status()
                except requests.RequestException as exc:
                    print(f"[edge] Failed uploading frame {index}: {exc}")
        return publish

    def _on_detector_measurement(self, result):
        data = {
            "session": self.session_name,
            "timestamp": result["timestamp"],
            "counts": result["counts"],
            "window_s": result["window_s"]
        }
        try:
            requests.post(f"{self.server_url}/api/ingest/detector", json=data, timeout=5)
        except Exception as exc:
            print(f"[edge] Failed uploading detector measurement: {exc}")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True, help="Cloud server URL, e.g. http://192.168.1.50:5050")
    parser.add_argument("--session", default=config.DEFAULT_SESSION, help="Session name in cloud data directory")
    parser.add_argument("--no-detector", action="store_true", help="Disable gamma detector in phase 2")
    args = parser.parse_args()

    client = EdgeClient(args.server, args.session)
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
