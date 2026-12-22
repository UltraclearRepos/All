import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import controller as controller_module
import server
from device_registry import DeviceRegistry


class DevicePairingTests(unittest.TestCase):
    def test_create_edge_credentials_does_not_overwrite_or_print_token(self):
        script = Path(__file__).resolve().parents[1] / "create_edge_credentials.py"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "credentials.json"
            command = [sys.executable, str(script), "edge-1", str(path)]
            created = subprocess.run(command, input="example-token", text=True, capture_output=True)
            self.assertEqual(created.returncode, 0)
            self.assertNotIn("example-token", created.stdout + created.stderr)
            self.assertEqual(json.loads(path.read_text()), {"edge-1": "example-token"})
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            second = subprocess.run(command, input="other-token", text=True, capture_output=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(json.loads(path.read_text()), {"edge-1": "example-token"})

    def test_two_devices_are_isolated_and_release_is_blocked_while_recording(self):
        class FakeOnlineSession:
            def __init__(self, session, overlays=False):
                self.session = session

            def run_stage(self, stage, output, on_process):
                return True

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            credentials = root / "devices.json"
            credentials.write_text(json.dumps({"edge-a": "token-a", "edge-b": "token-b"}))
            registry = DeviceRegistry()

            def verify_user(authorization):
                return authorization.removeprefix("Bearer ")

            def build_video(session):
                (session / "camera_recording.mp4").write_bytes(b"recorded video")

            with patch.dict(os.environ, {"ULTRACLEAR_EDGE_CREDENTIALS_FILE": str(credentials)}), \
                 patch.object(server, "device_registry", registry), \
                 patch.object(server, "controller", Mock()), \
                 patch.object(server, "verify_user", side_effect=verify_user), \
                 patch.object(server, "build_camera_video", side_effect=build_video), \
                 patch.object(controller_module, "DATA_DIR", root), \
                 patch.object(controller_module, "OnlineSession", FakeOnlineSession):
                http = TestClient(server.app, base_url="https://testserver")
                alice = {"Authorization": "Bearer alice"}
                bob = {"Authorization": "Bearer bob"}
                edge_a = {"X-Edge-Id": "edge-a", "X-Edge-Token": "token-a"}
                edge_b = {"X-Edge-Id": "edge-b", "X-Edge-Token": "token-b"}
                wrong = {"X-Edge-Id": "edge-b", "X-Edge-Token": "token-a"}
                self.assertEqual(http.get("/api/edge/command", headers=wrong).status_code, 401)
                self.assertEqual(http.get("/api/recording/status", headers=alice).json(), {"paired": False})
                code_a = http.get("/api/edge/command", headers=edge_a).json()["pairing_code"]
                code_b = http.get("/api/edge/command", headers=edge_b).json()["pairing_code"]
                self.assertNotEqual(code_a, code_b)
                a = http.post("/api/recording/pair", json={"code": code_a}, headers=alice)
                b = http.post("/api/recording/pair", json={"code": code_b}, headers=bob)
                self.assertEqual((a.status_code, b.status_code), (200, 200))
                self.assertNotEqual(a.json()["session_id"], b.json()["session_id"])
                self.assertEqual(http.post("/api/recording/pair", json={"code": code_a},
                                           headers={"Authorization": "Bearer charlie"}).status_code, 409)

                sessions = []
                for user, edge in ((alice, edge_a), (bob, edge_b)):
                    start = http.post("/api/recording/command", json={"action": "start"}, headers=user)
                    self.assertEqual(start.status_code, 200)
                    command = http.get("/api/edge/command", headers=edge).json()["command"]
                    sessions.append(command["session"])
                    self.assertEqual(http.post("/api/edge/prepare", json={"id": command["id"]},
                                               headers=edge).status_code, 200)
                    self.assertEqual(http.post("/api/cloud/phase1/start", json={"session": command["session"]},
                                               headers=edge).status_code, 200)
                    self.assertEqual(http.post("/api/edge/complete", json={"id": command["id"]},
                                               headers=edge).status_code, 200)
                self.assertNotEqual(sessions[0], sessions[1])
                for user in (alice, bob):
                    deadline = time.monotonic() + 5
                    while http.get("/api/recording/status", headers=user).json()["state"] != "recording":
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.01)
                    self.assertEqual(http.post("/api/recording/end", headers=user).status_code, 409)

                offer = http.post("/api/recording/webrtc/offer",
                                  json={"session": sessions[0], "sdp": "offer-a"}, headers=alice).json()
                self.assertIsNone(http.get("/api/edge/webrtc", headers=edge_b).json()["offer"])
                self.assertEqual(http.get("/api/edge/webrtc", headers=edge_a).json()["offer"]["id"], offer["id"])
                answer = {"id": offer["id"], "session": sessions[0], "sdp": "answer-a"}
                self.assertEqual(http.post("/api/edge/webrtc/answer", json=answer, headers=edge_b).status_code, 409)
                self.assertEqual(http.post("/api/edge/webrtc/answer", json=answer, headers=edge_a).status_code, 200)
                self.assertEqual(http.get(f"/api/recording/webrtc/answer/{offer['id']}",
                                          params={"session": sessions[0]}, headers=bob).status_code, 409)
                self.assertEqual(http.get(f"/api/recording/webrtc/answer/{offer['id']}",
                                          params={"session": sessions[0]}, headers=alice).json()["sdp"], "answer-a")

                ok, png = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))
                self.assertTrue(ok)
                frame = {"frame": ("frame.png", png.tobytes(), "image/png")}
                data = {"session": sessions[0], "stream_type": "mapping", "index": 1, "timestamp": 1}
                self.assertEqual(http.post("/api/ingest/frame", data=data, files=frame, headers=edge_b).status_code, 409)
                self.assertEqual(http.post("/api/ingest/frame", data=data, files=frame, headers=edge_a).status_code, 200)

                for user, edge in ((alice, edge_a), (bob, edge_b)):
                    self.assertEqual(http.post("/api/recording/command", json={"action": "stop"},
                                               headers=user).status_code, 200)
                    command = http.get("/api/edge/command", headers=edge).json()["command"]
                    self.assertEqual(http.post("/api/cloud/phase1/stop", headers=edge).status_code, 200)
                    self.assertEqual(http.post("/api/edge/complete", json={"id": command["id"]},
                                               headers=edge).status_code, 200)
                    deadline = time.monotonic() + 5
                    while http.get("/api/recording/status", headers=user).json()["state"] != "preview":
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.01)
                original_session_id = a.json()["session_id"]
                self.assertEqual(http.post("/api/recording/command", json={"action": "start"},
                                           headers=alice).status_code, 200)
                command = http.get("/api/edge/command", headers=edge_a).json()["command"]
                self.assertNotEqual(command["session"], sessions[0])
                self.assertEqual(http.post("/api/edge/prepare", json={"id": command["id"]},
                                           headers=edge_a).status_code, 200)
                self.assertFalse((root / sessions[0]).exists())
                self.assertEqual(http.get("/api/recording/status", headers=alice).json()["session_id"],
                                 original_session_id)
                self.assertEqual(http.post("/api/cloud/phase1/start", json={"session": command["session"]},
                                           headers=edge_a).status_code, 200)
                self.assertEqual(http.post("/api/edge/complete", json={"id": command["id"]},
                                           headers=edge_a).status_code, 200)
                deadline = time.monotonic() + 5
                while http.get("/api/recording/status", headers=alice).json()["state"] != "recording":
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                http.post("/api/recording/command", json={"action": "stop"}, headers=alice)
                command = http.get("/api/edge/command", headers=edge_a).json()["command"]
                self.assertEqual(http.post("/api/cloud/phase1/stop", headers=edge_a).status_code, 200)
                self.assertEqual(http.post("/api/edge/complete", json={"id": command["id"]},
                                           headers=edge_a).status_code, 200)
                deadline = time.monotonic() + 5
                while http.get("/api/recording/status", headers=alice).json()["state"] != "preview":
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                self.assertEqual(http.post("/api/recording/end", headers=alice).status_code, 200)
                self.assertEqual(http.get("/api/recording/status", headers=alice).json(), {"paired": False})
                self.assertTrue((root / command["session"] / "camera_recording.mp4").is_file())
                self.assertEqual(http.get("/api/recording/status", headers=bob).json()["state"], "preview")
                new_code = http.get("/api/edge/command", headers=edge_a).json()["pairing_code"]
                self.assertNotEqual(new_code, code_a)
                self.assertEqual(http.post("/api/recording/pair", json={"code": new_code}, headers=alice).status_code, 200)

    def test_expired_code_and_pairing_attempt_limit(self):
        registry = DeviceRegistry()
        with patch("device_registry.time.monotonic") as clock, \
             patch("recording_control.time.monotonic") as control_clock:
            clock.return_value = control_clock.return_value = 100
            device = registry.edge("edge")
            device.control.poll()
            code = registry.pairing_code("edge")
            clock.return_value = control_clock.return_value = 401
            device.control.poll()
            with self.assertRaisesRegex(RuntimeError, "expired"):
                registry.claim("alice", code)
            for _ in range(9):
                with self.assertRaisesRegex(RuntimeError, "Invalid"):
                    registry.claim("alice", "00000000")
            with self.assertRaisesRegex(RuntimeError, "Too many"):
                registry.claim("alice", registry.pairing_code("edge"))


if __name__ == "__main__":
    unittest.main()
