import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi.testclient import TestClient

import controller as controller_module
import server
import edge_client
from recording_control import RecordingControl
from streams import FrameStream


class RecordingControlTests(unittest.TestCase):
    def test_webrtc_signaling_is_authenticated_and_scoped_to_the_recording(self):
        control = RecordingControl()
        controller = Mock()
        controller.session = None
        controller.phases = {"1": "idle"}
        with patch.object(server, "controller", controller), \
             patch.object(server, "recording_control", control), \
             patch.object(server, "verify_user", return_value="alice"), \
             patch.dict(os.environ, {"ULTRACLEAR_EDGE_TOKEN": "test-edge"}):
            http = TestClient(server.app, base_url="https://testserver")
            user = {"Authorization": "Bearer user-token"}
            edge = {"X-Edge-Token": "test-edge"}
            self.assertEqual(http.get("/api/edge/webrtc").status_code, 401)
            self.assertEqual(http.post("/api/recording/webrtc/offer",
                                       json={"session": "old", "sdp": "offer"}, headers=user).status_code, 409)
            control.poll()
            control.submit("alice", "start")
            command = control.poll()
            control.complete(command["id"], None)
            session = control.session
            with self.assertRaisesRegex(RuntimeError, "Another user"):
                control.create_webrtc_offer("bob", session, "offer")
            response = http.post("/api/recording/webrtc/offer",
                                 json={"session": session, "sdp": "offer"}, headers=user)
            self.assertEqual(response.status_code, 200)
            offer_id = response.json()["id"]
            offer = http.get("/api/edge/webrtc", headers=edge).json()["offer"]
            self.assertEqual(offer, {"id": offer_id, "session": session, "sdp": "offer"})
            self.assertEqual(http.get("/api/edge/webrtc", headers=edge).json()["offer"], offer)
            self.assertEqual(http.post("/api/edge/webrtc/answer", headers=edge,
                                       json={"id": offer_id, "session": "old", "sdp": "answer"}).status_code, 409)
            response = http.post("/api/edge/webrtc/answer", headers=edge,
                                 json={"id": offer_id, "session": session, "sdp": "answer"})
            self.assertEqual(response.status_code, 200)
            result = http.get(f"/api/recording/webrtc/answer/{offer_id}",
                              params={"session": session}, headers=user).json()
            self.assertEqual(result, {"status": "answered", "sdp": "answer"})
            self.assertIsNone(http.get("/api/edge/webrtc", headers=edge).json()["offer"])
            control.submit("alice", "stop")
            self.assertEqual(http.get(f"/api/recording/webrtc/answer/{offer_id}",
                                      params={"session": session}, headers=user).status_code, 409)

    def test_webrtc_poll_keeps_edge_online_while_command_is_running(self):
        control = RecordingControl()
        with patch("recording_control.time.monotonic") as clock:
            clock.return_value = 100
            control.poll()
            control.submit("alice", "start")
            control.accept(control.poll()["id"])
            clock.return_value = 116
            self.assertFalse(control.snapshot("alice")["edge_connected"])
            control.poll_webrtc()
            self.assertTrue(control.snapshot("alice")["edge_connected"])

    def test_webrtc_offers_expire_and_old_answers_are_rejected(self):
        control = RecordingControl()
        control.poll()
        control.submit("alice", "start")
        command = control.poll()
        control.complete(command["id"], None)
        first = control.create_webrtc_offer("alice", control.session, "first")
        second = control.create_webrtc_offer("alice", control.session, "second")
        with self.assertRaisesRegex(RuntimeError, "offer"):
            control.complete_webrtc_offer(first, control.session, "answer", None)
        control.webrtc_offer["created"] -= 61
        self.assertEqual(control.webrtc_result("alice", control.session, second)["status"], "expired")
        self.assertIsNone(control.poll_webrtc()["offer"])

    def test_owner_lifecycle_and_retry_after_failed_start(self):
        control = RecordingControl()
        control.poll()
        status = control.submit("alice", "start")
        command = control.poll()
        self.assertEqual(status["state"], "starting")
        with self.assertRaisesRegex(RuntimeError, "Another user"):
            control.snapshot("bob")
        control.complete(command["id"], "device unavailable")
        self.assertIsNone(control.session)
        self.assertEqual(control.snapshot("alice")["state"], "failed")
        control.submit("alice", "start")
        command = control.poll()
        control.complete(command["id"], None)
        control.submit("alice", "stop")
        command = control.poll()
        control.complete(command["id"], None)
        self.assertEqual(control.snapshot("alice")["state"], "preview")
        self.assertEqual(control.submit("alice", "start")["state"], "starting")

    def test_credentials_and_recording_commands(self):
        control = RecordingControl()
        controller = Mock()
        controller.session = None
        controller.phases = {"1": "idle"}
        auth = Mock(ok=True, status_code=200)
        auth.json.return_value = {"username": "alice"}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(server, "controller", controller), \
             patch.object(server, "recording_control", control), \
             patch.object(server.requests, "get", return_value=auth), \
             patch.object(server, "session_path", side_effect=lambda name: Path(directory) / name), \
             patch.object(server, "build_camera_video") as build_video, \
             patch.dict(os.environ, {"ULTRACLEAR_EDGE_TOKEN": "test-edge",
                                     "ULTRACLEAR_AUTH_VERIFY_URL": "https://auth.example/verify"}):
            client = TestClient(server.app, base_url="https://testserver")
            user = {"Authorization": "Bearer user-token"}
            edge = {"X-Edge-Token": "test-edge"}
            self.assertEqual(client.post("/api/recording/command", json={"action": "start"}).status_code, 401)
            self.assertEqual(client.get("/api/edge/command").status_code, 401)
            self.assertEqual(client.get("/api/edge/command", headers=edge).status_code, 200)
            self.assertEqual(client.post("/api/recording/command", json={"action": "start"}, headers=user).status_code, 200)
            command = client.get("/api/edge/command", headers=edge).json()["command"]
            self.assertEqual(client.post("/api/edge/prepare", json={"id": command["id"]}, headers=edge).status_code, 200)
            self.assertEqual(client.post("/api/edge/complete", json={"id": command["id"]}, headers=edge).status_code, 200)
            self.assertEqual(client.post("/api/recording/command", json={"action": "stop"}, headers=user).status_code, 200)
            command = client.get("/api/edge/command", headers=edge).json()["command"]
            self.assertEqual(client.post("/api/edge/complete", json={"id": command["id"]}, headers=edge).status_code, 200)
            for _ in range(100):
                if control.snapshot("alice")["state"] == "preview":
                    break
                time.sleep(0.01)
            self.assertEqual(control.snapshot("alice")["state"], "preview")
            build_video.assert_called_once()
            video = Path(directory) / control.session / "camera_recording.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"0123456789")
            self.assertEqual(client.get("/api/recording/video", params={"session": control.session}).status_code, 401)
            ticket = client.post("/api/recording/ticket", headers=user)
            self.assertEqual(ticket.status_code, 204)
            self.assertIn("HttpOnly", ticket.headers["set-cookie"])
            old_session = control.session
            response = client.get("/api/recording/video", params={"session": old_session}, headers={
                "Range": "bytes=2-5",
                "Cookie": f"recording_ticket={client.cookies.get('recording_ticket')}",
            })
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.content, b"2345")
            client.get("/api/edge/command", headers=edge)
            self.assertEqual(client.post("/api/recording/command", json={"action": "start"}, headers=user).status_code, 200)
            command = client.get("/api/edge/command", headers=edge).json()["command"]
            for _ in range(2):
                self.assertEqual(client.post("/api/edge/prepare", json={"id": command["id"]}, headers=edge).status_code, 200)
            controller.discard_web_session.assert_called_once_with(command["previous_session"])
            control.complete(command["id"], None)
            control.submit("alice", "stop")
            command = control.poll()
            control.complete(command["id"], None)
            new_video = Path(directory) / control.session / "camera_recording.mp4"
            new_video.parent.mkdir(parents=True)
            new_video.write_bytes(b"new recording")
            cookie = {"Cookie": f"recording_ticket={client.cookies.get('recording_ticket')}"}
            self.assertEqual(client.get("/api/recording/video", params={"session": old_session}, headers=cookie).status_code, 409)
            response = client.get("/api/recording/video", params={"session": control.session}, headers=cookie)
            self.assertEqual(response.content, b"new recording")

    def test_remote_edge_polls_and_executes_start_and_stop(self):
        control = RecordingControl()
        controller = Mock()
        controller.session = None
        controller.phases = {"1": "idle"}
        with patch.object(server, "controller", controller), \
             patch.object(server, "recording_control", control), \
             patch.object(server, "verify_user", return_value="alice"), \
             patch.object(server, "build_camera_video"), \
             patch.dict(os.environ, {"ULTRACLEAR_EDGE_TOKEN": "test-edge"}):
            http = TestClient(server.app, base_url="https://testserver")
            edge = edge_client.EdgeClient("https://testserver", "unused")
            edge.start_phase1 = Mock()
            edge.stop_phase1 = Mock()

            def get(url, headers, timeout):
                return http.get(urlparse(url).path, headers=headers)

            def post(url, json=None, files=None, timeout=None, headers=None):
                return http.post(urlparse(url).path, json=json, headers=headers)

            def run_once():
                with patch.object(edge_client.requests, "get", side_effect=get), \
                     patch.object(edge_client.requests, "post", side_effect=post), \
                     patch.object(edge_client.time, "sleep", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        edge.run_remote()

            headers = {"Authorization": "Bearer user-token"}
            control.poll()
            http.post("/api/recording/command", json={"action": "start"}, headers=headers)
            run_once()
            for _ in range(100):
                if control.snapshot("alice")["state"] == "recording":
                    break
                time.sleep(0.01)
            self.assertEqual(control.snapshot("alice")["state"], "recording")
            self.assertEqual(edge.session_name, control.session)
            edge.start_phase1.assert_called_once()

            http.post("/api/recording/command", json={"action": "stop"}, headers=headers)
            run_once()
            for _ in range(100):
                if control.snapshot("alice")["state"] == "preview":
                    break
                time.sleep(0.01)
            self.assertEqual(control.snapshot("alice")["state"], "preview")
            edge.stop_phase1.assert_called_once()

    def test_record_again_encodes_only_the_new_session(self):
        class FakeOnlineSession:
            def __init__(self, session, overlays=False):
                pass

            def run_stage(self, stage, output, on_process):
                return True

        class FakeStream(FrameStream):
            def _open(self):
                pass

            def _close(self):
                pass

            def _capture_loop(self):
                while self.running:
                    time.sleep(0.01)

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(controller_module, "DATA_DIR", Path(directory)), \
             patch.object(controller_module, "OnlineSession", FakeOnlineSession), \
             patch.object(server, "verify_user", return_value="alice"), \
             patch.dict(os.environ, {"ULTRACLEAR_EDGE_TOKEN": "test-edge"}):
            controller = controller_module.Controller()
            control = RecordingControl()
            with patch.object(server, "controller", controller), \
                 patch.object(server, "recording_control", control):
                http = TestClient(server.app, base_url="https://testserver")
                edge_headers = {"X-Edge-Token": "test-edge"}
                user_headers = {"Authorization": "Bearer user-token"}
                edge = edge_client.EdgeClient("https://testserver", "unused")
                edge.camera = FakeStream()
                edge.us = FakeStream()

                class Transport:
                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        pass

                    def post(self, url, data, files, timeout, headers):
                        time.sleep(0.02)
                        return http.post(urlparse(url).path, data=data, files=files, headers=headers)

                def post(endpoint, json_data=None, files=None):
                    response = http.post(endpoint, json=json_data, headers=edge_headers)
                    response.raise_for_status()
                    return response.json()

                edge._post = post

                def wait_for(state):
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        if control.snapshot("alice")["state"] == state:
                            return
                        time.sleep(0.01)
                    self.fail(f"Recording did not reach {state}")

                def record(value):
                    http.get("/api/edge/command", headers=edge_headers)
                    response = http.post("/api/recording/command", json={"action": "start"}, headers=user_headers)
                    self.assertEqual(response.status_code, 200)
                    command = http.get("/api/edge/command", headers=edge_headers).json()["command"]
                    self.assertEqual(http.post("/api/edge/prepare", json={"id": command["id"]},
                                               headers=edge_headers).status_code, 200)
                    edge.session_name = command["session"]
                    edge.start_phase1()
                    http.post("/api/edge/complete", json={"id": command["id"]}, headers=edge_headers)
                    wait_for("recording")
                    for index in range(3):
                        frame = np.full((20, 20, 3), value, dtype=np.uint8)
                        edge.camera._publish(frame, 10.0 + index * 0.1)
                        edge.us._publish(frame, 10.0 + index * 0.1)
                    http.post("/api/recording/command", json={"action": "stop"}, headers=user_headers)
                    command = http.get("/api/edge/command", headers=edge_headers).json()["command"]
                    edge.stop_phase1()
                    http.post("/api/edge/complete", json={"id": command["id"]}, headers=edge_headers)
                    wait_for("preview")
                    return control.session

                with patch.object(edge_client.requests, "Session", return_value=Transport()):
                    first = record(20)
                    second = record(200)
                self.assertNotEqual(first, second)
                self.assertFalse((Path(directory) / first).exists())
                ok, encoded = cv2.imencode(".png", np.zeros((2, 2, 3), dtype=np.uint8))
                self.assertTrue(ok)
                late = http.post("/api/ingest/frame", headers=edge_headers,
                                 data={"session": first, "stream_type": "mapping", "index": 1, "timestamp": 1},
                                 files={"frame": ("late.png", encoded.tobytes(), "image/png")})
                self.assertEqual(late.status_code, 409)
                self.assertFalse((Path(directory) / first).exists())
                current = Path(directory) / second
                self.assertEqual(len(list((current / "input/camera/mapping/frames").glob("*.png"))), 3)
                capture = cv2.VideoCapture(str(current / "camera_recording.mp4"))
                try:
                    ok, frame = capture.read()
                    self.assertTrue(ok)
                    self.assertGreater(float(frame[240, 320].mean()), 180)
                    self.assertGreater(float(frame[240, 960].mean()), 180)
                finally:
                    capture.release()
                http.post("/api/recording/ticket", headers=user_headers)
                cookie = {"Cookie": f"recording_ticket={http.cookies.get('recording_ticket')}"}
                self.assertEqual(http.get("/api/recording/video", params={"session": first}, headers=cookie).status_code, 409)
                response = http.get("/api/recording/video", params={"session": second},
                                    headers={**cookie, "Range": "bytes=0-31"})
                self.assertEqual(response.status_code, 206)
                self.assertEqual(len(response.content), 32)


if __name__ == "__main__":
    unittest.main()
