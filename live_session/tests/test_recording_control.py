import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlparse

from fastapi.testclient import TestClient

import server
import edge_client
from recording_control import RecordingControl


class RecordingControlTests(unittest.TestCase):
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
            self.assertEqual(client.get("/api/recording/video").status_code, 401)
            ticket = client.post("/api/recording/ticket", headers=user)
            self.assertEqual(ticket.status_code, 204)
            self.assertIn("HttpOnly", ticket.headers["set-cookie"])
            response = client.get("/api/recording/video", headers={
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


if __name__ == "__main__":
    unittest.main()
