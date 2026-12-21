import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import cv2
from fastapi import HTTPException

import controller as controller_module
import edge_client
import server


class CloudPhaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.mapping_done = threading.Event()
        self.tracking_done = threading.Event()
        self.fail_mapping = False
        self.stages = []
        test = self

        class FakeOnlineSession:
            def __init__(self, session, overlays=False):
                self.session = session

            def run_stage(self, stage, output, on_process):
                test.stages.append(stage)
                if stage == "mapping":
                    if not test.mapping_done.wait(5):
                        return False
                    if test.fail_mapping:
                        return False
                    map_path = self.session / "tracking/mapping/map/global_map.npz"
                    map_path.parent.mkdir(parents=True, exist_ok=True)
                    map_path.touch()
                if stage == "tracking" and not test.tracking_done.wait(5):
                    return False
                return True

        self.patches = [
            patch.object(controller_module, "DATA_DIR", Path(self.temp.name)),
            patch.object(controller_module, "OnlineSession", FakeOnlineSession),
            patch.object(server, "verify_edge"),
        ]
        for item in self.patches:
            item.start()
        self.controller = controller_module.Controller()
        self.server_patch = patch.object(server, "controller", self.controller)
        self.server_patch.start()

    def tearDown(self):
        self.mapping_done.set()
        self.tracking_done.set()
        for job in self.controller.jobs:
            job.wait()
        self.server_patch.stop()
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def wait_for_state(self, phase, state):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.controller.phases[phase] == state:
                return
            time.sleep(0.01)
        self.fail(f"Phase {phase}: expected {state}, got {self.controller.phases[phase]}")

    def test_phase_lifecycle_and_phase2_resume(self):
        request = server.SessionRequest(session="online/test")
        self.assertEqual(server.cloud_start_phase1(request), {"ok": True})
        session = Path(self.temp.name) / "online/test"
        self.assertEqual(self.controller.scene.session, session)
        ok, encoded = cv2.imencode(".png", np.zeros((12, 16, 3), dtype=np.uint8))
        self.assertTrue(ok)
        self.controller.ingest_frame("online/test", "us", 1, 123.5, encoded.tobytes())
        self.assertEqual((session / "input/us/timestamps/000001.csv").read_text(), "123.500000\n")

        server.cloud_stop_phase1()
        self.assertTrue((session / "input/us/finished").is_file())
        self.assertTrue((session / "input/camera/mapping/finished").is_file())
        with self.assertRaises(HTTPException) as error:
            server.cloud_start_phase2(server.Phase2Request(session="online/test"))
        self.assertEqual(error.exception.status_code, 409)

        self.mapping_done.set()
        self.wait_for_state("1", "done")
        self.assertEqual(self.stages[:3], ["mapping", "attach_poses", "reconstruct"])
        self.controller.ingest_frame("online/test", "tracking", 7, 124, encoded.tobytes())
        for folder in ("input/camera/tracking", "input/detector"):
            (session / folder).mkdir(parents=True, exist_ok=True)
            (session / folder / "finished").touch()
        poses = session / "tracking/tracking/poses"
        poses.mkdir(parents=True)
        (poses / "previous.npz").touch()

        result = server.cloud_start_phase2(server.Phase2Request(session="online/test"))
        self.assertEqual(result["next_index"], 8)
        self.assertEqual(self.controller.scene.earlier_poses, {"previous.npz"})
        self.assertFalse((session / "input/camera/tracking/finished").exists())
        self.assertFalse((session / "input/detector/finished").exists())
        server.cloud_stop_phase2()
        self.assertTrue((session / "input/camera/tracking/finished").is_file())
        self.assertTrue((session / "input/detector/finished").is_file())
        self.tracking_done.set()
        self.wait_for_state("2", "done")

    def test_phase2_rejects_missing_map_and_failed_phase1(self):
        with self.assertRaises(HTTPException) as error:
            server.cloud_start_phase2(server.Phase2Request(session="missing"))
        self.assertEqual(error.exception.status_code, 409)
        self.assertIn("No map", error.exception.detail)
        self.assertIsNone(self.controller.session)

        self.fail_mapping = True
        server.cloud_start_phase1(server.SessionRequest(session="failed"))
        server.cloud_stop_phase1()
        self.mapping_done.set()
        self.wait_for_state("1", "failed")
        with self.assertRaises(HTTPException) as error:
            server.cloud_start_phase2(server.Phase2Request(session="failed"))
        self.assertIn("Phase 1 failed", error.exception.detail)
        self.assertNotIn("attach_poses", self.stages)

    def test_existing_phase1_session_is_not_overwritten(self):
        (Path(self.temp.name) / "existing").mkdir()
        with self.assertRaises(HTTPException) as error:
            server.cloud_start_phase1(server.SessionRequest(session="existing"))
        self.assertEqual(error.exception.status_code, 409)

    def test_record_again_removes_only_active_web_session(self):
        name = "online/web/" + "a" * 32
        self.controller.start_cloud_phase1(name)
        self.controller.stop_cloud_phase1()
        session = Path(self.temp.name) / name
        unrelated = Path(self.temp.name) / "online/other"
        unrelated.mkdir(parents=True)
        worker = threading.Thread(target=self.controller.discard_web_session, args=(name,))
        worker.start()
        self.wait_for_state("1", "aborted")
        self.mapping_done.set()
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertFalse(session.exists())
        self.assertTrue(unrelated.is_dir())
        self.assertNotIn("reconstruct", self.stages)
        with self.assertRaises(ValueError):
            self.controller.discard_web_session("online/other")

    def test_ingested_camera_frame_replaces_cloud_preview(self):
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        frame[:, :, 1] = 200
        ok, encoded = cv2.imencode(".png", frame)
        self.assertTrue(ok)
        self.controller.ingest_frame(
            "preview", "mapping", 1, 123.0, encoded.tobytes()
        )
        preview = self.controller.preview_jpeg("camera")
        self.assertTrue(preview.startswith(b"\xff\xd8"))
        decoded = cv2.imdecode(np.frombuffer(preview, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, frame.shape)
        self.assertGreater(decoded[0, 0, 1], 150)

        self.controller.ingest_frame(
            "preview", "us", 1, 124.0, encoded.tobytes()
        )
        self.assertIsNotNone(self.controller.preview_jpeg("us"))

    def test_phase2_missing_map_returns_http_conflict(self):
        async def request():
            messages = []
            body = json.dumps({"session": "missing"}).encode()
            received = False

            async def receive():
                nonlocal received
                if received:
                    return {"type": "http.disconnect"}
                received = True
                return {"type": "http.request", "body": body, "more_body": False}

            async def send(message):
                messages.append(message)

            scope = {
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "method": "POST", "scheme": "http", "path": "/api/cloud/phase2/start",
                "raw_path": b"/api/cloud/phase2/start", "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "server": ("localhost", 5050), "client": ("localhost", 1234),
                "root_path": "",
            }
            await server.app(scope, receive, send)
            return messages

        messages = asyncio.run(request())
        self.assertEqual(messages[0]["status"], 409)
        self.assertIn(b"No map of phase 1", messages[1]["body"])


class EdgePhaseTests(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict("os.environ", {"ULTRACLEAR_EDGE_TOKEN": "test-token"})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    @patch.object(edge_client.time, "sleep")
    @patch.object(edge_client.requests, "get")
    def test_waits_until_cloud_finishes(self, get, sleep):
        client = edge_client.EdgeClient("https://cloud", "online/test")
        responses = []
        for phase in ("processing", "done"):
            response = Mock()
            response.json.return_value = {
                "session_name": "online/test", "session": "/data/online/test",
                "phases": {"1": phase},
            }
            responses.append(response)
        get.side_effect = responses
        client.wait_for_phase1()
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(2)

    @patch.object(edge_client.requests, "get")
    def test_wait_reports_phase_failure(self, get):
        response = get.return_value
        response.json.return_value = {
            "session_name": "online/test", "session": "/data/online/test",
            "phases": {"1": "failed"},
        }
        client = edge_client.EdgeClient("https://cloud", "online/test")
        with self.assertRaisesRegex(RuntimeError, "Phase 1 is failed"):
            client.wait_for_phase1()

    @patch.object(edge_client.requests, "post")
    def test_publisher_stops_with_recording_and_resumes_at_cloud_index(self, post):
        client = edge_client.EdgeClient("https://cloud", "online/test")
        stream = Mock(recording=False)
        publish = client._make_publisher("tracking", stream, next_index=8)
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        publish(frame, 1)
        post.assert_not_called()
        stream.recording = True
        publish(frame, 2)
        self.assertEqual(post.call_args.kwargs["data"]["index"], 8)
        stream.recording = False
        publish(frame, 3)
        self.assertEqual(post.call_count, 1)

    @patch.object(edge_client.requests, "post")
    def test_phase1_stop_waits_for_inflight_upload(self, post):
        client = edge_client.EdgeClient("https://cloud", "online/test")
        started = threading.Event()
        release = threading.Event()
        stopped = threading.Event()

        class Stream:
            recording = True
            error = None

            def stop_recording(self):
                self.recording = False

            def disconnect(self):
                pass

        client.camera = Stream()
        client.us = Stream()
        publish = client._make_publisher("mapping", client.camera)
        client._make_publisher("us", client.us)

        def send(url, **kwargs):
            if url.endswith("/api/ingest/frame"):
                started.set()
                if not release.wait(5):
                    raise RuntimeError("Upload was not released")
            return Mock(ok=True, json=Mock(return_value={"ok": True}))

        post.side_effect = send
        upload = threading.Thread(target=publish, args=(np.zeros((2, 2, 3), dtype=np.uint8), 1))
        stop = threading.Thread(target=lambda: (client.stop_phase1(), stopped.set()))
        upload.start()
        try:
            self.assertTrue(started.wait(5))
            stop.start()
            self.assertFalse(stopped.wait(0.1))
            release.set()
            self.assertTrue(stopped.wait(5))
            self.assertTrue(post.call_args.args[0].endswith("/api/cloud/phase1/stop"))
        finally:
            release.set()
            upload.join()
            if stop.ident is not None:
                stop.join()


if __name__ == "__main__":
    unittest.main()
