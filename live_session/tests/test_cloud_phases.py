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
from streams import FrameStream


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
        tracking_frames = session / "input/camera/tracking/frames"
        tracking_frames.mkdir(parents=True)
        (tracking_frames / "000007.png").write_bytes(encoded.tobytes())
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

    def test_record_again_rejects_symlinked_phase_directory(self):
        root = Path(self.temp.name) / "online/web"
        intended = root / ("a" * 32)
        actual = root / ("b" * 32) / "phase1"
        intended.mkdir(parents=True)
        actual.mkdir(parents=True)
        (intended / "phase1").symlink_to(actual, target_is_directory=True)
        attempt = "c" * 32
        self.controller.session = actual / attempt
        with self.assertRaisesRegex(ValueError, "designated directory"):
            self.controller.discard_web_session(f"online/web/{'a' * 32}/phase1/{attempt}")

    def test_ingested_camera_frame_replaces_cloud_preview(self):
        self.controller.start_cloud_phase1("preview")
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

    def test_ingestion_rejects_other_or_finished_sessions(self):
        self.controller.start_cloud_phase1("online/current")
        ok, encoded = cv2.imencode(".png", np.zeros((2, 2, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with self.assertRaisesRegex(RuntimeError, "active cloud session"):
            self.controller.ingest_frame("online/old", "mapping", 1, 1, encoded.tobytes())
        self.assertFalse((Path(self.temp.name) / "online/old").exists())
        self.controller.ingest_frame("online/current", "mapping", 1, 1, encoded.tobytes())
        self.controller.stop_cloud_phase1()
        with self.assertRaisesRegex(RuntimeError, "not recording"):
            self.controller.ingest_frame("online/current", "mapping", 2, 2, encoded.tobytes())
        self.assertFalse((Path(self.temp.name) / "online/current/input/camera/mapping/frames/000002.png").exists())

    def test_old_phase_worker_does_not_report_new_session_state(self):
        tasks = []

        class DeferredThread:
            def __init__(self, target, daemon):
                tasks.append(target)

            def start(self):
                pass

        job = Mock()
        job.wait.return_value = False
        self.controller.jobs = [job]
        self.controller.session = Path(self.temp.name) / "old"
        self.controller.phases["1"] = "processing"
        self.controller.say = Mock()
        with patch.object(controller_module.threading, "Thread", DeferredThread):
            self.controller._finish_in_background("1", [])
        self.controller.session = Path(self.temp.name) / "new"
        self.controller.phases["1"] = "recording"
        tasks[0]()
        self.controller.say.assert_not_called()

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

    @patch.object(edge_client.requests, "Session")
    def test_capture_continues_while_upload_blocks_and_stop_drains_frames(self, session_class):
        client = edge_client.EdgeClient("https://cloud", "online/test")
        started = threading.Event()
        release = threading.Event()
        stopped = threading.Event()
        errors = []
        uploads = []
        transport = session_class.return_value.__enter__.return_value

        def send(url, **kwargs):
            uploads.append(kwargs["data"].copy())
            if len(uploads) == 1:
                started.set()
                if not release.wait(5):
                    raise RuntimeError("Upload was not released")
            return Mock()

        transport.post.side_effect = send
        client._post = Mock(return_value={"ok": True})
        client._spool = tempfile.TemporaryDirectory()
        self.addCleanup(client._spool.cleanup)
        client.camera = FrameStream()
        client.us = FrameStream()
        client.camera.disconnect = Mock()
        client.us.disconnect = Mock()
        client._start_frame_upload("mapping", client.camera, next_index=8)
        client._start_frame_upload("us", client.us)

        def stop():
            try:
                client.stop_phase1()
            except Exception as exc:
                errors.append(exc)
            finally:
                stopped.set()

        worker = threading.Thread(target=stop)
        try:
            frame = np.zeros((2, 2, 3), dtype=np.uint8)
            client.camera._publish(frame, 1)
            self.assertTrue(started.wait(5))
            client.camera._publish(frame, 2)
            client.camera._publish(frame, 3)
            client.session_name = "online/new-session"
            worker.start()
            self.assertFalse(stopped.wait(0.1))
            release.set()
            self.assertTrue(stopped.wait(5))
            self.assertFalse(errors)
            self.assertEqual([item["index"] for item in uploads], [8, 9, 10])
            self.assertTrue(all(item["session"] == "online/test" for item in uploads))
            client._post.assert_called_once_with("/api/cloud/phase1/stop")
        finally:
            release.set()
            if worker.ident is not None:
                worker.join()

    @patch.object(edge_client.requests, "Session")
    def test_phase1_stop_reports_frame_upload_failure(self, session_class):
        client = edge_client.EdgeClient("https://cloud", "online/test")
        transport = session_class.return_value.__enter__.return_value
        transport.post.side_effect = edge_client.requests.ConnectionError("upload failed")
        client._post = Mock(return_value={"ok": True})
        client._spool = tempfile.TemporaryDirectory()
        self.addCleanup(client._spool.cleanup)
        client.camera = FrameStream()
        client.us = FrameStream()
        client.camera.disconnect = Mock()
        client.us.disconnect = Mock()
        client._start_frame_upload("mapping", client.camera)
        client._start_frame_upload("us", client.us)
        client.camera._publish(np.zeros((2, 2, 3), dtype=np.uint8), 1)
        with self.assertRaisesRegex(RuntimeError, "upload failed"):
            client.stop_phase1()
        client._post.assert_called_once_with("/api/cloud/phase1/stop")

    @patch.object(edge_client.requests, "Session")
    def test_phase1_stop_reports_local_frame_write_failure(self, session_class):
        client = edge_client.EdgeClient("https://cloud", "online/test")
        client._post = Mock(return_value={"ok": True})
        client._spool = tempfile.TemporaryDirectory()
        self.addCleanup(client._spool.cleanup)
        client.camera = FrameStream()
        client.us = FrameStream()
        client.camera.disconnect = Mock()
        client.us.disconnect = Mock()
        client._start_frame_upload("mapping", client.camera)
        client._start_frame_upload("us", client.us)
        with patch("streams.FrameWriter.write", side_effect=OSError("disk full")):
            client.camera._publish(np.zeros((2, 2, 3), dtype=np.uint8), 1)
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                client.stop_phase1()
        client._post.assert_called_once_with("/api/cloud/phase1/stop")

    def test_disconnect_waits_for_old_capture_thread(self):
        entered = threading.Event()
        release = threading.Event()

        class CaptureStream(FrameStream):
            def _open(self):
                pass

            def _close(self):
                pass

            def _capture_loop(self):
                entered.set()
                release.wait(5)

        stream = CaptureStream()
        stream.connect()
        self.assertTrue(entered.wait(5))
        worker = threading.Thread(target=stream.disconnect)
        worker.start()
        try:
            worker.join(0.1)
            self.assertTrue(worker.is_alive())
        finally:
            release.set()
            worker.join(5)
        self.assertFalse(worker.is_alive())


if __name__ == "__main__":
    unittest.main()
