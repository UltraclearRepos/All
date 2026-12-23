import base64
import hashlib
import hmac
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import server
from recording_control import RecordingControl


class TurnTests(unittest.TestCase):
    def test_credentials_are_scoped_to_active_owner_and_edge_offer(self):
        with tempfile.TemporaryDirectory() as directory:
            secret = b"a" * 64
            path = Path(directory) / "secret"
            path.write_bytes(secret)
            control = RecordingControl()
            control.poll()
            control.submit("alice", "start")
            control.complete(control.poll()["id"], None)
            with patch.dict(os.environ, {"ULTRACLEAR_TURN_URL": "turn:192.0.2.1:3478",
                                        "ULTRACLEAR_TURN_SECRET_FILE": str(path),
                                        "ULTRACLEAR_EDGE_TOKEN": "test-token"}, clear=True), \
                 patch.object(server, "controller", Mock()), \
                 patch.object(server, "recording_control", control), \
                 patch.object(server, "verify_user", side_effect=lambda auth: auth.removeprefix("Bearer ")):
                http = TestClient(server.app, base_url="https://testserver")
                alice = {"Authorization": "Bearer alice"}
                bob = {"Authorization": "Bearer bob"}
                edge = {"X-Edge-Token": "test-token"}
                url = "/api/recording/webrtc/config"
                self.assertEqual(http.get(url, params={"session": control.session}, headers=bob).status_code, 409)
                self.assertEqual(http.get(url, params={"session": "old"}, headers=alice).status_code, 409)
                config = http.get(url, params={"session": control.session}, headers=alice)
                self.assertEqual(config.status_code, 200)
                turn = config.json()["iceServers"][0]
                self.assertEqual(turn["urls"], ["turn:192.0.2.1:3478?transport=udp",
                                                "turn:192.0.2.1:3478?transport=tcp"])
                expected = base64.b64encode(hmac.new(secret, turn["username"].encode(), hashlib.sha1).digest()).decode()
                self.assertEqual(turn["credential"], expected)
                control.create_webrtc_offer("alice", control.session, "offer")
                offer = http.get("/api/edge/webrtc", headers=edge).json()["offer"]
                self.assertEqual(offer["ice_servers"][0]["urls"], turn["urls"])
                self.assertNotEqual(offer["ice_servers"][0]["username"], turn["username"])
                path.unlink()
                self.assertEqual(http.get(url, params={"session": control.session}, headers=alice).status_code, 503)


if __name__ == "__main__":
    unittest.main()
