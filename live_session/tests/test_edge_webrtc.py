import asyncio
import threading
import unittest
from unittest.mock import patch

import numpy as np
import requests
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from edge_webrtc import EdgeWebRTC
from recording_control import RecordingControl


class EdgeWebRTCTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_peers_retry_answer_and_replace_recording_session(self):
        control = RecordingControl()
        control.poll()
        control.submit("alice", "start")
        command = control.poll()
        control.complete(command["id"], None)

        class Stream:
            running = True
            recording = True
            error = None
            lock = threading.Lock()
            latest_frame = np.full((48, 64, 3), 180, dtype=np.uint8)
            name = "camera"

        class UltrasoundStream:
            running = True
            recording = True
            error = None
            lock = threading.Lock()
            latest_frame = np.full((32, 40), 90, dtype=np.uint8)
            name = "ultrasound"

        class Client:
            server_url = "https://cloud.example"
            camera = Stream()
            us = UltrasoundStream()

            def _headers(self):
                return {"X-Edge-Token": "test"}

        class Response:
            def __init__(self, value):
                self.value = value

            def raise_for_status(self):
                pass

            def json(self):
                return self.value

        attempts = []

        def get(url, headers, timeout):
            return Response(control.poll_webrtc())

        def post(url, headers, timeout, json):
            attempts.append(json.copy())
            if len(attempts) == 1:
                raise requests.ConnectionError("simulated temporary failure")
            control.complete_webrtc_offer(json["id"], json["session"], json.get("sdp"), json.get("error"))
            return Response({"ok": True})

        worker = EdgeWebRTC(Client(), fps=15)
        browsers = []

        async def receive_frame():
            browser = RTCPeerConnection(RTCConfiguration(iceServers=[]))
            browsers.append(browser)
            tracks_ready = asyncio.get_running_loop().create_future()
            tracks = []

            @browser.on("track")
            def on_track(track):
                tracks.append(track)
                if len(tracks) == 2:
                    tracks_ready.set_result(tracks)

            browser.addTransceiver("video", direction="recvonly")
            browser.addTransceiver("video", direction="recvonly")
            await browser.setLocalDescription(await browser.createOffer())
            session = control.session
            offer_id = control.create_webrtc_offer("alice", session, browser.localDescription.sdp)
            async with asyncio.timeout(15):
                while True:
                    result = control.webrtc_result("alice", session, offer_id)
                    if result["status"] == "answered":
                        break
                    self.assertEqual(result["status"], "pending")
                    await asyncio.sleep(0.05)
                await browser.setRemoteDescription(RTCSessionDescription(sdp=result["sdp"], type="answer"))
                camera, ultrasound = await tracks_ready
                return await camera.recv(), await ultrasound.recv()

        try:
            with patch("edge_webrtc.requests.get", side_effect=get), \
                 patch("edge_webrtc.requests.post", side_effect=post):
                worker.start()
                frame, us_frame = await receive_frame()
                self.assertEqual((frame.width, frame.height), (64, 48))
                self.assertGreater(float(frame.to_ndarray(format="bgr24").mean()), 150)
                self.assertEqual((us_frame.width, us_frame.height), (40, 32))
                self.assertAlmostEqual(float(us_frame.to_ndarray(format="gray").mean()), 90, delta=10)
                self.assertGreaterEqual(len(attempts), 2)
                self.assertEqual(attempts[0], attempts[1])

                control.submit("alice", "stop")
                control.complete(control.poll()["id"], None)
                previous_session = control.session
                control.submit("alice", "start")
                control.complete(control.poll()["id"], None)
                self.assertNotEqual(control.session, previous_session)
                with Client.camera.lock:
                    Client.camera.latest_frame = np.full((48, 64, 3), 30, dtype=np.uint8)
                frame, us_frame = await receive_frame()
                self.assertLess(float(frame.to_ndarray(format="bgr24").mean()), 60)
                self.assertAlmostEqual(float(us_frame.to_ndarray(format="gray").mean()), 90, delta=10)

                control.submit("alice", "stop")
                await asyncio.to_thread(worker.stop)
        finally:
            if worker.thread.is_alive():
                await asyncio.to_thread(worker.stop)
            for browser in browsers:
                await browser.close()


if __name__ == "__main__":
    unittest.main()
