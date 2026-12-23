import asyncio
import os
import threading
import unittest

import numpy as np
from aiortc import RTCConfiguration, RTCIceGatherer, RTCIceServer, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame

from edge_webrtc import EdgeWebRTC
from turn_credentials import ice_servers


@unittest.skipUnless(os.environ.get("ULTRACLEAR_TEST_TURN_ALLOCATION"), "requires configured TURN server")
class TurnAllocationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_server_issues_relay_candidate(self):
        servers = [RTCIceServer(**item) for item in ice_servers()]
        gatherer = RTCIceGatherer(iceServers=servers)
        await gatherer.gather()
        self.assertTrue(any(candidate.type == "relay" for candidate in gatherer.getLocalCandidates()))


@unittest.skipUnless(os.environ.get("ULTRACLEAR_TEST_TURN"), "requires isolated test TURN server")
class TurnMediaTests(unittest.IsolatedAsyncioTestCase):
    async def test_edge_camera_and_ultrasound_over_relay(self):
        class Stream:
            running = True
            recording = True
            error = None
            lock = threading.Lock()

            def __init__(self, name, frame):
                self.name = name
                self.latest_frame = frame

        class Client:
            camera = Stream("camera", np.full((48, 64, 3), 180, dtype=np.uint8))
            us = Stream("ultrasound", np.full((32, 40), 90, dtype=np.uint8))

        ice = ice_servers()
        browser = RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(**item) for item in ice]))
        worker = EdgeWebRTC(Client(), fps=15)
        edge = None
        tracks = []
        ready = asyncio.get_running_loop().create_future()

        @browser.on("track")
        def on_track(track):
            tracks.append(track)
            if len(tracks) == 2:
                ready.set_result(tracks)

        def relay_only(sdp):
            lines = sdp.splitlines()
            self.assertTrue(any(line.startswith("a=candidate:") and " typ relay " in line for line in lines))
            return "\r\n".join(line for line in lines if not line.startswith("a=candidate:")
                               or " typ relay " in line) + "\r\n"

        try:
            async with asyncio.timeout(30):
                browser.addTransceiver("video", direction="recvonly")
                browser.addTransceiver("video", direction="recvonly")
                await browser.setLocalDescription(await browser.createOffer())
                edge, answer = await worker._answer({"sdp": relay_only(browser.localDescription.sdp),
                                                     "ice_servers": ice})
                await browser.setRemoteDescription(RTCSessionDescription(sdp=relay_only(answer), type="answer"))
                camera, ultrasound = await ready
                frame = await camera.recv()
                us_frame = await ultrasound.recv()
                self.assertEqual((frame.width, frame.height), (64, 48))
                self.assertEqual((us_frame.width, us_frame.height), (40, 32))
        finally:
            await browser.close()
            if edge:
                await edge.close()

    async def test_video_through_relay_only(self):
        class Track(VideoStreamTrack):
            async def recv(self):
                pts, time_base = await self.next_timestamp()
                frame = VideoFrame.from_ndarray(np.full((48, 64, 3), 180, dtype=np.uint8), format="bgr24")
                frame.pts, frame.time_base = pts, time_base
                return frame

        servers = [
            RTCIceServer(urls=item["urls"], username=item["username"], credential=item["credential"])
            for item in ice_servers()
        ]
        browser = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        edge = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        ready = asyncio.get_running_loop().create_future()

        @browser.on("track")
        def on_track(track):
            ready.set_result(track)

        def relay_only(sdp):
            lines = sdp.splitlines()
            candidates = [line for line in lines if line.startswith("a=candidate:") and " typ relay " in line]
            self.assertTrue(candidates, "TURN server did not provide a relay candidate")
            return "\r\n".join(line for line in lines if not line.startswith("a=candidate:")
                               or " typ relay " in line) + "\r\n"

        try:
            async with asyncio.timeout(30):
                browser.addTransceiver("video", direction="recvonly")
                await browser.setLocalDescription(await browser.createOffer())
                await edge.setRemoteDescription(RTCSessionDescription(
                    sdp=relay_only(browser.localDescription.sdp), type="offer"))
                edge.addTrack(Track())
                await edge.setLocalDescription(await edge.createAnswer())
                await browser.setRemoteDescription(RTCSessionDescription(
                    sdp=relay_only(edge.localDescription.sdp), type="answer"))
                track = await ready
                frame = await track.recv()
                self.assertEqual((frame.width, frame.height), (64, 48))
                self.assertGreater(float(frame.to_ndarray(format="bgr24").mean()), 150)
        finally:
            await browser.close()
            await edge.close()
