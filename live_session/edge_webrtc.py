"""Publish the recording camera and ultrasound directly to the browser over WebRTC."""

import asyncio
import threading
import time
from fractions import Fraction

import requests
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.exceptions import InternalError, InvalidAccessError, InvalidStateError, OperationError
from aiortc.mediastreams import MediaStreamError
from av import VideoFrame


class CameraVideoTrack(VideoStreamTrack):
    def __init__(self, stream, fps):
        super().__init__()
        self.stream = stream
        self.interval = 1.0 / fps
        self.next_frame = 0.0
        self.origin = None

    async def recv(self):
        while True:
            await asyncio.sleep(max(0.01, self.next_frame - time.monotonic()))
            if not self.stream.running or not self.stream.recording or self.stream.error:
                raise MediaStreamError
            with self.stream.lock:
                frame = self.stream.latest_frame
                frame = frame.copy() if frame is not None else None
            if frame is not None:
                break

        now = time.monotonic()
        if self.origin is None:
            self.origin = now
        self.next_frame = now + self.interval
        video = VideoFrame.from_ndarray(frame, format="gray" if frame.ndim == 2 else "bgr24")
        video.pts = int((now - self.origin) * 90000)
        video.time_base = Fraction(1, 90000)
        return video


class EdgeWebRTC:
    def __init__(self, client, fps):
        self.client = client
        self.fps = fps
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="webrtc-signaling", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopping.set()
        self.thread.join(timeout=25)
        if self.thread.is_alive():
            raise RuntimeError("WebRTC signaling thread did not stop")

    def _run(self):
        asyncio.run(self._poll())

    async def _request(self, method, path, **kwargs):
        response = await asyncio.to_thread(
            method, f"{self.client.server_url}{path}", headers=self.client._headers(), timeout=5, **kwargs,
        )
        response.raise_for_status()
        return response.json()

    async def _answer(self, offer):
        for stream in (self.client.camera, self.client.us):
            if not stream.running or not stream.recording or stream.error:
                raise RuntimeError(f"The edge {stream.name} is not recording")
        servers = [
            RTCIceServer(urls=item["urls"], username=item["username"], credential=item["credential"])
            for item in offer.get("ice_servers", [])
        ]
        peer = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        completed = False
        try:
            await peer.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type="offer"))
            peer.addTrack(CameraVideoTrack(self.client.camera, self.fps))
            peer.addTrack(CameraVideoTrack(self.client.us, self.fps))
            await peer.setLocalDescription(await peer.createAnswer())
            completed = True
            return peer, peer.localDescription.sdp
        finally:
            if not completed:
                await peer.close()

    async def _poll(self):
        peer = None
        peer_session = None
        pending = None
        try:
            while not self.stopping.is_set():
                try:
                    state = await self._request(requests.get, "/api/edge/webrtc")
                    if peer and (state["state"] != "recording" or state["session"] != peer_session
                                 or peer.connectionState in ("failed", "closed")):
                        await peer.close()
                        peer = None
                        peer_session = None
                        pending = None

                    offer = state["offer"]
                    if offer and (pending is None or pending["id"] != offer["id"]):
                        if peer:
                            await peer.close()
                            peer = None
                        peer_session = offer["session"]
                        pending = {"id": offer["id"], "session": offer["session"]}
                        try:
                            peer, answer = await asyncio.wait_for(self._answer(offer), timeout=15)
                            pending["sdp"] = answer
                        except (asyncio.TimeoutError, ValueError, TypeError, RuntimeError, OSError, AssertionError,
                                IndexError, KeyError, InternalError, InvalidAccessError, InvalidStateError,
                                OperationError) as exc:
                            pending["error"] = f"WebRTC negotiation failed: {type(exc).__name__}: {exc}"
                            print(f"[edge] {pending['error']}")
                    if offer and pending:
                        await self._request(requests.post, "/api/edge/webrtc/answer", json=pending)
                        pending = None
                except (requests.RequestException, RuntimeError) as exc:
                    print(f"[edge] WebRTC signaling failed: {exc}")
                await asyncio.sleep(0.5)
        finally:
            if peer:
                await peer.close()
