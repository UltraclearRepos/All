"""Authenticated remote control of one edge recording at a time."""

import threading
import time
import uuid
import secrets

WEBRTC_OFFER_TTL_S = 60


class RecordingControl:
    def __init__(self):
        self.lock = threading.RLock()
        self.last_seen = None
        self.command = None
        self.accepted = False
        self.owner = None
        self.session = None
        self.state = "idle"
        self.error = None
        self.tickets = {}
        self.webrtc_offer = None
        self.session_root = None

    def issue_ticket(self, owner):
        with self.lock:
            now = time.monotonic()
            self.tickets = {key: value for key, value in self.tickets.items() if value[1] > now}
            ticket = secrets.token_urlsafe(32)
            self.tickets[ticket] = (owner, now + 300)
            return ticket

    def ticket_owner(self, ticket):
        with self.lock:
            item = self.tickets.get(ticket)
            if not item or item[1] <= time.monotonic():
                raise ValueError("Media access expired; please log in again")
            return item[0]

    def submit(self, owner, action):
        with self.lock:
            if self.owner is not None and self.owner != owner:
                raise RuntimeError("Another user owns the current recording")
            if self.last_seen is None or time.monotonic() - self.last_seen > 15:
                raise RuntimeError("Edge client is not connected")
            if self.command is not None:
                raise RuntimeError("An edge command is still running")
            if action == "start" and self.state not in ("idle", "preview", "done", "failed"):
                raise RuntimeError(f"Cannot start while recording is {self.state}")
            if action == "stop" and self.state != "recording":
                raise RuntimeError("Phase 1 is not recording")
            self.webrtc_offer = None
            previous = self.session if action == "start" else None
            if action == "start":
                self.owner = owner
                self.session = f"{self.session_root or 'online/web'}/{uuid.uuid4().hex}"
                self.state = "starting"
            else:
                self.state = "stopping"
            self.error = None
            self.command = {
                "id": uuid.uuid4().hex,
                "action": action,
                "session": self.session,
                "previous_session": previous,
                "prepared": False,
            }
            self.accepted = False
            return self.snapshot(owner)

    def poll(self):
        with self.lock:
            self.last_seen = time.monotonic()
            return dict(self.command) if self.command and not self.accepted else None

    def accept(self, command_id):
        with self.lock:
            if self.command is None or self.command["id"] != command_id:
                raise ValueError("Unknown or already completed command")
            if self.accepted:
                return None
            self.accepted = True
            return dict(self.command)

    def complete(self, command_id, error):
        with self.lock:
            if self.command is None or self.command["id"] != command_id:
                raise ValueError("Unknown or already completed command")
            command = self.command
            action = command["action"]
            self.command = None
            if error:
                if action == "start" and not command["prepared"]:
                    self.session = command["previous_session"]
                self.state = "failed"
                self.error = error
                self.webrtc_offer = None
            else:
                self.state = "recording" if action == "start" else "preview"

    def _check_webrtc_session(self, owner, session):
        if self.owner != owner:
            raise RuntimeError("Another user owns the current recording")
        if self.state != "recording" or self.session != session:
            raise RuntimeError("Recording session is not active")

    def create_webrtc_offer(self, owner, session, sdp):
        with self.lock:
            self._check_webrtc_session(owner, session)
            offer_id = uuid.uuid4().hex
            self.webrtc_offer = {
                "id": offer_id, "session": session, "sdp": sdp,
                "created": time.monotonic(), "answer": None, "error": None,
            }
            return offer_id

    def poll_webrtc(self):
        with self.lock:
            self.last_seen = time.monotonic()
            offer = self.webrtc_offer
            pending = (
                self.state == "recording" and offer is not None
                and time.monotonic() - offer["created"] <= WEBRTC_OFFER_TTL_S
                and offer["answer"] is None and offer["error"] is None
            )
            return {
                "state": self.state,
                "session": self.session,
                "offer": {key: offer[key] for key in ("id", "session", "sdp")} if pending else None,
            }

    def complete_webrtc_offer(self, offer_id, session, sdp, error):
        with self.lock:
            offer = self.webrtc_offer
            if (self.state != "recording" or not offer or offer["id"] != offer_id
                    or offer["session"] != session or self.session != session
                    or time.monotonic() - offer["created"] > WEBRTC_OFFER_TTL_S):
                raise RuntimeError("WebRTC offer is no longer active")
            if bool(sdp) == bool(error):
                raise ValueError("Provide either an answer or an error")
            if offer["answer"] is not None or offer["error"] is not None:
                if offer["answer"] == sdp and offer["error"] == error:
                    return
                raise RuntimeError("WebRTC offer has already been answered")
            offer["answer"] = sdp
            offer["error"] = error

    def webrtc_result(self, owner, session, offer_id):
        with self.lock:
            self._check_webrtc_session(owner, session)
            offer = self.webrtc_offer
            if not offer or offer["id"] != offer_id:
                raise RuntimeError("WebRTC offer is no longer active")
            if time.monotonic() - offer["created"] > WEBRTC_OFFER_TTL_S:
                return {"status": "expired"}
            if offer["error"] is not None:
                return {"status": "failed", "error": offer["error"]}
            if offer["answer"] is not None:
                return {"status": "answered", "sdp": offer["answer"]}
            return {"status": "pending"}

    def snapshot(self, owner):
        with self.lock:
            if self.owner is not None and self.owner != owner:
                raise RuntimeError("Another user owns the current recording")
            return {
                "state": self.state,
                "session": self.session,
                "error": self.error,
                "edge_connected": self.last_seen is not None and time.monotonic() - self.last_seen <= 15,
            }
