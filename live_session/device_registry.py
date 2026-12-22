"""Pair authenticated edge devices with recording owners."""

import secrets
import threading
import time
import uuid

from controller import Controller
from recording_control import RecordingControl


PAIRING_TTL_S = 300
PRESENCE_TTL_S = 15
ATTEMPT_WINDOW_S = 60
MAX_USER_ATTEMPTS = 10
MAX_TOTAL_ATTEMPTS = 100


class Device:
    def __init__(self):
        self.control = RecordingControl()
        self.controller = Controller()
        self.code = None
        self.code_expires = 0
        self.session_id = None


class DeviceRegistry:
    def __init__(self):
        self.lock = threading.RLock()
        self.devices = {}
        self.attempts = []
        self.retired_controllers = []
        self.used_codes = {}

    def edge(self, device_id):
        with self.lock:
            if device_id not in self.devices:
                self.devices[device_id] = Device()
            return self.devices[device_id]

    def pairing_code(self, device_id):
        with self.lock:
            device = self.edge(device_id)
            now = time.monotonic()
            if device.control.owner is not None:
                return None
            if device.code is None or device.code_expires <= now:
                self.used_codes = {code: expiry for code, expiry in self.used_codes.items() if expiry > now}
                used = {item.code for item in self.devices.values() if item.code_expires > now}
                used.update(self.used_codes)
                code = f"{secrets.randbelow(100000000):08d}"
                while code in used:
                    code = f"{secrets.randbelow(100000000):08d}"
                device.code = code
                device.code_expires = now + PAIRING_TTL_S
            return device.code

    def claim(self, owner, code):
        with self.lock:
            now = time.monotonic()
            self.attempts = [(at, user) for at, user in self.attempts if now - at < ATTEMPT_WINDOW_S]
            if (len(self.attempts) >= MAX_TOTAL_ATTEMPTS
                    or sum(user == owner for _, user in self.attempts) >= MAX_USER_ATTEMPTS):
                raise RuntimeError("Too many pairing attempts; try again later")
            if any(device.control.owner == owner for device in self.devices.values()):
                raise RuntimeError("You already have a paired device")
            for device in self.devices.values():
                control = device.control
                if (device.code is not None and device.code_expires > now
                        and control.owner is None and control.last_seen is not None
                        and now - control.last_seen <= PRESENCE_TTL_S
                        and secrets.compare_digest(device.code, code)):
                    with control.lock:
                        control.owner = owner
                    device.session_id = uuid.uuid4().hex
                    control.session_root = f"online/web/{device.session_id}/phase1"
                    self.used_codes[device.code] = device.code_expires
                    device.code = None
                    device.code_expires = 0
                    return device
            self.attempts.append((now, owner))
            raise RuntimeError("Invalid or expired pairing code")

    def owner_device(self, owner):
        with self.lock:
            return next((device for device in self.devices.values() if device.control.owner == owner), None)

    def release(self, owner):
        with self.lock:
            device = self.owner_device(owner)
            if device is None:
                return
            with device.control.lock:
                with device.controller.lock:
                    if (device.control.command is not None
                            or device.control.state in ("starting", "recording", "stopping")
                            or "recording" in device.controller.phases.values()):
                        raise RuntimeError("Stop recording before ending the session")
                self.retired_controllers = [
                    item for item in self.retired_controllers
                    if item._busy() or "processing" in item.phases.values()
                ]
                self.retired_controllers.append(device.controller)
                device.control = RecordingControl()
                device.controller = Controller()
                device.session_id = None

    def shutdown(self):
        with self.lock:
            controllers = [device.controller for device in self.devices.values()] + self.retired_controllers
        for item in controllers:
            item.shutdown()
