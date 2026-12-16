"""Settings of the live session tool (server, streams). The devices (camera, US DLL, detector
port, default window) come from All/settings.py."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))  # All/settings.py: the settings changed between sessions
import settings  # noqa: E402

# Camera (OpenCV)
CAMERA_NAME = settings.CAMERA_NAME
CAMERA_BACKEND = settings.CAMERA_BACKEND
CAMERA_WIDTH = settings.CAMERA_WIDTH
CAMERA_HEIGHT = settings.CAMERA_HEIGHT
CAMERA_FPS = settings.CAMERA_FPS
CAMERA_FOURCC = settings.CAMERA_FOURCC
CAMERA_FOCUS = settings.CAMERA_FOCUS

# Ultrasound (Telemed usgfw2 wrapper)
USG_DLL_PATH = settings.USG_DLL_PATH
USG_POLL_S = 0.03          # pause between two frames read from the DLL (as in uclr_acquisition)

# Gamma detector (Teensy, uclr_acquisition setup.json "detector_port"). Needs pyserial.
DETECTOR_PORT = settings.DETECTOR_PORT
DETECTOR_BAUDRATE = 115200
DETECTOR_WINDOW_S = settings.DETECTOR_WINDOW_S  # default window: while measuring (phase 2), one measurement per window
TRACKING_FRESH_S = 2.0     # phase 2: tracking is OK (Measure enabled) while its newest pose is at most this old

# Server.
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5050
DEFAULT_SESSION = "online/session_1"  # session folder in All/data proposed in the UI (created when used)

# 3D view: each US surface is decimated (vtk) to at most this many faces for the browser.
VIEW_MAX_FACES = 150000
