"""Settings of the live session tool (server, streams). The devices (camera, US DLL) come from
All/settings.py; the gamma detector settings are read there directly (settings.DETECTOR_*)."""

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

# Needle camera (phase 2). Size and focus are fixed: Needle_tracking/calibration holds only for them.
NEEDLE_CAMERA_USB_PORT = settings.NEEDLE_CAMERA_USB_PORT
NEEDLE_CAMERA_WIDTH = 640
NEEDLE_CAMERA_HEIGHT = 480
NEEDLE_CAMERA_FOCUS = 50

# Ultrasound (Telemed usgfw2 wrapper)
USG_DLL_PATH = settings.USG_DLL_PATH
USG_POLL_S = 0.03          # pause between two frames read from the DLL (as in uclr_acquisition)

# Tracking state (phase 2): tracking is OK while its newest pose is at most this old.
TRACKING_FRESH_S = 2.0

# Server.
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5050
DEFAULT_SESSION = "online/session_1"  # session folder in All/data proposed in the UI (created when used)

# 3D view: each US surface is decimated (vtk) to at most this many faces for the browser.
VIEW_MAX_FACES = 150000
