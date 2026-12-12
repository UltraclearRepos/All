"""Settings of the live session tool (devices, server)."""

# Camera (OpenCV). The size must be the one of CAMERA_CALIBRATION in
# IMU_Camera_Tracking/Camera/3D/config_orchestrator.py; recorded at 15 FPS as in uclr_acquisition.
# Frames are used as the camera gives them (no cropping or scaling); connecting fails when the
# camera does not have this mode.
CAMERA_NAME = "USB camera"  # as in Device Manager; a wrong name lists the available cameras
CAMERA_BACKEND = "dshow"   # "dshow" or "msmf"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15
CAMERA_FOURCC = "MJPG"     # None = camera default
CAMERA_FOCUS = 360        # manual focus value (autofocus off); None = leave the camera as it is

# Ultrasound (Telemed usgfw2 wrapper, same DLL as uclr_acquisition setup.json "usg_dll_path").
USG_DLL_PATH = (
    r"D:\ncn\ultraclear\externalSoftware\Real-time Imaging for the Research"
    r"\usgfw2wrapper_C++_sources\x64\Release\usgfw2wrapper.dll"
)
USG_POLL_S = 0.03          # pause between two frames read from the DLL (as in uclr_acquisition)

# Gamma detector (Teensy, uclr_acquisition setup.json "detector_port"). Needs pyserial.
DETECTOR_PORT = "COM4"
DETECTOR_BAUDRATE = 115200
DETECTOR_WINDOW_S = 3.0    # default window: while measuring (phase 2), one measurement per window
TRACKING_FRESH_S = 2.0     # phase 2: tracking is OK (Measure enabled) while its newest pose is at most this old

# Server.
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5050
DEFAULT_SESSION = "online/session_1"  # session folder in All/data proposed in the UI (created when used)

# 3D view: each US surface is decimated (vtk) to at most this many faces for the browser.
VIEW_MAX_FACES = 150000
