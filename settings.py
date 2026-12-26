"""Settings that change between sessions or setups, in one place.

The components read them through their own configs, which keep the algorithm parameters:
    live_session/live_config.py                              live app (server, streams)
    IMU_Camera_Tracking/Camera/3D/config_orchestrator.py     mapping and tracking
    US_reconstruction/config_orchestrator.py                 US segmentation and reconstruction
    gamma_reconstruction_Robin/scripts/reconstruct_gamma.py  gamma source
    Needle_tracking/needle_displacement.py                   needle tracking
"""

# ==================================================================================================
#  CAMERA  (live app, mapping, tracking)
# ==================================================================================================

# --- Device (OpenCV) ------------------------------------------------------------------------------
# Frames are used as the camera gives them (no cropping or scaling): the size must be the one of
# CAMERA_CALIBRATION, and connecting fails when the camera has no such mode.
CAMERA_NAME = "USB camera"  # as in Device Manager; a wrong name lists the available cameras
CAMERA_BACKEND = "dshow"    # "dshow" or "msmf"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15             # as recorded by uclr_acquisition
CAMERA_FOURCC = "MJPG"      # None = camera default
CAMERA_FOCUS = 50          # manual focus value (autofocus off); None = leave the camera as it is

# --- Calibration and map scale --------------------------------------------------------------------
# Folder in IMU_Camera_Tracking/Camera/calibrations (calibrate_camera.py), calibrated at
# CAMERA_WIDTH x CAMERA_HEIGHT and CAMERA_FOCUS.
CAMERA_CALIBRATION = "NewCamera_640_480_50focus"
ARUCO_SIZE_MM = 20.0        # side of the ArUco marker (scale of the map)

# --- Mount on the US probe (README: Camera mount) -------------------------------------------------
# Probe axes: x along the array towards the right edge of the US image, y into the tissue,
# z = x cross y. Camera axes (OpenCV): x right and y down in the camera image, z along the viewing
# direction.
# Basic mounting, without tilt: columns = probe x, y, z in camera axes.
PROBE_AXES_IN_CAMERA = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
)
# Tilt of the camera relative to that mounting [deg], about the probe axes x, y, z in this order
# (right-hand rule). A camera on the -z side tilted towards the probe: (positive angle, 0, 0).
CAMERA_ROTATION_IN_PROBE_DEG = (0.0, 0.0, 0.0)
# Lens centre relative to the middle of the probe bottom, in probe axes [mm] (above the skin:
# y negative); independent of the tilt.
CAMERA_POSITION_IN_PROBE_MM = (0.0, -10.0, 10.5)

# ==================================================================================================
#  NEEDLE CAMERA  (live app phase 2, needle tracking)
# ==================================================================================================

# The second camera, on the needle guide. It is the same model as the probe camera and has the same
# name, so it is recognised by the USB port it is plugged into (keep it in the same port).
# live_session/list_cameras.py prints the port of every connected camera, e.g. "0000.0014.0000.003".
# None = no needle camera: phase 2 runs without the needle.
NEEDLE_CAMERA_USB_PORT = None

# Needle guide (needle tip at the start of phase 2) in probe axes [mm]: x along the array, y into
# the tissue. The needle goes from here towards the middle of the probe, in the US plane.
NEEDLE_GUIDE_IN_PROBE_MM = (32.0, -10.0, 0.0)

# ==================================================================================================
#  ULTRASOUND  (live app, segmentation, reconstruction)
# ==================================================================================================

# --- Device ---------------------------------------------------------------------------------------
# Telemed usgfw2 wrapper DLL (uclr_acquisition setup.json "usg_dll_path").
# SET IT on every computer: the path of usgfw2wrapper.dll in the extracted research tools.
USG_DLL_PATH = (
    r"D:\ncn\ultraclear\externalSoftware\Real-time Imaging for the Research"
    r"\usgfw2wrapper_C++_sources\x64\Release\usgfw2wrapper.dll"
)
US_DEPTH_MM = 70.0          # depth set on the scanner; pixel size = depth / 512 image rows

# --- Segmentation ---------------------------------------------------------------------------------
# Checkpoint in US_reconstruction/models/segmentation (not in git).
SEGMENTATION_MODEL = "online_session_1_5_best-epoch=190.ckpt"
SEGMENTATION_TASKS = ["thyroid", "nodule"]  # either or both; labels thyroid=1, nodule=2

# ==================================================================================================
#  GAMMA DETECTOR  (live app, source estimation)
# ==================================================================================================

# --- Device ---------------------------------------------------------------------------------------
# Serial port of the Teensy (uclr_acquisition setup.json "detector_port").
DETECTOR_PORT = "COM4"
DETECTOR_BAUDRATE = 115200  # serial speed of the Teensy (gamma_test.py --baud)
DETECTOR_WINDOW_S = 3.0     # measurement window proposed in the page [s]

# --- Mount on the US probe ------------------------------------------------------------------------
# Detector frame (config.json, Robin's drawing) in probe axes [mm]: p_probe = DETECTOR_IN_PROBE @
# p_detector. Bottom of the US probe = (50, 24, 10) in the detector frame; probe x (along the
# array) = detector x, probe y (into tissue) = detector z, probe z = -detector y.
DETECTOR_IN_PROBE = (
    (1.0,  0.0, 0.0, -50.0),
    (0.0,  0.0, 1.0, -10.0),
    (0.0, -1.0, 0.0,  24.0),
    (0.0,  0.0, 0.0,   1.0),
)
