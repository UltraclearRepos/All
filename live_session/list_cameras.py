"""Print the name and the USB port of every connected camera (settings.py: NEEDLE_CAMERA_USB_PORT).

    python live_session/list_cameras.py
"""

from cv2_enumerate_cameras import enumerate_cameras

import live_config as config
from streams import CameraStream, camera_usb_port

for camera in enumerate_cameras(CameraStream.BACKENDS[config.CAMERA_BACKEND]):
    print(f"{camera.name}: USB port {camera_usb_port(camera) or '-'}")
