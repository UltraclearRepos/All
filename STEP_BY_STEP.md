# Step by step: from setup to measurement

A short checklist. Details are in [README.md](README.md); all settings named here are in
[`settings.py`](settings.py).

## 1. Camera focus

1. Mount the camera on the probe holder, connect it and turn on the LEDs.
2. Open the camera in OBS (*Video Capture Device* → *Configure Video*): turn off auto exposure
   and auto focus, set **exposure −7** (as in the sessions).
3. Put the probe on the phantom and change the **focus** until the phantom is sharp. Note the value.

## 2. Camera calibration

1. Take the camera off the holder, turn off the leds. In OBS set **exposure −5** (enough light to see the
   chessboard well), leave the focus as it was and close OBS (only one program can use the camera).
2. In `settings.py` set `CAMERA_FOCUS` to the noted value and `CAMERA_WIDTH` × `CAMERA_HEIGHT`
   to 640 × 480. The live app sets this focus when it opens the camera.
3. Record the chessboard (`IMU_Camera_Tracking/Camera/calibrations/chessboard.png`, printed at
   100%, flat): live app, test session, **Start phase 1** / **End phase 1** (the US probe must be
   connected). Show the board from different distances and angles, also in the image corners.
4. Copy `data/<test session>/input/camera/mapping/frames/*.png` into
   `IMU_Camera_Tracking/Camera/calibrations/calib_frames/` (remove the old frames first).
5. In `calibrate_camera.py` set `OUTPUT_DIR` to a new name, e.g. `NewCamera_640_480_<focus>focus`,
   and run:

   ```powershell
   python .\IMU_Camera_Tracking\Camera\calibrations\calibrate_camera.py
   ```

6. Check that the RMS error is below 1 px. In `settings.py` set `CAMERA_CALIBRATION` to the new
   folder name (`CAMERA_FOCUS` stays the noted value).

## 3. Camera exposure for the sessions

1. Mount the camera back on the holder.
2. In OBS set **exposure −7** again and leave the focus as it was. Close OBS.

## 4. Ultrasound probe

Set `USG_DLL_PATH` in `settings.py` to `usgfw2wrapper.dll` on this computer
(`...\usgfw2wrapper_C++_sources\x64\Release\usgfw2wrapper.dll`, README: *Devices and drivers*).

In Echo Wave II set on the probe: **depth 70 mm** (= `US_DEPTH_MM`), **power high**,
**gain 80%**. Close Echo Wave II.

## 5. Camera–probe mount

Set three values in `settings.py` (README: *Camera mount on the probe*):

1. **Axes.** Look at the camera preview and the US image together and touch the end of the probe
   array that shows at the **right edge of the US image**:

   | Finger in the camera image | `PROBE_AXES_IN_CAMERA` |
   |---|---|
   | on the right | `((1,0,0), (0,0,-1), (0,1,0))` |
   | on the left | `((-1,0,0), (0,0,1), (0,1,0))` |

2. **Side.** Note where the probe is in the camera image (top or bottom). It gives the signs:

   | Finger | Probe at the top | Probe at the bottom |
   |---|---|---|
   | on the right | z < 0, angle + | z > 0, angle − |
   | on the left | z > 0, angle − | z < 0, angle + |

3. **Position.** Measure the lens centre from the middle of the probe bottom [mm]:
   x along the array, height above the skin as a **negative y**, distance from the US plane as z
   with the sign from the table → `CAMERA_POSITION_IN_PROBE_MM = (x, -height, ±distance)`.
4. **Tilt.** Angle of the camera towards the probe, about the probe x axis, sign from the table →
   `CAMERA_ROTATION_IN_PROBE_DEG = (±angle, 0, 0)`; `(0, 0, 0)` without tilt.

## 6. Segmentation model

1. Look into `US_reconstruction/models/segmentation/`. If the model (`.ckpt`) is not there,
   download it (it is not in git) into this folder.
2. In `settings.py` set `SEGMENTATION_MODEL` to its exact file name.

## 7. Gamma detector

1. Connect the detector over USB. In Device Manager → *Ports (COM & LPT)* find its port (it
   appears when plugged in and disappears when unplugged).
2. In `settings.py` set `DETECTOR_PORT` (e.g. `"COM4"`). Close every other program that uses
   this port (acquisition tool, serial monitor).
3. Check `CAL` in `gamma_reconstruction_Robin/config.py` (calibration file of this detector, in
   `gamma_reconstruction_Robin/cal/`).

## 8. Needle camera (optional)

1. Plug in only the needle camera and run `python .\live_session\list_cameras.py`.
2. In `settings.py` set `NEEDLE_CAMERA_USB_PORT` to the printed port and always use this port for it.
3. Check `NEEDLE_GUIDE_IN_PROBE_MM` (position of the needle guide on the probe). Camera mounted
   differently: repeat the angle calibration ([Needle_tracking/README.md](Needle_tracking/README.md)).

## 9. Experiment

1. Start the app (the page opens at http://127.0.0.1:5050):

   ```powershell
   .venv\Scripts\Activate.ps1
   sudo python .\live_session\server.py
   ```

2. Put the ArUco marker flat on the skin next to the examined area. Type a **new** session folder
   (e.g. `online/session_1`) and press **Connect camera + US**.
3. **Start phase 1**: with the marker in the camera view, move the probe slowly in one direction
   over the whole area. **End phase 1** and wait until the map and the US reconstruction are
   finished (3D view).
4. With the needle: its tip at the guide, its marker in view of the needle camera.
   **Start phase 2** (*Gamma detector* ticked): put the probe on the mapped area and hold it still
   until the tracking shows `tracking`.
5. Set the window (default 3 s) and press **Measure**. Hold the probe still during each window
   and measure from several positions around the source. Each window gives one source in the
   3D view.
   Measure also works while the tracking is not `tracking` (e.g. a slow laptop that cannot keep
   up): everything is recorded, and a replay of the session on a faster computer places the
   measurements.
6. **Stop measure**, **Stop phase 2**. Results: `data/<session>/` (README: *How it works*).
