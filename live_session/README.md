# Live session

Streams the camera, ultrasound and gamma detector straight into the `input/` folders of a
session (no `raw/` recording, no unpacking) and runs the stages of `orchestrator/run_session_online.py`
on the data while it is being written: `OnlineSession(session)` builds the stage map when a phase
starts, `run_stage(name)` runs one stage (every step is a script process).

| Step | Streams | Stages |
|---|---|---|
| Start phase 1 | camera → `input/camera/mapping`, US → `input/us/mapping` | `mapping` (build_map + segment, `--watch`) |
| End phase 1 | streams stop, `finished` markers | mapping finishes, then `attach_poses` + `reconstruct` |
| Start phase 2 | camera → `input/camera/tracking`, US → `input/us/tracking` (recorded and shown, not processed yet; phase 2 also runs without the US), needle camera → `input/camera/needle` (optional too, no preview) | `tracking` (track_on_map + reconstruct_gamma + track_needle, `--watch`) |
| Measure … Stop measure (phase 2) | the detector counts without a break; every full window of the set length → `input/detector/<timestamp>.csv` | gamma picks up each one |
| Stop phase 2 | streams stop, `finished` markers | probe tracking, needle tracking and gamma end (tracking always takes the newest frame, so there is no backlog) |

The 3D view (three.js) shows the US surfaces in the map frame, the tracked probe (axes + trail)
with the needle, and the gamma sources (latest one with its 1σ ellipsoid).

```powershell
cd D:\ncn\ultraclear\All\live_session
..\.venv\Scripts\python.exe server.py                           # real devices
..\.venv\Scripts\python.exe server.py --replay fake/session_1   # test without devices
```

`--replay <session>`: no devices are opened; the camera, US and detector streams are played
from the `input/` folders of an existing session at their recorded pace, as if they came live.
In phase 2 the recorded detector measurements play by themselves (no Measure), unchanged and
each at its recorded time, so gamma pairs them with the replayed poses as in the recorded session.

- The session folder is typed in the page, relative to `All/data` (e.g. `online/session_1`) and
  created when a phase starts. Phase 1 needs a new folder: it is refused when the folder
  already exists (remove it or choose another name). Phase 2 needs the folder of its phase 1.
- Phase 2 can be stopped and started again: it resumes, nothing of the earlier phase-2 runs is
  removed. Camera frames are numbered on in `input/camera/tracking`, and the tracked poses,
  detector measurements and gamma sources are added to the earlier ones (track_on_map and
  reconstruct_gamma always add to what is in their output folders).
- Phase 2 shows the tracking state from the pose files of the run: `starting` (track_on_map is
  loading: keep the probe still), `searching`, `tracking` (newest pose valid and at most
  `TRACKING_FRESH_S` old), `lost`, `stalled`. Measure starts whatever the tracking state (a
  measurement without a tracked pose is recorded but not placed; a replay on a faster computer can
  place it) and goes on until Stop measure (or Stop phase 2; the unfinished last window is
  dropped). The detector counts with one long START, as gamma_test.py, and the 500 ms reports
  are cut into windows. For each measurement the page warns when gamma will skip it: no valid
  pose within `MAX_POSE_GAP_S` (read from reconstruct_gamma.py) of the middle of the window. Phase 1 needs no waiting:
  mapping and segmentation take every frame, a slow start only delays them.
- The needle position comes from `needle/tracking/needle.csv`, only the rows of the current phase 2
  (every start sets a new zero: needle tip at the guide). It is relative to the probe, so the
  needle is drawn once the probe is tracked; its displacement and angle are written in the view before that. The page always shows the last tracked position,
  also while the marker is not visible.
- The two cameras are the same model with the same name: `NEEDLE_CAMERA_USB_PORT` picks the needle
  camera by its USB port (`list_cameras.py` prints the ports), the probe camera is the other one.
- Devices: `All/settings.py` (camera name/size/FPS/focus, USG DLL, detector port, default window);
  server and stream settings: `live_config.py`.
- Libraries: FastAPI + uvicorn (server), pyserial (detector), psutil (stopping stage processes),
  vtk (surface decimation + PLY), cv2_enumerate_cameras (camera by name), three.js from the jsDelivr CDN (the page needs internet access
  for it). Python packages: `requirements.txt`.
- `reconstruct` runs with `--no-viewer`: no napari window, the page shows the result.

Watch mode: a frame is complete once its `timestamps/<index>.csv` exists (written after the PNG).
A script with `--watch` stops when its input folder contains the file `finished`.

Mapping and US reconstruction select CUDA when available and otherwise run on CPU, including
segmentation postprocessing. CPU processing can take considerably longer.
