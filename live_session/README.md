# Live session

Streams the camera, ultrasound and gamma detector straight into the `input/` folders of a
session (no `raw/` recording, no unpacking) and runs the stages of `orchestrator/run_session_online.py`
on the data while it is being written: `OnlineSession(session)` builds the stage map when a phase
starts, `run_stage(name)` runs one stage (every step is a script process).

| Step | Streams | Stages |
|---|---|---|
| Start phase 1 | camera → `input/camera/mapping`, US → `input/us` | `mapping` (build_map + segment, `--watch`) |
| End phase 1 | streams stop, `finished` markers | mapping finishes, then `attach_poses` + `reconstruct` |
| Start phase 2 | camera → `input/camera/tracking` | `tracking` (track_on_map + reconstruct_gamma, `--watch`) |
| Measure … Stop measure (phase 2) | the detector counts without a break; every full window of the set length → `input/detector/<timestamp>.csv` | gamma picks up each one |
| Stop phase 2 | streams stop, `finished` markers | tracking and gamma end (tracking always takes the newest frame, so there is no backlog) |

The 3D view (three.js) shows the US surfaces in the map frame, the tracked probe (axes + trail)
and the gamma sources (latest one with its 1σ ellipsoid). "Probe frame" shows everything
relative to the probe (probe x right, y = into tissue down, like the US image).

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
  `TRACKING_FRESH_S` old), `lost`, `stalled`. Measure starts only while `tracking` and then goes on
  until Stop measure (or Stop phase 2; the unfinished last window is dropped). The detector
  counts with one long START, as gamma_test.py, and the 500 ms reports are cut into windows. For
  each measurement the page warns when gamma will skip it: no valid pose within `MAX_POSE_GAP_S`
  (read from reconstruct_gamma.py) of the middle of the window. Phase 1 needs no waiting:
  mapping and segmentation take every frame, a slow start only delays them.
- Devices: `All/settings.py` (camera name/size/FPS/focus, USG DLL, detector port, default window);
  server and stream settings: `live_config.py`.
- Libraries: FastAPI + uvicorn (server), pyserial (detector), psutil (stopping stage processes),
  vtk (surface decimation + PLY), cv2_enumerate_cameras (camera by name), three.js from the jsDelivr CDN (the page needs internet access
  for it). Python packages: `requirements.txt`.
- `reconstruct` runs with `--no-viewer`: no napari window, the page shows the result.

Watch mode: a frame is complete once its `timestamps/<index>.csv` exists (written after the PNG).
A script with `--watch` stops when its input folder contains the file `finished`.

The remote `edge_client.py` waits for cloud phase 1 processing to finish before offering phase 2.
The cloud rejects phase 2 while a phase is still running or if the phase 1 map is missing; a
failed phase 1 must be investigated in the session logs. Remote phase 1 also requires a new
session folder. On restarting phase 2, the edge continues numbering after existing cloud frames.

Mapping and US reconstruction select CUDA when available and otherwise run on CPU, including
segmentation postprocessing. CPU processing can take considerably longer.

## Web-controlled recording

The production web UI controls one edge client. Start begins cloud phase 1 and shows its
camera stream; Stop finishes input and makes a seekable camera MP4. Record Again stops any
remaining phase 1 processing and deletes that web recording's data before starting a new
session. Save & Process waits for phase 1; the 3D view and phase 2 are not started by this
button yet. Recording files are under `data/online/web/`.

Before deploying, configure these environment variables without committing their values:

- Set a strong random `ULTRACLEAR_AUTH_SECRET` in
  `~/.config/ultraclear/auth.env` for the web authentication backend
  (`server/docker-compose.yaml`), and restrict the file's permissions. Changing
  it invalidates existing login tokens; users must log in again.
- Set a different strong random `ULTRACLEAR_EDGE_TOKEN` in the cloud Compose environment
  and on the edge machine. These values must match.
- The cloud Compose configuration verifies users at `ULTRACLEAR_AUTH_VERIFY_URL`
  (default `https://my-demo-app.local:8000/auth/verify`) using the certificate at
  `ULTRACLEAR_AUTH_CA_FILE` (default `~/.config/ultraclear/internal-tls/cert.pem`).
  The URL's hostname must match the certificate and resolve from the cloud
  container. The included `my-demo-app.local` host-gateway mapping resolves to
  the authentication backend on the Docker host. Old values of
  `ULTRACLEAR_AUTH_VERIFY_URL` or `ULTRACLEAR_AUTH_CA_FILE` in the shell or
  Compose `.env` override these defaults and can break authentication after a
  deployment change; update or remove obsolete overrides before recreating
  the container.

Rebuild the cloud image once for FFmpeg (`docker compose build cloud-server`); source code
is bind-mounted, so later code edits do not require a rebuild. Restart the authentication
backend, cloud service and production web service with their respective Compose files and
configured environments. Cloud port 5050 is loopback-only; nginx exposes only the
authenticated recording API and token-protected edge routes.

On the edge machine, configure `ULTRACLEAR_EDGE_TOKEN` and run:

```bash
python live_session/edge_client.py --server https://134.149.96.1/edge --remote-control
```

The live camera preview uses WebRTC: the cloud carries authenticated signaling, while
video travels directly from edge to browser, independently of the cloud frame uploads.
The mobile device and edge need a network route to each other; same Wi-Fi alone
is insufficient if client isolation or a firewall blocks peer-to-peer UDP. No STUN or
TURN server is configured, so there is no relay fallback. Allow any mobile browser
local-network permission prompts. If the preview cannot connect, check the network and
use **Retry video**; cloud recording and processing continue independently.

For a different deployment, the server address must match its TLS certificate; if it uses
a private CA, set `REQUESTS_CA_BUNDLE` to that CA's certificate. The edge must
remain connected during recording. Frames are temporarily buffered on the edge machine's
disk and uploaded in order, independently of capture. Stop waits for queued uploads;
the edge therefore needs enough free temporary disk space when the connection is slow.
Successfully uploaded frames are removed from the temporary directory; an unexpected
edge process termination may leave temporary files that must be removed securely.
Capture, disk and upload errors are reported rather than treated as successful recordings.
Each video request is tied to its recording session so that a previous recording cannot
be reused after Record Again. Control state is currently held in cloud
memory: do not restart the cloud service during a recording; a restart loses the active
web session association and requires an operator to recover or clean up that session.
