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

The production web UI controls edge clients. Start begins cloud phase 1 and shows its
camera and ultrasound streams side by side; Stop finishes input and makes one seekable
MP4 with both views. The video aligns their recorded capture timestamps on a 25 FPS
timeline; a view is black before its first frame or after its last frame. Missing or
invalid frames fail video creation rather than silently dropping a view. Record Again stops any
remaining phase 1 processing and deletes that web recording's data before starting a new
phase-1 attempt. Save & Process waits for phase 1; the 3D view and phase 2 are not started by this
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

### Pairing multiple edge devices

The existing single-edge configuration remains available without the pairing overlay.
For multiple devices, an operator must provision a **different strong random secret**
and a stable ID for each device. Store the ID-to-secret JSON mapping in a private file
outside the repository, readable only by the cloud operator. For example, the file
shape is `{"edge-1": "<unique-secret>", "edge-2": "<another-unique-secret>"}`;
the placeholders are not credentials. Back up and distribute each device's own secret
through a secure channel. Never commit the file or place it in logs.
After adding or changing a device, recreate the cloud container with the same two
Compose files; file replacement may otherwise leave the container reading the old
bind-mounted file. This resets in-memory pairing state, so first stop all recordings.

Set `ULTRACLEAR_EDGE_CREDENTIALS_FILE` to the file's absolute host path, then start the
cloud with both Compose files:

```bash
docker compose -f docker-compose.yml -f docker-compose.pairing.yml up -d
```

On each edge machine, set `ULTRACLEAR_EDGE_DEVICE_ID` and `ULTRACLEAR_EDGE_TOKEN` to
that device's provisioned values. Update `edge_client.py`, `edge_webrtc.py` and
`streams.py`, install `aiortc`, and start the edge in remote-control mode as above.
The edge prints an eight-digit, single-use pairing code. A logged-in user enters it
in the web UI; it expires after five minutes, and failed attempts are limited.
Each device can be paired to only one user at a time. Saving phase 1 does not end the
session. **End session** or Logout releases the device; both are blocked until an
active recording is stopped. Recorded files remain on disk when the device is released.
Each session has a separate folder and phase-1 attempts are stored beneath it.
If the login expires, sign in again as the same user before stopping or releasing the
device. Closing the browser or losing connectivity does not automatically release it.

Pairing and active recording state currently live in one cloud process and are lost on
restart. Do not restart it during a recording. Concurrent processing is limited by the
machine's available CPU, GPU and memory; no resource queue is implemented yet.

Public registration requires an invitation. An operator can create a single-use,
24-hour invitation on the authentication server with:

```bash
docker exec -it ultraclear-server python create_invitation.py
```

Treat the printed invitation as a secret and send it to the intended user securely.
Existing accounts are unaffected.

The live camera and ultrasound previews use two tracks in one WebRTC connection: the
cloud carries authenticated signaling, while video travels independently of the cloud
frame uploads. Both the web app and edge client must be updated together. With TURN
configured, WebRTC can relay video when direct connectivity is unavailable. The cloud
issues separate temporary TURN credentials to the browser and edge for each offer.
Allow any mobile browser local-network permission prompts. If the preview cannot connect,
check connectivity and use **Retry video**; recording and processing continue independently.

### TURN deployment

The optional coturn service and cloud overlay share a secret file outside the repository.
On the cloud host, create a 64-character hexadecimal secret, restrict access to it, and
set the host's public and private IPv4 addresses:

```bash
mkdir -p ~/.config/ultraclear/turn
umask 077
(set -C; openssl rand -hex 32 > ~/.config/ultraclear/turn/secret)
export ULTRACLEAR_TURN_SECRET_FILE="$HOME/.config/ultraclear/turn/secret"
export ULTRACLEAR_TURN_PUBLIC_IP=134.149.96.1
export ULTRACLEAR_TURN_PRIVATE_IP=172.16.0.4  # replace if this host's private IP differs
```

Keep the secret private and back it up securely. Do not regenerate it when restarting
only one service: coturn and cloud must use the same secret. Recreate both services
after rotating or replacing the file. Start coturn from the web repository and include
the TURN overlay whenever recreating the cloud service:

```bash
cd ~/app/ultraclear_web
docker compose -f docker-compose.turn.yaml up -d
cd ~/All
docker compose -f docker-compose.yml -f docker-compose.turn.yml up -d
```

For multiple-device deployments, also include `-f docker-compose.pairing.yml` and the
pairing environment when starting cloud. Preserve the existing edge configuration and
stop recordings before recreating cloud, because its session state is in memory.
Open inbound port 3478 over UDP and TCP and ports 49160–49260 over UDP on all relevant
cloud network security groups and host firewalls. Configure coturn's public/private IPs
for the actual deployment. TURN currently uses UDP or TCP without TURN TLS/DTLS; networks
that require TURN over TLS are not supported. The edge needs the current
`live_session/edge_webrtc.py` and `aiortc` installed; rebuild and redeploy the production
web frontend as well.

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
