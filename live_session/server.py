"""Live session tool: streams camera, US and gamma detector straight into the input/ folders
of a session (no raw/ recording) and runs the orchestrator stages on them while they grow.

    Phase 1  camera + US  -> input/camera/mapping, input/us     stage "mapping" (watch mode)
    End 1    streams stop                                       stages "attach_poses", "reconstruct"
    Phase 2  camera + detector -> input/camera/tracking, input/detector
                                                                stage "tracking" (track + gamma, watch mode)
    The page shows the US reconstruction in the map frame with the tracked probe and the gamma sources.

Usage (All/.venv):
    python server.py                                   # real devices, live_config.py
    python server.py --replay fake/session_1           # test without devices: plays input/ of a session
    python server.py --port 5051 --no-browser

Then open http://127.0.0.1:5050 (opened automatically).
"""

import argparse
import asyncio
import hmac
import os
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Form, File, UploadFile, Header, Cookie
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_config as config  # noqa: E402
from controller import Controller, session_path  # noqa: E402
from recording_control import RecordingControl  # noqa: E402
from recording_video import build_camera_video  # noqa: E402
import requests  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
PREVIEW_INTERVAL_S = 1 / 15

controller: Controller = None  # created in main()
recording_control = RecordingControl()


@asynccontextmanager
async def lifespan(app):
    yield
    print("Closing: streams stopped, jobs killed")
    controller.shutdown()


app = FastAPI(title="Live session", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class SessionRequest(BaseModel):
    session: str


class Phase2Request(SessionRequest):
    detector: bool = True


class MeasureRequest(BaseModel):
    window_s: float


class DetectorIngest(BaseModel):
    session: str
    timestamp: float
    counts: list[int]
    window_s: float


class RecordingCommand(BaseModel):
    action: str


class EdgeResult(BaseModel):
    id: str
    error: str | None = None


class WebRTCOffer(BaseModel):
    session: str
    sdp: str = Field(min_length=1, max_length=262144)


class WebRTCAnswer(BaseModel):
    id: str
    session: str
    sdp: str | None = Field(default=None, max_length=262144)
    error: str | None = Field(default=None, max_length=1000)


def verify_edge(token: str = Header(default="", alias="X-Edge-Token")):
    expected = os.environ.get("ULTRACLEAR_EDGE_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Edge token is not configured")
    if not hmac.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid edge credentials")


def verify_user(authorization: str = Header(default="")):
    url = os.environ.get("ULTRACLEAR_AUTH_VERIFY_URL")
    if not url or not url.startswith("https://"):
        raise HTTPException(status_code=503, detail="HTTPS user authentication is not configured")
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Login required")
    try:
        response = requests.get(
            url, headers={"Authorization": authorization}, timeout=5,
            verify=os.environ.get("ULTRACLEAR_AUTH_CA_BUNDLE") or True,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=503, detail="User authentication service unavailable") from exc
    if response.status_code in (401, 403):
        raise HTTPException(status_code=401, detail="Login expired or invalid")
    if not response.ok:
        raise HTTPException(status_code=503, detail="User authentication service failed")
    data = response.json()
    if not isinstance(data.get("username"), str) or not data["username"]:
        raise HTTPException(status_code=503, detail="Invalid authentication service response")
    return data["username"]


def run_action(action, *arguments):
    """Controller action -> 409 with the message when it is refused or fails."""
    try:
        result = action(*arguments)
    except Exception as exc:
        controller.say(f"error: {exc}")
        raise HTTPException(status_code=409, detail=str(exc))
    return result if result is not None else {"ok": True}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status(log_from: int = 0):
    return controller.status(log_from)


@app.get("/api/scene")
def scene():
    return controller.scene_snapshot()


@app.get("/api/surface/{class_id}.ply")
def surface(class_id: int):
    ply = controller.surface_ply(class_id)
    if ply is None:
        raise HTTPException(status_code=404)
    return Response(ply, media_type="application/octet-stream")


@app.get("/preview/{name}")
async def preview(name: str):
    """MJPEG stream of the camera or US preview."""
    if name not in ("camera", "us"):
        raise HTTPException(status_code=404)

    async def frames():
        while True:
            jpeg = controller.preview_jpeg(name)
            if jpeg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(PREVIEW_INTERVAL_S)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


# ------------------------------------------------------------------ remote ingestion
@app.post("/api/ingest/frame")
async def ingest_frame(
    session: str = Form(...),
    stream_type: str = Form(...),
    index: int = Form(...),
    timestamp: float = Form(...),
    frame: UploadFile = File(...),
    x_edge_token: str = Header(default="", alias="X-Edge-Token"),
):
    verify_edge(x_edge_token)
    frame_bytes = await frame.read()
    return run_action(controller.ingest_frame, session, stream_type, index, timestamp, frame_bytes)


@app.post("/api/ingest/detector")
def ingest_detector(data: DetectorIngest, x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    verify_edge(x_edge_token)
    return run_action(controller.ingest_detector, data.session, data.timestamp, data.counts, data.window_s)


# ------------------------------------------------------------------ cloud orchestration
# These endpoints are called by the edge client to start processing on the cloud server
@app.post("/api/cloud/phase1/start")
def cloud_start_phase1(request: SessionRequest, x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    """Start cloud side of phase 1: prepare folder and start mapping/segmenting orchestrator."""
    verify_edge(x_edge_token)
    return run_action(controller.start_cloud_phase1, request.session)


@app.post("/api/cloud/phase1/stop")
def cloud_stop_phase1(x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    """Stop receiving phase 1 data and finish processing."""
    verify_edge(x_edge_token)
    return run_action(controller.stop_cloud_phase1)


@app.post("/api/cloud/phase2/start")
def cloud_start_phase2(request: Phase2Request, x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    """Start cloud side of phase 2: prepare tracking/gamma orchestrator."""
    verify_edge(x_edge_token)
    return run_action(controller.start_cloud_phase2, request.session)


@app.post("/api/cloud/phase2/stop")
def cloud_stop_phase2(x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    """Stop receiving phase 2 data."""
    verify_edge(x_edge_token)
    return run_action(controller.stop_cloud_phase2)


@app.post("/api/recording/command")
def recording_command(request: RecordingCommand, authorization: str = Header(default="")):
    owner = verify_user(authorization)
    if request.action not in ("start", "stop"):
        raise HTTPException(status_code=422, detail="Unknown recording command")
    return run_action(recording_control.submit, owner, request.action)


@app.get("/api/recording/status")
def recording_status(authorization: str = Header(default="")):
    owner = verify_user(authorization)
    status = run_action(recording_control.snapshot, owner)
    status["phase1"] = controller.phases["1"] if (
        status["session"] and session_path(status["session"]) == controller.session
    ) else "idle"
    return status


@app.post("/api/recording/webrtc/offer")
def recording_webrtc_offer(offer: WebRTCOffer, authorization: str = Header(default="")):
    owner = verify_user(authorization)
    offer_id = run_action(recording_control.create_webrtc_offer, owner, offer.session, offer.sdp)
    return {"id": offer_id}


@app.get("/api/recording/webrtc/answer/{offer_id}")
def recording_webrtc_answer(offer_id: str, session: str, authorization: str = Header(default="")):
    owner = verify_user(authorization)
    return run_action(recording_control.webrtc_result, owner, session, offer_id)


@app.get("/api/recording/video")
def recording_video(session: str, recording_ticket: str = Cookie(default="")):
    status = run_action(recording_control.snapshot, media_owner(recording_ticket))
    if status["state"] not in ("preview", "done") or not status["session"]:
        raise HTTPException(status_code=409, detail="Recording video is not ready")
    if session != status["session"]:
        raise HTTPException(status_code=409, detail="Recording session has changed")
    path = session_path(status["session"]) / "camera_recording.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Recording video is missing")
    return FileResponse(path, media_type="video/mp4", filename="camera_recording.mp4",
                        content_disposition_type="inline", headers={"Cache-Control": "no-store"})


def media_owner(ticket):
    try:
        return recording_control.ticket_owner(ticket)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.post("/api/recording/ticket")
def recording_ticket(authorization: str = Header(default="")):
    owner = verify_user(authorization)
    run_action(recording_control.snapshot, owner)
    response = Response(status_code=204)
    response.set_cookie("recording_ticket", recording_control.issue_ticket(owner),
                        max_age=300, path="/cloud/api/recording",
                        secure=True, httponly=True, samesite="strict")
    return response


@app.get("/api/recording/preview")
async def recording_preview(recording_ticket: str = Cookie(default="")):
    owner = media_owner(recording_ticket)
    run_action(recording_control.snapshot, owner)
    return await preview("camera")


@app.get("/api/edge/command")
def edge_command(x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    verify_edge(x_edge_token)
    return {"command": recording_control.poll()}


@app.get("/api/edge/webrtc")
def edge_webrtc(x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    verify_edge(x_edge_token)
    return recording_control.poll_webrtc()


@app.post("/api/edge/webrtc/answer")
def edge_webrtc_answer(answer: WebRTCAnswer, x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    verify_edge(x_edge_token)
    return run_action(recording_control.complete_webrtc_offer, answer.id, answer.session, answer.sdp, answer.error)


@app.get("/api/edge/status")
def edge_status(x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    verify_edge(x_edge_token)
    return controller.status()


@app.post("/api/edge/prepare")
def edge_prepare(result: EdgeResult, x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    verify_edge(x_edge_token)
    with recording_control.lock:
        command = recording_control.command
        if not command or command["id"] != result.id or command["action"] != "start":
            raise HTTPException(status_code=409, detail="Unknown start command")
        if command["prepared"]:
            return {"ok": True}
        previous = command["previous_session"]
        if previous:
            run_action(controller.discard_web_session, previous)
        command["prepared"] = True
    return {"ok": True}


@app.post("/api/edge/complete")
def edge_complete(result: EdgeResult, x_edge_token: str = Header(default="", alias="X-Edge-Token")):
    verify_edge(x_edge_token)
    try:
        command = recording_control.accept(result.id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if command is None:
        return {"ok": True}

    def finish():
        error = result.error
        if not error and command["action"] == "stop":
            try:
                build_camera_video(session_path(command["session"]))
            except (OSError, RuntimeError, ValueError) as exc:
                error = str(exc)
                controller.say(f"camera video: {error}")
        recording_control.complete(command["id"], error)

    threading.Thread(target=finish, daemon=True).start()
    return {"ok": True}


# ------------------------------------------------------------------ local actions
def connect():
    return run_action(controller.connect)


@app.post("/api/phase1/start")
def start_phase1(request: SessionRequest):
    return run_action(controller.start_phase1, request.session)


@app.post("/api/phase1/stop")
def stop_phase1():
    return run_action(controller.stop_phase1)


@app.post("/api/phase2/start")
def start_phase2(request: Phase2Request):
    return run_action(controller.start_phase2, request.session, request.detector)


@app.post("/api/detector/measure/start")
def start_measuring(request: MeasureRequest):
    """The detector counts until /stop; every window_s one measurement (shown in /api/status)."""
    return run_action(controller.start_measuring, request.window_s)


@app.post("/api/detector/measure/stop")
def stop_measuring():
    return run_action(controller.stop_measuring)


@app.post("/api/phase2/stop")
def stop_phase2():
    return run_action(controller.stop_phase2)


@app.post("/api/abort")
def abort():
    return run_action(controller.abort)


def main():
    global controller
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", default=None,
                        help="Test without devices: session (in All/data) whose input/ folders are "
                             "played at their recorded pace instead of the camera, US and detector.")
    parser.add_argument("--host", default=config.SERVER_HOST)
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    parser.add_argument("--no-browser", action="store_true")
    arguments = parser.parse_args()

    replay = session_path(arguments.replay) if arguments.replay else None
    if replay is not None and not (replay / "input").is_dir():
        parser.error(f"No input/ folder to replay in {replay}")
    controller = Controller(replay)

    url = f"http://{arguments.host}:{arguments.port}"
    print(f"Live session tool on {url}" + (f" (replay of {replay})" if replay else ""))
    if not arguments.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    # Short graceful shutdown: the MJPEG previews never end on their own.
    uvicorn.run(app, host=arguments.host, port=arguments.port, log_level="warning", timeout_graceful_shutdown=1)


if __name__ == "__main__":
    main()
