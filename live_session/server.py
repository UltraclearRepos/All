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
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Form, File, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_config as config  # noqa: E402
from controller import Controller, session_path  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
PREVIEW_INTERVAL_S = 1 / 15

controller: Controller = None  # created in main()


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


def run_action(action, *arguments):
    """Controller action -> 409 with the message when it is refused or fails."""
    try:
        action(*arguments)
    except Exception as exc:
        controller.say(f"error: {exc}")
        raise HTTPException(status_code=409, detail=str(exc))
    return {"ok": True}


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
    frame: UploadFile = File(...)
):
    frame_bytes = await frame.read()
    controller.ingest_frame(session, stream_type, index, timestamp, frame_bytes)
    return {"ok": True}


@app.post("/api/ingest/detector")
def ingest_detector(data: DetectorIngest):
    controller.ingest_detector(data.session, data.timestamp, data.counts, data.window_s)
    return {"ok": True}


# ------------------------------------------------------------------ cloud orchestration
# These endpoints are called by the edge client to start processing on the cloud server
@app.post("/api/cloud/phase1/start")
def cloud_start_phase1(request: SessionRequest):
    """Start cloud side of phase 1: prepare folder and start mapping/segmenting orchestrator."""
    with controller.lock:
        session = controller._set_session(request.session)
        controller._start_job(["mapping"])
        controller.phases.update({"1": "recording", "2": "idle"})
        controller.say(f"Cloud Phase 1 started: receiving mapping/us frames")
    return {"ok": True}


@app.post("/api/cloud/phase1/stop")
def cloud_stop_phase1():
    """Stop receiving phase 1 data and finish processing."""
    with controller.lock:
        controller.phases["1"] = "processing"
        controller.say("Cloud Phase 1: data finished, running attach_poses + reconstruct")
        controller._finish_in_background("1", [["attach_poses", "reconstruct"]])
    return {"ok": True}


@app.post("/api/cloud/phase2/start")
def cloud_start_phase2(request: Phase2Request):
    """Start cloud side of phase 2: prepare tracking/gamma orchestrator."""
    with controller.lock:
        controller._set_session(request.session)
        controller.scene.mark_phase_start()
        controller._start_job(["tracking"])
        controller.phases["2"] = "recording"
        controller.say(f"Cloud Phase 2 started: receiving tracking/detector data")
    return {"ok": True}


@app.post("/api/cloud/phase2/stop")
def cloud_stop_phase2():
    """Stop receiving phase 2 data."""
    with controller.lock:
        from orchestrator_link import FINISHED_MARKER
        (controller.session / "input/detector" / FINISHED_MARKER).touch()
        (controller.session / "input/camera/tracking" / FINISHED_MARKER).touch()
        controller.phases["2"] = "processing"
        controller.say("Cloud Phase 2: data finished")
        controller._finish_in_background("2", [])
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
