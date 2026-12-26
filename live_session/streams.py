"""Data streams written straight into the input/ folders of a session (no raw/ recording).

    camera    input/camera/<mapping|tracking>/frames/*.png + timestamps/*.csv
    needle    input/camera/needle/frames/*.png + timestamps/*.csv (second camera, phase 2)
    US        input/us/<mapping|tracking>/frames/*.png (grayscale, sides cropped as unpack_us.py)
              + timestamps/*.csv
    detector  input/detector/<timestamp>.csv, one file per measurement (as unpack_detector.py),
              counting without a break between Measure and Stop measure, one file per window

Every stream ends a recording with <folder>/finished, so the scripts watching
the folder (the run_session_online stages) know that nothing more will come.
All timestamps are PC time (time.time()), the clock of uclr_acquisition.

Replay streams play the input/ folders of an earlier session at their recorded pace
(testing without devices); their files keep the recorded timestamps.
"""

import csv
import ctypes
import os
import queue
import threading
import time
import winreg
from ctypes import POINTER, c_int32, c_uint32
from pathlib import Path

import cv2
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras

import live_config as config
import settings  # All/settings.py (on the path through live_config)
from orchestrator_link import FINISHED_MARKER, FrameWriter, crop_us_sides, DETECTOR_COUNT


def mark_finished(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / FINISHED_MARKER).touch()


def write_measurement(directory, timestamp, counts, window_s):
    """input/detector/<timestamp>.csv: D1..D6,window_s (temporary file + rename for watchers)."""
    path = Path(directory) / f"{timestamp:.6f}.csv"
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*(f"D{i + 1}" for i in range(DETECTOR_COUNT)), "window_s"])
        writer.writerow([*counts, round(window_s, 6)])
    os.replace(temporary_path, path)


# ------------------------------------------------------------------ cameras
def camera_usb_port(camera):
    """USB port of an enumerated camera, e.g. "0000.0014.0000.003" (hub ports follow as .004 ...),
    None for a virtual camera. Two cameras of the same model have the same name and can have the
    same serial number; only the port tells them apart."""
    # path \\?\usb#vid_0ede&pid_8093&mi_00#6&1a01ccc3&0&0000#{...} = registry key USB\vid_...\6&1a01ccc3&0&0000
    parts = (camera.path or "").split("#")
    if len(parts) < 3 or not parts[0].lower().endswith("usb"):
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            rf"SYSTEM\CurrentControlSet\Enum\USB\{parts[1]}\{parts[2]}") as key:
            port = winreg.QueryValueEx(key, "LocationInformation")[0]
    except OSError:
        return None
    while port.endswith(".000"):
        port = port[:-len(".000")]
    return port


def describe_cameras(cameras):
    return ", ".join(f"'{camera.name}' (USB port {camera_usb_port(camera) or '-'})" for camera in cameras) or "none"


def find_probe_camera(cameras):
    """The only camera named CAMERA_NAME, leaving out the needle camera."""
    needle_port = config.NEEDLE_CAMERA_USB_PORT
    found = [camera for camera in cameras if camera.name.lower() == config.CAMERA_NAME.lower()
             and (needle_port is None or camera_usb_port(camera) != needle_port)]
    if len(found) == 1:
        return found[0]
    problem = "not found" if not found else (
        f"found {len(found)} times: set NEEDLE_CAMERA_USB_PORT in settings.py to the port of the needle camera")
    raise RuntimeError(f"Camera '{config.CAMERA_NAME}' {problem}; available cameras: {describe_cameras(cameras)}")


def find_needle_camera(cameras):
    """The camera in the USB port NEEDLE_CAMERA_USB_PORT."""
    port = config.NEEDLE_CAMERA_USB_PORT
    if port is None:
        raise RuntimeError("NEEDLE_CAMERA_USB_PORT is not set in settings.py")
    for camera in cameras:
        if camera_usb_port(camera) == port:
            return camera
    raise RuntimeError(f"No camera in USB port {port}; available cameras: {describe_cameras(cameras)}")


# ------------------------------------------------------------------ frame streams
class FrameStream:
    """Base of the camera and US streams: a capture thread keeps latest_frame for the preview;
    while recording, frames go through a queue to a writer thread (PNG encoding does not
    delay the capture)."""

    name = "stream"

    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.connected = False
        self.running = False
        self.error = None
        self._queue = None
        self._writing_queue = None  # after stop_taking: the queue still being written
        self._writer_thread = None
        self._output_dir = None
        self.recorded = 0

    # Subclasses: _open(), _close(), _capture_loop() calling self._publish(frame, timestamp).
    def connect(self):
        if self.connected:
            return
        self._open()
        self.connected = True
        self.running = True
        threading.Thread(target=self._run_capture, name=f"{self.name}-capture", daemon=True).start()

    def disconnect(self):
        if self.recording:
            self.stop_recording()
        self.running = False
        self.connected = False
        self._close()

    def _run_capture(self):
        try:
            self._capture_loop()
        except Exception as exc:  # shown in the UI
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[{self.name}] capture stopped: {self.error}")

    @property
    def recording(self):
        return self._queue is not None

    def start_recording(self, output_dir):
        """Frames are added to the ones already in output_dir (numbered on after them)."""
        if self.recording:
            raise RuntimeError(f"{self.name} is already recording")
        output_dir = Path(output_dir)
        (output_dir / FINISHED_MARKER).unlink(missing_ok=True)
        writer = FrameWriter(output_dir, append=True)
        self.recorded = 0
        self._output_dir = output_dir
        self._queue = queue.Queue()
        self._writer_thread = threading.Thread(
            target=self._write_loop, args=(writer, self._queue), name=f"{self.name}-writer", daemon=True)
        self._writer_thread.start()

    def stop_taking(self):
        """Stop taking frames at once; the queued ones are still written (stop_recording waits)."""
        if not self.recording:
            return
        frames_queue, self._queue = self._queue, None
        frames_queue.put(None)
        self._writing_queue = frames_queue

    def stop_recording(self):
        """Stop taking frames, write the queued ones, then <folder>/finished."""
        self.stop_taking()
        if self._writer_thread is None:
            return
        self._writer_thread.join()
        self._writer_thread, self._writing_queue = None, None
        mark_finished(self._output_dir)
        print(f"[{self.name}] {self.recorded} frames -> {self._output_dir}")

    def _write_loop(self, writer, frames_queue):
        index = writer.next_index
        while True:
            item = frames_queue.get()
            if item is None:
                return
            frame, timestamp = item
            writer.write(index, frame, timestamp)
            index += 1
            self.recorded = writer.count

    def _publish(self, frame, timestamp):
        with self.lock:
            self.latest_frame = frame
        frames_queue = self._queue
        if frames_queue is not None:
            frames_queue.put((frame, timestamp))

    def preview_jpeg(self):
        with self.lock:
            frame = self.latest_frame
        if frame is None:
            return None
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buffer.tobytes() if ok else None

    def status(self):
        frames_queue = self._queue if self._queue is not None else self._writing_queue
        return {
            "connected": self.connected,
            "recording": self.recording,
            "frames": self.recorded,
            "writing": self._writing_queue is not None,  # stopped, the queued frames are still written
            "queued": frames_queue.qsize() if frames_queue is not None else 0,
            "error": self.error,
        }


class CameraStream(FrameStream):
    """A USB camera; find_camera picks it from the connected ones (indices change when cameras are plugged in)."""

    BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}

    def __init__(self, name, find_camera, width, height, focus):
        super().__init__()
        self.name = name
        self.find_camera = find_camera
        self.width, self.height, self.focus = width, height, focus

    def _open(self):
        backend = self.BACKENDS[config.CAMERA_BACKEND]
        camera = self.find_camera(enumerate_cameras(backend))
        capture = cv2.VideoCapture(camera.index, backend)
        if not capture.isOpened():
            raise RuntimeError(f"Camera '{camera.name}' could not be opened")
        if config.CAMERA_FOURCC:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.CAMERA_FOURCC))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        if self.focus is not None:
            capture.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            capture.set(cv2.CAP_PROP_FOCUS, self.focus)
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError("Camera gives no frames")
        height, width = frame.shape[:2]
        if (width, height) != (self.width, self.height):
            capture.release()
            raise RuntimeError(f"Camera gives {width}x{height}, expected {self.width}x{self.height}")
        print(f"[{self.name}] {camera.name} (USB port {camera_usb_port(camera)}): {width}x{height} "
              f"@ {capture.get(cv2.CAP_PROP_FPS):g} FPS")
        self.capture = capture

    def _close(self):
        time.sleep(0.2)  # let the capture loop leave read()
        self.capture.release()

    def _capture_loop(self):
        # A camera faster than CAMERA_FPS (the USB camera only has 30 FPS modes and DirectShow
        # ignores CAP_PROP_FPS) is thinned to CAMERA_FPS, like the browser's exact frameRate in
        # uclr_acquisition: the mapping settings and its processing speed assume 15 FPS.
        period = 1.0 / config.CAMERA_FPS
        tolerance = period / 3  # timing jitter of a frame that is due
        next_due = 0.0
        while self.running:
            ok, frame = self.capture.read()
            timestamp = time.time()
            if not ok:
                time.sleep(0.01)
                continue
            if timestamp < next_due - tolerance:
                continue
            next_due = next_due + period if timestamp - next_due < period else timestamp + period
            self._publish(frame, timestamp)


class USGStream(FrameStream):
    """Telemed probe through usgfw2wrapper.dll (as uclr_acquisition/sensors/usg.py); frames are
    written grayscale with the sides cropped like unpack_us.py. A read identical to the previous
    one (the scanner has drawn no new frame yet) is skipped."""

    name = "us"
    SIZE = 512

    def _open(self):
        try:
            lib = ctypes.CDLL(config.USG_DLL_PATH)
        except OSError:
            lib = ctypes.WinDLL(config.USG_DLL_PATH)
        lib.on_init.restype = None
        lib.init_ultrasound_usgfw2.restype = c_int32
        lib.find_connected_probe.restype = c_int32
        lib.data_view_function.restype = c_int32
        lib.mixer_control_function.restype = c_int32
        lib.return_pixel_values.restype = None
        lib.return_pixel_values.argtypes = [POINTER(c_uint32)]
        for function in ("Run_ultrasound_scanning", "Freeze_ultrasound_scanning",
                         "Stop_ultrasound_scanning", "Close_and_release"):
            getattr(lib, function).restype = None

        lib.on_init()
        if lib.init_ultrasound_usgfw2() == 2:
            raise RuntimeError("Failed to initialize the USG framework")
        if lib.find_connected_probe() != 101:
            raise RuntimeError("USG probe not connected")
        if lib.data_view_function() < 0:
            raise RuntimeError("USG data view function failed")
        if lib.mixer_control_function(0, 0, self.SIZE, self.SIZE, 0, 0, 0) < 0:
            raise RuntimeError("USG mixer control failed")
        lib.Run_ultrasound_scanning()  # scanning stays on while connected (preview)
        self.lib = lib
        self.buffer = (c_uint32 * (self.SIZE * self.SIZE * 4))()
        print("[us] probe connected, scanning")

    def _close(self):
        time.sleep(0.2)
        for function in ("Freeze_ultrasound_scanning", "Stop_ultrasound_scanning", "Close_and_release"):
            try:
                getattr(self.lib, function)()
            except Exception:
                pass

    def _capture_loop(self):
        previous = None
        while self.running:
            self.lib.return_pixel_values(self.buffer)
            timestamp = time.time()
            blue = np.ctypeslib.as_array(self.buffer)[0::4].astype(np.uint8)
            # The DLL returns the bitmap the mixer shows now: until the scanner draws a new
            # frame it is the same one again. Only new frames are taken (timestamp = first read).
            if previous is None or not np.array_equal(blue, previous):
                previous = blue
                image = blue.reshape((self.SIZE, self.SIZE), order="F")[:, ::-1].T
                self._publish(crop_us_sides(np.ascontiguousarray(image)), timestamp)
            time.sleep(config.USG_POLL_S)


class ReplayClock:
    """Shared by the replay streams of one phase: recorded time t is played at t + offset."""

    def __init__(self):
        self.offset = None

    def start(self, first_recorded_timestamp):
        self.offset = time.time() - first_recorded_timestamp

    def now(self):
        """Recorded time being played now."""
        return time.time() - self.offset

    def wait_until(self, recorded_timestamp, keep_going):
        while keep_going() and time.time() < recorded_timestamp + self.offset:
            time.sleep(0.005)
        return keep_going()


def first_timestamp(source_dir):
    """First recorded timestamp of a frame folder or a detector folder (None when empty)."""
    source_dir = Path(source_dir)
    timestamps = sorted((source_dir / "timestamps").glob("*.csv"), key=lambda path: int(path.stem))
    if timestamps:
        return float(timestamps[0].read_text(encoding="utf-8"))
    measurements = sorted(float(path.stem) for path in source_dir.glob("*.csv"))
    return measurements[0] if measurements else None


class ReplayFrameStream(FrameStream):
    """Frames of an existing frame folder, played while recording (already in the input format)."""

    def __init__(self, name, source_dir, clock):
        super().__init__()
        self.name = name
        self.source_dir = Path(source_dir)
        self.clock = clock
        self.exhausted = False
        self._play = threading.Event()

    def _open(self):
        if not any((self.source_dir / "timestamps").glob("*.csv")):
            raise FileNotFoundError(f"No frames to replay in {self.source_dir}")

    def _close(self):
        pass

    def start_recording(self, output_dir):
        super().start_recording(output_dir)
        self.exhausted = False
        self._play.set()

    def stop_taking(self):
        self._play.clear()
        super().stop_taking()

    def _capture_loop(self):
        while self.running:
            if not self._play.wait(0.1):
                continue
            paths = sorted((self.source_dir / "timestamps").glob("*.csv"), key=lambda path: int(path.stem))
            for path in paths:
                timestamp = float(path.read_text(encoding="utf-8"))
                if not self.clock.wait_until(timestamp, self._play.is_set):
                    break
                frame = cv2.imread(str(self.source_dir / "frames" / f"{path.stem}.png"), cv2.IMREAD_UNCHANGED)
                self._publish(frame, timestamp)
            else:
                self.exhausted = True
                print(f"[{self.name}] replay finished")
            self._play.clear()

    def status(self):
        return {**super().status(), "replay_finished": self.exhausted}


# ------------------------------------------------------------------ gamma detector
class DetectorStream:
    """Teensy with six diodes (as uclr_acquisition/sensors/gamma_detector.py). The Teensy
    reports every 500 ms "<time_ms>,<CH1..CH6>,<DELTA1..DELTA6>" (CH = cumulative counts since
    START, DELTA = counts since the previous report) and ends a START with FINISHED.

    While recording (phase 2), start_measuring() counts without a break until stop_measuring(),
    as gamma_test.py (messquellen.TeensyReader): one long START, started again when it ends.
    The reports are cut into consecutive windows of window_s; every full window is written as
    input/detector/<timestamp>.csv (timestamp = PC time when the report closing the window was
    received = end of the window). The unfinished last window is dropped."""

    name = "detector"
    SESSION_MS = 3_600_000     # length of one START; started again when it ends
    NO_DATA_TIMEOUT_S = 5.0

    def __init__(self):
        self.connected = False
        self.serial = None
        self.error = None
        self.measurements = 0
        self.last = None
        self.window_s = None
        self._on_measurement = None
        self._output_dir = None
        self._thread = None
        self._stop = threading.Event()

    def connect(self):
        if self.connected:
            return
        import serial  # pyserial, only needed with the detector
        self.serial = serial.Serial(settings.DETECTOR_PORT, baudrate=settings.DETECTOR_BAUDRATE, timeout=0)
        time.sleep(0.1)
        self.serial.reset_input_buffer()
        self.connected = True
        print(f"[detector] connected on {settings.DETECTOR_PORT}")

    def disconnect(self):
        self.stop_recording()
        if self.serial is not None and self.serial.is_open:
            self.serial.close()
        self.connected = False

    @property
    def recording(self):
        return self._output_dir is not None

    @property
    def measuring(self):
        return self._thread is not None and self._thread.is_alive()

    def start_recording(self, output_dir):
        """Measurements from now on go to output_dir (added to the ones already there)."""
        if self.recording:
            raise RuntimeError("detector is already recording")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / FINISHED_MARKER).unlink(missing_ok=True)
        self.measurements, self.last, self.error = 0, None, None
        self._output_dir = output_dir

    def stop_taking(self):
        """As FrameStream.stop_taking: no new measurement from now on."""
        self.stop_measuring()

    def stop_recording(self):
        """Stops measuring (the full windows are saved), then <folder>/finished."""
        if not self.recording:
            return
        self.stop_measuring()
        output_dir, self._output_dir = self._output_dir, None
        mark_finished(output_dir)
        print(f"[detector] {self.measurements} measurements -> {output_dir}")

    def start_measuring(self, window_s, on_measurement=None):
        """Count without a break; every window_s one measurement. on_measurement(result) is
        called (in the measuring thread) for each saved one and returns what status() shows."""
        if not self.recording:
            raise RuntimeError("Detector measurements are taken during phase 2")
        if self.measuring:
            raise RuntimeError("The detector is already measuring")
        self.error, self.window_s, self._on_measurement = None, float(window_s), on_measurement
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_measuring, name="detector-measure", daemon=True)
        self._thread.start()

    def stop_measuring(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None

    def _run_measuring(self):
        try:
            for timestamp, counts, window_s in self._windows(self.window_s):
                write_measurement(self._output_dir, timestamp, counts, window_s)
                self.measurements += 1
                result = {"timestamp": timestamp, "counts": counts, "window_s": window_s}
                print(f"[detector] {window_s:g} s, counts {counts}")
                if self._on_measurement is not None:
                    try:
                        result = self._on_measurement(result)
                    except Exception as exc:
                        print(f"[detector] on_measurement: {type(exc).__name__}: {exc}")
                self.last = result
        except Exception as exc:  # shown in the UI; measuring stops
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[detector] measuring stopped: {self.error}")

    def _windows(self, window_s):
        """Consecutive windows until stopped: (end timestamp, counts [6], window [s]). A window
        ends at the report closest to window_s after its start (whole reports of the Teensy)."""
        window_ms = window_s * 1000.0
        counts, elapsed_ms = [0] * DETECTOR_COUNT, 0.0
        for timestamp, delta, dt_ms in self._reports():
            counts = [count + value for count, value in zip(counts, delta)]
            elapsed_ms += dt_ms
            if elapsed_ms + dt_ms / 2 >= window_ms:
                yield timestamp, counts, elapsed_ms / 1000.0
                counts, elapsed_ms = [0] * DETECTOR_COUNT, 0.0

    def _start_command(self):
        self.serial.write(f"START {self.SESSION_MS}\n".encode())

    def _reports(self):
        """Teensy reports until stopped: (PC time of receipt, DELTA [6], ms since the previous report)."""
        self.serial.reset_input_buffer()
        self._start_command()
        buffer, previous_ms, last_report_time = b"", None, time.time()
        try:
            while not self._stop.is_set():
                chunk = self.serial.read(self.serial.in_waiting or 1)
                now = time.time()
                if not chunk:
                    if now - last_report_time > self.NO_DATA_TIMEOUT_S:
                        raise RuntimeError(f"No data from the gamma detector for {self.NO_DATA_TIMEOUT_S:g} s")
                    time.sleep(0.01)
                    continue
                buffer += chunk
                *lines, buffer = buffer.split(b"\n")
                for raw in lines:
                    line = raw.decode(errors="ignore").strip()
                    if line.upper().startswith(("FINISHED", "STOPPED")):
                        previous_ms = None  # the START ended: count on, its time starts again
                        self._start_command()
                        continue
                    try:
                        values = [float(value) for value in line.split(",")]
                    except ValueError:
                        continue  # status lines
                    if len(values) != 1 + 2 * DETECTOR_COUNT:
                        continue
                    last_report_time = now
                    time_ms = values[0]
                    dt_ms = time_ms if previous_ms is None or time_ms <= previous_ms else time_ms - previous_ms
                    previous_ms = time_ms
                    yield now, [int(round(value)) for value in values[1 + DETECTOR_COUNT:]], dt_ms
        finally:
            try:
                self.serial.write(b"STOP\n")  # do not leave the Teensy counting
            except Exception:
                pass

    def status(self):
        return {
            "connected": self.connected,
            "recording": self.recording,
            "measuring": self.measuring,
            "window_s": self.window_s,
            "measurements": self.measurements,
            "last": self.last,
            "error": self.error,
        }


class ReplayDetectorStream(DetectorStream):
    """The recorded measurements of an existing input/detector folder, unchanged (timestamp,
    counts, window), each written when the replay clock reaches its timestamp. Started with
    the recording (no Measure): the tracked poses of the replay carry the recorded frame
    times, so gamma pairs every measurement with its pose as in the recorded session."""

    def __init__(self, source_dir, clock):
        super().__init__()
        self.source_dir = Path(source_dir)
        self.clock = clock
        self.total = 0

    def connect(self):
        if not any(self.source_dir.glob("*.csv")):
            raise FileNotFoundError(f"No detector measurements to replay in {self.source_dir}")
        self.connected = True

    def disconnect(self):
        self.stop_recording()
        self.connected = False

    def start_measuring(self, window_s=None, on_measurement=None):
        """Plays the recorded measurements (window_s is theirs, the argument is ignored)."""
        if not self.recording:
            raise RuntimeError("Detector measurements are taken during phase 2")
        if self.measuring:
            raise RuntimeError("The recorded measurements are already being played")
        self.error, self.window_s, self._on_measurement = None, None, on_measurement
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_measuring, name="detector-replay", daemon=True)
        self._thread.start()

    def _windows(self, window_s):
        paths = sorted(self.source_dir.glob("*.csv"), key=lambda path: float(path.stem))
        self.total = len(paths)
        for path in paths:
            timestamp = float(path.stem)
            if not self.clock.wait_until(timestamp, lambda: not self._stop.is_set()):
                return
            with path.open(newline="", encoding="utf-8") as file:
                row = next(csv.DictReader(file))
            yield timestamp, [int(float(row[f"D{i + 1}"])) for i in range(DETECTOR_COUNT)], float(row["window_s"])
        print(f"[detector] replay finished: {self.total} recorded measurements")

    def status(self):
        return {**super().status(), "replay": True, "replay_total": self.total}
