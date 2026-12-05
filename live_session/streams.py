"""Data streams written straight into the input/ folders of a session (no raw/ recording).

    camera    input/camera/<mapping|tracking>/frames/*.png + timestamps/*.csv
    US        input/us/frames/*.png (grayscale, sides cropped as unpack_us.py) + timestamps/*.csv
    detector  input/detector/<timestamp>.csv, one file per measurement (as unpack_detector.py),
              one measurement per request (button in the page)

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
from ctypes import POINTER, c_int32, c_uint32
from pathlib import Path

import cv2
import numpy as np

import live_config as config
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

    def stop_recording(self):
        """Stop taking frames, write the queued ones, then <folder>/finished."""
        if not self.recording:
            return
        frames_queue, self._queue = self._queue, None
        frames_queue.put(None)
        self._writer_thread.join()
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
        return {
            "connected": self.connected,
            "recording": self.recording,
            "frames": self.recorded,
            "queued": self._queue.qsize() if self._queue is not None else 0,
            "error": self.error,
        }


class CameraStream(FrameStream):
    name = "camera"
    BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}

    def _open(self):
        capture = cv2.VideoCapture(config.CAMERA_INDEX, self.BACKENDS[config.CAMERA_BACKEND])
        if not capture.isOpened():
            raise RuntimeError(f"Camera {config.CAMERA_INDEX} could not be opened")
        if config.CAMERA_FOURCC:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.CAMERA_FOURCC))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        capture.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        if config.CAMERA_FOCUS is not None:
            capture.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            capture.set(cv2.CAP_PROP_FOCUS, config.CAMERA_FOCUS)
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError("Camera gives no frames")
        height, width = frame.shape[:2]
        if (width, height) != (config.CAMERA_WIDTH, config.CAMERA_HEIGHT):
            capture.release()
            raise RuntimeError(f"Camera gives {width}x{height}, the calibration needs "
                               f"{config.CAMERA_WIDTH}x{config.CAMERA_HEIGHT}")
        print(f"[camera] {width}x{height} @ {capture.get(cv2.CAP_PROP_FPS):g} FPS")
        self.capture = capture

    def _close(self):
        time.sleep(0.2)  # let the capture loop leave read()
        self.capture.release()

    def _capture_loop(self):
        while self.running:
            ok, frame = self.capture.read()
            timestamp = time.time()
            if not ok:
                time.sleep(0.01)
                continue
            self._publish(frame, timestamp)


class USGStream(FrameStream):
    """Telemed probe through usgfw2wrapper.dll (as uclr_acquisition/sensors/usg.py); frames are
    written grayscale with the sides cropped like unpack_us.py."""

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
        while self.running:
            self.lib.return_pixel_values(self.buffer)
            timestamp = time.time()
            blue = np.ctypeslib.as_array(self.buffer)[0::4].astype(np.uint8)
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

    def stop_recording(self):
        self._play.clear()
        super().stop_recording()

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
    """Teensy with six diodes (as uclr_acquisition/sensors/gamma_detector.py). While recording
    (phase 2), every measure() call takes one measurement of the given length and writes
    input/detector/<timestamp>.csv (timestamp = PC time right after the result was received
    = end of the window)."""

    name = "detector"
    FINISH_TIMEOUT_S = 2.0

    def __init__(self):
        self.connected = False
        self.serial = None
        self.error = None
        self.measurements = 0
        self.last = None
        self.busy = threading.Lock()
        self._output_dir = None

    def connect(self):
        if self.connected:
            return
        import serial  # pyserial, only needed with the detector
        self.serial = serial.Serial(config.DETECTOR_PORT, baudrate=config.DETECTOR_BAUDRATE, timeout=0)
        time.sleep(0.1)
        self.serial.reset_input_buffer()
        self.connected = True
        print(f"[detector] connected on {config.DETECTOR_PORT}")

    def disconnect(self):
        self.stop_recording()
        with self.busy:  # never close the port in the middle of a measurement
            if self.serial is not None and self.serial.is_open:
                self.serial.close()
        self.connected = False

    @property
    def recording(self):
        return self._output_dir is not None

    @property
    def measuring(self):
        return self.busy.locked()

    def start_recording(self, output_dir):
        """Measurements from now on go to output_dir (added to the ones already there)."""
        if self.recording:
            raise RuntimeError("detector is already recording")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / FINISHED_MARKER).unlink(missing_ok=True)
        self.measurements, self.last, self.error = 0, None, None
        self._output_dir = output_dir

    def stop_recording(self):
        """Waits for a running measurement (it is saved), then <folder>/finished."""
        if not self.recording:
            return
        with self.busy:
            output_dir, self._output_dir = self._output_dir, None
        mark_finished(output_dir)
        print(f"[detector] {self.measurements} measurements -> {output_dir}")

    def measure(self, window_s):
        """One measurement of window_s seconds (blocking); returns what was saved."""
        if not self.recording:
            raise RuntimeError("Detector measurements are taken during phase 2")
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("A detector measurement is already running")
        try:
            self.error = None
            timestamp, counts, window_s = self._measure(float(window_s))
            write_measurement(self._output_dir, timestamp, counts, window_s)
            self.measurements += 1
            self.last = {"timestamp": timestamp, "counts": counts, "window_s": window_s}
            print(f"[detector] {window_s:g} s, counts {counts}")
            return self.last
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.busy.release()

    def _measure(self, window_s):
        """START <ms>, wait, read the last cumulative report before FINISHED."""
        self.serial.reset_input_buffer()
        self.serial.write(f"START {int(round(window_s * 1000))}\n".encode())
        time.sleep(window_s)
        received = b""
        deadline = time.time() + self.FINISH_TIMEOUT_S
        while b"FINISHED" not in received.upper() and time.time() < deadline:
            time.sleep(0.05)
            received += self.serial.read(self.serial.in_waiting or 1)
        timestamp = time.time()
        if b"FINISHED" not in received.upper():
            self.serial.write(b"STOP\n")  # do not leave the Teensy counting
        last_report = None
        for line in received.decode(errors="ignore").splitlines():
            try:
                values = [float(value) for value in line.strip().split(",")]
            except ValueError:
                continue  # status lines
            if len(values) == 1 + 2 * DETECTOR_COUNT:
                last_report = values
        if last_report is None:
            raise RuntimeError("No data received from the gamma detector")
        return timestamp, [int(value) for value in last_report[1:1 + DETECTOR_COUNT]], last_report[0] / 1000.0

    def status(self):
        return {
            "connected": self.connected,
            "recording": self.recording,
            "measuring": self.measuring,
            "measurements": self.measurements,
            "last": self.last,
            "error": self.error,
        }


class ReplayDetectorStream(DetectorStream):
    """A measurement waits its window, then takes the counts (and window) of the recorded
    measurement of an existing input/detector folder that ended closest to the replay time."""

    def __init__(self, source_dir, clock):
        super().__init__()
        self.source_dir = Path(source_dir)
        self.clock = clock

    def connect(self):
        if not any(self.source_dir.glob("*.csv")):
            raise FileNotFoundError(f"No detector measurements to replay in {self.source_dir}")
        self.connected = True

    def disconnect(self):
        self.stop_recording()
        self.connected = False

    def _measure(self, window_s):
        time.sleep(window_s)
        timestamp = self.clock.now()
        path = min(self.source_dir.glob("*.csv"), key=lambda path: abs(float(path.stem) - timestamp))
        with path.open(newline="", encoding="utf-8") as file:
            row = next(csv.DictReader(file))
        return timestamp, [int(float(row[f"D{i + 1}"])) for i in range(DETECTOR_COUNT)], float(row["window_s"])
