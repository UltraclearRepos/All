"""Messdatenquellen fuer gamma_test.py: Teensy (seriell), Wiedergabe aufgezeichneter Daten,
Dioden-Ueberwachung und Arbeitsvolumen-Prior aus den Optionen."""
import csv
import json
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

N_CH = 6
FOV = (38.5, 21.8, 30.0)  # Diodenschwerpunkt (config.json), sigma 30 mm


def fov_from_args(a):
    """Arbeitsvolumen-Prior (cx, cy, sigma) aus den Optionen; None = aus."""
    if a.no_fov_prior:
        return None
    if a.fov_probe is not None:
        x0, x1, y0, y1 = a.fov_probe
        return ((x0 + x1) / 2, (y0 + y1) / 2, a.fov_sigma)
    if a.fov_center is not None:
        return (a.fov_center[0], a.fov_center[1], a.fov_sigma)
    return (FOV[0], FOV[1], a.fov_sigma)



# ====================================================================== Quellen
class TeensyReader(threading.Thread):
    """Liest die Teensy-Zeilen wie move_points_and_detect.run_teensy_measurement,
    aber ohne Ende: nach FINISHED/STOPPED wird sofort neu gestartet.
    Legt (time_ms, delta[6], dt_ms) in die Queue."""

    def __init__(self, port, baud, report_ms, out_q, session_ms=3_600_000, verbose=False):
        super().__init__(daemon=True)
        self.port, self.baud, self.report_ms = port, baud, report_ms
        self.q, self.session_ms, self.verbose = out_q, session_ms, verbose
        self.stop_ev = threading.Event()
        self.n_rows = 0
        self.n_bad = 0

    def _start_cmd(self, ser):
        ser.write(f"START {int(self.session_ms)}\n".encode())
        print(f"[teensy] START {int(self.session_ms)} gesendet")

    def run(self):
        try:
            self._run()
        except Exception as exc:  # z.B. USB abgezogen, Port belegt
            print(f"[teensy] FEHLER: {exc}")
        finally:
            self.q.put(None)      # Hauptschleife beendet sich sauber

    def _run(self):
        import serial  # pyserial
        ser = serial.Serial(self.port, baudrate=self.baud, timeout=0.2)
        time.sleep(0.1)
        ser.reset_input_buffer()
        self._start_cmd(ser)
        prev_t = None
        n_cols = 1 + 2 * N_CH
        try:
            while not self.stop_ev.is_set():
                raw = ser.readline()
                if not raw:
                    continue
                line = raw.decode(errors="ignore").strip()
                if not line:
                    continue
                if self.verbose:
                    print("RX:", line)
                up = line.upper()
                if up.startswith(("READY", "TIME_MS", "STARTED", "UNKNOWN_CMD")):
                    continue
                if up.startswith(("STOPPED", "FINISHED")):
                    # Messung zu Ende -> sofort weiter, Zeitbasis beginnt neu
                    prev_t = None
                    self._start_cmd(ser)
                    continue
                try:
                    nums = [float(v) for v in line.split(",")]
                except ValueError:
                    self.n_bad += 1
                    continue
                if len(nums) != n_cols or not all(np.isfinite(nums)):
                    self.n_bad += 1
                    continue
                t = nums[0]
                delta = np.array(nums[1 + N_CH:], float)
                dt_ms = self.report_ms if prev_t is None or t <= prev_t else t - prev_t
                prev_t = t
                self.n_rows += 1
                self.q.put((t, delta, dt_ms))
        finally:
            try:
                ser.write(b"STOP\n")
            except Exception:
                pass
            ser.close()

    def stop(self):
        self.stop_ev.set()


class ReplayReader(threading.Thread):
    """Spielt aufgezeichnete Daten im Takt ab (zum Testen ohne Hardware).
    Formate: Teensy-CSV (TIME_MS, CH*, DELTA*), Live-Track-CSV (count1..6),
    Messungs-JSON (Liste aus {source_pos, counts}, 1 s je Eintrag)."""

    def __init__(self, path, out_q, speed=1.0, report_ms=500, loop=False):
        super().__init__(daemon=True)
        self.q, self.speed, self.loop = out_q, speed, loop
        self.rows, self.truth = self._load(path, report_ms)
        self.stop_ev = threading.Event()
        print(f"[replay] {len(self.rows)} Zeilen aus {os.path.basename(path)}")

    @staticmethod
    def _load(path, report_ms):
        rows, truth = [], []
        if path.lower().endswith(".json"):
            for e in json.load(open(path)):
                rows.append((np.array(e["counts"], float), 1000.0)); truth.append(e["source_pos"])
            return rows, truth
        r = list(csv.DictReader(open(path)))
        if "DELTA1" in r[0]:
            prev = None
            for x in r:
                t = float(x["TIME_MS"])
                rows.append((np.array([float(x[f"DELTA{i}"]) for i in range(1, 7)]),
                             report_ms if prev is None else t - prev)); prev = t
                truth.append(None)
            return rows, truth
        # Live-Track-CSV: Zeitbasis aus den Zeitstempeln (nur echte Frames, Nullzeilen raus)
        last_t = {}
        for x in r:
            c = np.array([float(x[f"count{i}"]) for i in range(1, 7)])
            if c.sum() == 0:
                continue
            pid, t = x["pos_ID"], float(x["time_ms"])
            dt = t - last_t[pid] if pid in last_t else t
            last_t[pid] = t
            rows.append((c, dt))
            truth.append([float(x["true_x"]), float(x["true_y"]), float(x["true_z"])] if "true_x" in x else None)
        return rows, truth

    def run(self):
        t = 0.0
        while not self.stop_ev.is_set():
            for i, (c, dt) in enumerate(self.rows):
                if self.stop_ev.is_set():
                    return
                if self.speed > 0:
                    time.sleep(dt / 1000.0 / self.speed)
                t += dt
                self.q.put((t, c, dt, self.truth[i]))
            if not self.loop:
                break
        self.q.put(None)  # Ende

    def stop(self):
        self.stop_ev.set()


# ====================================================================== Ueberwachung der Dioden
class DiodeMonitor:
    """Warnt, wenn eine Diode ueber die letzten n Fenster systematisch nicht zum Modell passt
    (z.B. Drift wie D4 in live_estimations_1.csv). Kennzahl: mittleres quadriertes
    Anscombe-Residuum; erwartet ~1 (bzw. ~phi bei Ueberdispersion)."""

    def __init__(self, phi, n=20, factor=4.0):
        self.phi, self.n, self.factor = np.asarray(phi), n, factor
        self.buf = []
        self.warned = set()

    def update(self, c, lam):
        r = 2 * (np.sqrt(c + 0.375) - np.sqrt(lam + 0.375))
        self.buf.append(r * r)
        self.buf = self.buf[-self.n:]
        if len(self.buf) < self.n:
            return []
        m = np.mean(self.buf, axis=0) / np.maximum(self.phi, 1.0)
        bad = [i for i in range(N_CH) if m[i] > self.factor]
        for i in bad:
            if i not in self.warned:
                print(f"[WARNUNG] D{i+1} passt seit {self.n} Fenstern nicht zum Modell "
                      f"(Residuum {m[i]:.1f}x erwartet). Defekt/Drift? Ggf. mit --exclude D{i+1} neu starten.")
                self.warned.add(i)
        return bad


# ====================================================================== Hauptprogramm
