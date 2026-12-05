"""
Gamma-Einheit OHNE Ultraschall testen: nur Teensy -> MAP-Schaetzer -> Anzeige/Protokoll.

Zweck: den Schaetzer allein untersuchen. Kein usfusion, kein UDP, keine Registrierung.
Koordinaten: Detektor-Koordinatensystem der Kalibrierung (mm), wie in config.json.

    Teensy (seriell, alle 500 ms)  oder  aufgezeichnete Datei
        -> Fenster von 0,5 s / 1 s
        -> MAP-Schaetzung 
        -> Live-Fenster: Draufsicht, Seitenansicht, Zeitverlauf, Counts gemessen/Modell
        -> CSV-Protokoll + Zusammenfassung (Mittel, Streuung, Fehler gegen --true)

Beispiele
  Live mit bekannter Quellposition (Fehler wird mitgerechnet), Rohdaten mitschneiden:
    python gamma_test.py --cal cal/cal_32mm_20261119.json --port COM3 --activity 185e3 \
           --true 30 30 18 --record auto --log auto --save-plot auto
    ("auto" legt die Dateien mit Zeitstempel in estimator/testlogs/ ab)
  Denselben Mitschnitt spaeter mit anderen Einstellungen erneut auswerten:
    python gamma_test.py --cal cal/cal_32mm_20261119.json --replay rohdaten.csv --true 30 30 18 \
           --replay-speed 0 --z-prior none --log test_ohne_zprior.csv
  Ohne Hardware, vorhandene Messung abspielen (Wahrheit steht in der Datei):
    python gamma_test.py --cal cal/cal_32mm_20261119.json --replay Messdaten/live_estimations_20260916.csv \
           --activity 30000 --window 1.0
  Ohne Fenster (nur Konsole, Protokoll, Abschlussbild):
    python gamma_test.py ... --no-gui --save-plot test.png

Tasten im Live-Fenster:  r = Tracker und Statistik zuruecksetzen (z.B. nach Umsetzen der Quelle)
                         Fenster schliessen oder Strg+C = beenden (Zusammenfassung wird ausgegeben)
"""
import argparse
import csv
import json
import os
import queue
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from laden import load_geometry, load_cal                          # noqa: E402
from estimator import MAPEstimator, BOX                          # noqa: E402
from messquellen import TeensyReader, ReplayReader, DiodeMonitor, FOV, N_CH, fov_from_args  # noqa: E402

BLUE, ORANGE, GREEN, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a94", "#1a1a19", "#5f5e58"


# ====================================================================== Live-Anzeige
class LiveView:
    """Vier Ansichten: Draufsicht (x-y), Seitenansicht (x-z), Zeitverlauf, Counts gemessen/Modell."""

    def __init__(self, geo_pos, use, show_raw, gui, trail=60):
        import matplotlib
        if not gui:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse
        self.plt, self.Ellipse, self.gui, self.trail, self.use = plt, Ellipse, gui, trail, use
        plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c9c8c0", "axes.labelcolor": INK2,
                             "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                             "grid.color": "#ebeae4", "grid.linewidth": 0.6, "axes.spines.top": False,
                             "axes.spines.right": False, "legend.frameon": False})
        self.fig = plt.figure(figsize=(13, 7.6))
        gs = self.fig.add_gridspec(3, 3, width_ratios=[1.25, 1.25, 1.0], hspace=0.5, wspace=0.28,
                                   left=0.06, right=0.98, top=0.93, bottom=0.08)
        self.ax_xy = self.fig.add_subplot(gs[0:2, 0]); self.ax_xz = self.fig.add_subplot(gs[0:2, 1])
        self.ax_pos = self.fig.add_subplot(gs[2, 0]); self.ax_act = self.fig.add_subplot(gs[2, 1])
        self.ax_cnt = self.fig.add_subplot(gs[0, 2]); self.ax_txt = self.fig.add_subplot(gs[1:, 2])
        self.ax_txt.axis("off")
        self.txt = self.ax_txt.text(0.0, 1.0, "", va="top", ha="left", family="monospace", fontsize=8.5, color=INK)

        for ax, (a, b), ttl in ((self.ax_xy, (0, 1), "Draufsicht"), (self.ax_xz, (0, 2), "Seitenansicht")):
            ax.set_title(ttl, loc="left", color=INK)
            ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]" if b == 1 else "z [mm]")
            ax.set_xlim(BOX[0]); ax.set_ylim(BOX[1] if b == 1 else (0, BOX[2, 1]))
            if b == 1:
                ax.set_aspect("equal", adjustable="box")
                ax.scatter(geo_pos[:, 0], geo_pos[:, 1], marker="s", s=60, color=INK, zorder=3)
                for i, p in enumerate(geo_pos):
                    ax.annotate(f"D{i+1}" + ("" if i in use else " (aus)"), p[:2], xytext=(4, 4),
                                textcoords="offset points", fontsize=7.5, color=INK if i in use else GRAY)
            else:
                ax.scatter(geo_pos[:, 0], np.zeros(len(geo_pos)), marker="s", s=40, color=INK, zorder=3, clip_on=False)
        self.art = {}
        for key, ax in (("xy", self.ax_xy), ("xz", self.ax_xz)):
            raw = ax.plot([], [], ".", color=GRAY, ms=4, alpha=0.6, label="Einzelfenster (ohne Tracking)")[0] if show_raw else None
            tr = ax.plot([], [], "-", color=BLUE, lw=1, alpha=0.45)[0]
            cur = ax.plot([], [], "o", color=BLUE, ms=8, mec="white", mew=1.5, zorder=5, label="MAP (Tracking)")[0]
            tru = ax.plot([], [], "+", color=INK, ms=14, mew=2, zorder=6, label="Wahrheit")[0]
            ell = self.Ellipse((0, 0), 0, 0, fill=False, ec=BLUE, lw=1.2, ls="--", zorder=4)
            ax.add_patch(ell)
            self.art[key] = dict(raw=raw, tr=tr, cur=cur, tru=tru, ell=ell)
        hd, lb = self.ax_xy.get_legend_handles_labels()
        self.fig.legend(hd, lb, loc="upper left", bbox_to_anchor=(0.05, 0.995), ncol=3, fontsize=8)

        self.ax_pos.set_title("Position über der Zeit", loc="left", color=INK, fontsize=9)
        self.ax_pos.set_xlabel("Zeit [s]"); self.ax_pos.set_ylabel("mm")
        self.l_pos = [self.ax_pos.plot([], [], color=c, lw=1.5, label=n)[0] for c, n in ((BLUE, "x"), (ORANGE, "y"), (GREEN, "z"))]
        self.l_tru = [self.ax_pos.plot([], [], color=c, lw=0.9, ls=":")[0] for c in (BLUE, ORANGE, GREEN)]
        self.ax_pos.legend(ncol=3, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)
        self.ax_act.set_title("Aktivität über der Zeit", loc="left", color=INK, fontsize=9)
        self.ax_act.set_xlabel("Zeit [s]"); self.ax_act.set_ylabel("kBq")
        self.l_act = self.ax_act.plot([], [], color=BLUE, lw=1.5)[0]
        self.l_act_tru = self.ax_act.plot([], [], color=INK, lw=0.9, ls=":")[0]

        self.ax_cnt.set_title("Counts im Fenster: gemessen / Modell", loc="left", color=INK, fontsize=9)
        xb = np.arange(N_CH)
        self.bars_c = self.ax_cnt.bar(xb - 0.2, np.zeros(N_CH), 0.38, color=BLUE, label="gemessen")
        self.bars_m = self.ax_cnt.bar(xb + 0.2, np.zeros(N_CH), 0.38, color=GRAY, label="Modell am MAP")
        self.ax_cnt.set_xticks(xb); self.ax_cnt.set_xticklabels([f"D{i+1}" for i in range(N_CH)])
        self.ax_cnt.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        self.ax_cnt.grid(axis="x", visible=False)
        self.closed = False
        self.reset_requested = False
        if gui:
            self.fig.canvas.mpl_connect("close_event", lambda e: setattr(self, "closed", True))
            self.fig.canvas.mpl_connect("key_press_event",
                                        lambda e: setattr(self, "reset_requested", True) if e.key == "r" else None)
            plt.ion(); self.fig.show()

    def update(self, H, sig, counts, lam, truth, true_A, text):
        """H: dict mit Listen t, X (n,4: x,y,z,A_kBq), RAW (n,3 oder leer), TRU (n,3 mit nan)."""
        X = np.array(H["X"]); t = np.array(H["t"]); TR = np.array(H["TRU"], float)
        n0 = max(0, len(X) - self.trail)
        for key, (a, b) in (("xy", (0, 1)), ("xz", (0, 2))):
            ar = self.art[key]
            ar["tr"].set_data(X[n0:, a], X[n0:, b]); ar["cur"].set_data([X[-1, a]], [X[-1, b]])
            if ar["raw"] is not None and len(H["RAW"]):
                R = np.array(H["RAW"])[n0:]; ar["raw"].set_data(R[:, a], R[:, b])
            ar["ell"].set_center((X[-1, a], X[-1, b])); ar["ell"].width = 2 * sig[a]; ar["ell"].height = 2 * sig[b]
            if truth is not None:
                ar["tru"].set_data([truth[a]], [truth[b]])
            else:
                ar["tru"].set_data([], [])
        for i in range(3):
            self.l_pos[i].set_data(t, X[:, i]); self.l_tru[i].set_data(t, TR[:, i])
        self.l_act.set_data(t, X[:, 3])
        if true_A:
            self.l_act_tru.set_data([t[0], t[-1]], [true_A / 1e3] * 2)
        for ax in (self.ax_pos, self.ax_act):
            ax.relim(); ax.autoscale_view()
        for i in range(N_CH):
            self.bars_c[i].set_height(counts[i]); self.bars_m[i].set_height(lam[i])
            self.bars_c[i].set_alpha(1.0 if i in self.use else 0.3)
        self.ax_cnt.set_ylim(0, max(1.0, 1.15 * max(counts.max(), lam.max())))
        self.txt.set_text(text)
        if self.gui:
            self.fig.canvas.draw_idle(); self.fig.canvas.flush_events()

    def pump(self):
        if self.gui:
            self.fig.canvas.flush_events()

    def save(self, path):
        self.fig.savefig(path, dpi=130)


# ====================================================================== Statistik
def summarize(rows, true_A, modes):
    """rows: Liste aus dict(x (4,), raw, truth, resid (6,), ms). Liefert Textzeilen."""
    out = []
    X = np.array([r["x"] for r in rows])
    out.append(f"Fenster ausgewertet: {len(rows)}   Rechenzeit Median {np.median([r['ms'] for r in rows]):.0f} ms/Fenster")
    if modes:
        out.append("Tracking-Hypothese: " + ", ".join(f"{k} {v}" for k, v in modes.items()))
    keys = list(dict.fromkeys(tuple(r["truth"]) if r["truth"] is not None else None for r in rows))
    for k in keys:
        idx = [i for i, r in enumerate(rows) if (tuple(r["truth"]) if r["truth"] is not None else None) == k]
        P = X[idx, :3]; A = X[idx, 3]
        head = "ohne bekannte Position" if k is None else f"wahr = ({k[0]:.1f}, {k[1]:.1f}, {k[2]:.1f}) mm"
        out.append(f"\n{head}  (N = {len(idx)})")
        out.append(f"  Mittel   x {P[:,0].mean():7.2f}  y {P[:,1].mean():7.2f}  z {P[:,2].mean():7.2f} mm   A {A.mean():9.1f} kBq")
        out.append(f"  Streuung x {P[:,0].std():7.2f}  y {P[:,1].std():7.2f}  z {P[:,2].std():7.2f} mm   A {A.std():9.1f} kBq")
        if k is not None:
            d = P - np.array(k); e = np.linalg.norm(d, axis=1)
            out.append(f"  Bias     x {d[:,0].mean():+7.2f}  y {d[:,1].mean():+7.2f}  z {d[:,2].mean():+7.2f} mm")
            out.append(f"  3D-Fehler: Median {np.median(e):.2f}  Mittel {e.mean():.2f}  P90 {np.percentile(e, 90):.2f} mm")
            raw = [rows[i]["raw"] for i in idx if rows[i]["raw"] is not None]
            if raw:
                er = np.linalg.norm(np.array(raw)[:, :3] - np.array(k), axis=1)
                out.append(f"  zum Vergleich Einzelfenster ohne Tracking: Median {np.median(er):.2f} mm")
        if true_A:
            out.append(f"  Aktivität: Median |A/A_wahr - 1| = {100*np.median(np.abs(A*1e3/true_A - 1)):.1f} %")
    R = np.array([r["resid"] for r in rows])
    out.append("\nDioden-Residuen (gemessen - Modell)/sqrt(Modell), Mittel über alle Fenster; |Wert| > 1 = auffällig:")
    out.append("  " + "  ".join(f"D{i+1} {R[:, i].mean():+5.2f}" for i in range(N_CH)))
    return out


# ====================================================================== Hauptprogramm
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--port", help="serieller Port der Teensy, z.B. COM3")
    src.add_argument("--replay", help="Datei abspielen: Mitschnitt (--record), Teensy-CSV, Live-Track-CSV, Messungs-JSON")
    ap.add_argument("--cal", required=True, help="Kalibrierung (JSON, s. make_calibration.py)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--report-ms", type=float, default=500, help="Berichtsintervall der Teensy [ms]")
    ap.add_argument("--window", type=float, default=0.5,
                    help="Auswertefenster [s]: Counts werden so lange aufsummiert, dann eine Schaetzung. Vielfaches von 0,5 s (z.B. 0.5, 1, 2, 5)")
    ap.add_argument("--duration", type=float, default=None, help="nach so vielen Sekunden Messzeit beenden")
    g = ap.add_argument_group("Wahrheit (optional, fuer Fehlerangaben)")
    g.add_argument("--true", nargs=3, type=float, metavar=("X", "Y", "Z"), dest="true_pos",
                   help="bekannte Quellposition im Detektor-Koordinatensystem [mm]")
    g.add_argument("--true-activity", type=float, default=None, help="bekannte Aktivitaet [Bq] (Default: --activity)")
    g = ap.add_argument_group("Schaetzer")
    g.add_argument("--activity", type=float, default=None, help="nominelle Aktivitaet [Bq] -> A-Prior")
    g.add_argument("--activity-sigma", type=float, default=0.5)
    g.add_argument("--z-prior", nargs="+", default=["auto"], metavar="Z0 SIGMA",
                   help="'auto' (aus bei M4-, 30 0.6 bei M3-Kalibrierung), 'none' oder z.B. 30 0.6")
    g.add_argument("--no-fov-prior", action="store_true", help="Arbeitsvolumen-Prior abschalten")
    g.add_argument("--fov-center", nargs=2, type=float, metavar=("X", "Y"), default=None,
                    help="Zentrum des Arbeitsvolumen-Priors [mm] (Default: Diodenschwerpunkt 38.5 21.8)")
    g.add_argument("--fov-probe", nargs=4, type=float, metavar=("X0", "X1", "Y0", "Y1"), default=None,
                    help="Zentrum des Arbeitsvolumen-Priors = Mitte der US-Kopfflaeche x0..x1, y0..y1 [mm]")
    g.add_argument("--fov-sigma", type=float, default=FOV[2], help="Breite des Arbeitsvolumen-Priors [mm]")
    g.add_argument("--exclude", nargs="*", default=[], help="Dioden ausschliessen, z.B. --exclude D1")
    g.add_argument("--no-auto-exclude", action="store_true")
    g.add_argument("--no-tracking", action="store_true", help="jedes Fenster unabhaengig schaetzen")
    g.add_argument("--q-pos", type=float, default=None)
    g.add_argument("--q-static", type=float, default=None)
    g.add_argument("--likelihood", default="poisson", choices=["poisson", "quasi", "robust"])
    g.add_argument("--inflate", type=float, default=None, help="Faktor auf die Laplace-Standardabweichung")
    g = ap.add_argument_group("Ausgabe")
    g.add_argument("--no-raw", action="store_true", help="Einzelfenster-Schaetzung ohne Tracking NICHT mitrechnen")
    g.add_argument("--log", default=None, help="CSV-Protokoll aller Fenster")
    g.add_argument("--record", default=None, help="Rohdaten mitschneiden (spaeter mit --replay erneut auswertbar)")
    g.add_argument("--no-gui", action="store_true", help="kein Live-Fenster")
    g.add_argument("--save-plot", default=None, help="Abschlussbild der Anzeige als PNG speichern")
    g.add_argument("--replay-speed", type=float, default=1.0, help="1 = Echtzeit, 0 = so schnell wie moeglich")
    g.add_argument("--verbose", action="store_true", help="jede Teensy-Zeile ausgeben")
    a = ap.parse_args()

    # --- Fensterlaenge pruefen: Vielfaches des Teensy-Berichtsintervalls, mindestens ein Intervall
    rep_s = a.report_ms / 1000.0
    if a.window < rep_s - 1e-9:
        sys.exit(f"--window {a.window:g} s ist kuerzer als das Berichtsintervall der Teensy ({rep_s:g} s).")
    k = a.window / rep_s
    if abs(k - round(k)) > 1e-6:
        new = round(np.ceil(k - 1e-6) * rep_s, 6)
        print(f"[hinweis] --window {a.window:g} s ist kein Vielfaches von {rep_s:g} s -> verwende {new:g} s")
        a.window = new

    stamp = time.strftime("%Y%m%d_%H%M%S")
    logdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testlogs")
    for key, name in (("log", "test"), ("record", "roh"), ("save_plot", "bild")):
        if getattr(a, key) == "auto":   # --log auto -> testlogs/test_<Zeitstempel>.csv
            os.makedirs(logdir, exist_ok=True)
            setattr(a, key, os.path.join(logdir, f"{name}_{stamp}.{'png' if key == 'save_plot' else 'csv'}"))

    geo = load_geometry(); cal = load_cal(a.cal)
    is_m4 = cal["geom"].get("corr") is not None
    print(f"[cal] {a.cal}: {'M4' if is_m4 else 'M3'}, eta {np.round(cal['eta'], 3)}, phi {np.round(cal['phi'], 1)}")
    excl = {int(s.upper().lstrip("D")) - 1 for s in a.exclude}
    if not a.no_auto_exclude:
        for i, p in enumerate(cal["phi"]):
            if p > 10 and i not in excl:
                print(f"[cal] D{i+1}: phi = {p:.0f} in der Kalibrierung -> automatisch ausgeschlossen")
                excl.add(i)
    use = [i for i in range(N_CH) if i not in excl]
    if len(use) < 4:
        sys.exit("Weniger als 4 Dioden uebrig - 4 Parameter sind damit nicht bestimmbar.")
    inflate = a.inflate if a.inflate is not None else float(json.load(open(a.cal)).get("inflate", 2.0))
    pA = (a.activity, a.activity_sigma) if a.activity else None
    if a.q_static is None:
        a.q_static = 2.0 if is_m4 else 0.0
    if a.q_pos is None:
        a.q_pos = 15.0 if a.q_static > 0 else 10.0
    pz = (None if is_m4 else (30.0, 0.6)) if a.z_prior[0] == "auto" else \
         None if a.z_prior[0] == "none" else (float(a.z_prior[0]), float(a.z_prior[1]))
    pxy = fov_from_args(a)
    true_A = a.true_activity or a.activity
    cfg = [f"A-Prior {'%.3g Bq' % a.activity if pA else 'aus'}", f"z-Prior {'aus' if pz is None else '%.0f mm/%.1f' % pz}",
           f"Arbeitsvolumen-Prior {'aus' if pxy is None else '(%.1f | %.1f), %.0f mm' % pxy}",
           "Tracking aus" if a.no_tracking else
           ("Tracking adaptiv %.0f/%.0f" % (a.q_static, a.q_pos) if a.q_static > 0 else "Tracking q=%.0f" % a.q_pos),
           f"Likelihood {a.likelihood}"]
    print("[schaetzer] " + " | ".join(cfg))
    mk = lambda: MAPEstimator(geo, cal, a.window, likelihood=a.likelihood, prior_A=pA, prior_z=pz,
                              prior_xy=pxy, use=use, nstarts=2)
    est = mk()
    est_raw = None if (a.no_raw or a.no_tracking) else mk()
    mon = DiodeMonitor(cal["phi"])

    q = queue.Queue()
    reader = (TeensyReader(a.port, a.baud, a.report_ms, q, verbose=a.verbose) if a.port
              else ReplayReader(a.replay, q, speed=a.replay_speed, report_ms=a.report_ms))
    reader.start()

    view = None
    if not a.no_gui or a.save_plot:
        try:
            view = LiveView(geo["pos"], use, est_raw is not None, gui=not a.no_gui)
        except Exception as exc:  # z.B. kein Display
            print(f"[anzeige] nicht verfuegbar ({exc}) - weiter ohne Fenster")
    logf = open(a.log, "w", newline="") if a.log else None
    logw = csv.writer(logf) if logf else None
    if logw:
        logw.writerow(["t_s", "dt_s", *[f"c{i+1}" for i in range(N_CH)], "x", "y", "z", "A_kBq", "sx", "sy", "sz",
                       *[f"modell{i+1}" for i in range(N_CH)], "modus", "raw_x", "raw_y", "raw_z", "raw_A_kBq",
                       "ms", "true_x", "true_y", "true_z", "err3d"])
    recf = open(a.record, "w", newline="") if a.record else None
    recw = csv.writer(recf) if recf else None
    if recw:
        recw.writerow(["TIME_MS", *[f"CH{i+1}" for i in range(N_CH)], *[f"DELTA{i+1}" for i in range(N_CH)]])
    rec_t = 0.0; rec_cum = np.zeros(N_CH)

    H = dict(t=[], X=[], RAW=[], TRU=[]); rows = []; modes = {}
    acc = np.zeros(N_CH); acc_ms = 0.0; t_run = 0.0; last_rx = time.monotonic()
    fixed_truth = a.true_pos

    def reset():
        nonlocal rows, modes
        est.reset_tracker(); rows = []; modes = {}
        for k in H:
            H[k].clear()
        print("[reset] Tracker und Statistik zurueckgesetzt")

    try:
        while True:
            if view is not None and view.closed:
                break
            if view is not None and view.reset_requested:
                view.reset_requested = False; reset()
            try:
                item = q.get(timeout=0.05 if (view is not None and view.gui) else 1.0)
            except queue.Empty:
                if view is not None:
                    view.pump()
                if time.monotonic() - last_rx > 5.0:
                    print("[WARNUNG] seit >5 s keine Daten (Kabel? Port? Firmware?)"); last_rx = time.monotonic()
                continue
            last_rx = time.monotonic()
            if item is None:
                break
            _, c, dt_ms = item[:3]
            truth = fixed_truth if fixed_truth else (item[3] if len(item) > 3 else None)
            if recw:
                rec_t += dt_ms; rec_cum += c
                recw.writerow([int(round(rec_t)), *rec_cum.astype(int), *np.asarray(c).astype(int)]); recf.flush()
            acc += c; acc_ms += dt_ms
            if acc_ms < a.window * 1000 - 1e-6:
                continue
            counts, win_s = acc.copy(), acc_ms / 1000.0
            acc[:] = 0; acc_ms = 0.0; t_run += win_s
            if counts[use].sum() <= 0:
                print(f"[{t_run:7.1f}s] keine Counts - Fenster uebersprungen"); continue

            t0 = time.perf_counter()
            est.dt = win_s
            if a.no_tracking:
                x, _ = est.estimate(counts); P = np.linalg.inv(est.hessian(x, counts)); mode = ""
            else:
                est.last_mode = ""
                x = est.track(counts, q_pos=a.q_pos, q_a=0.05, rho=0.05, q_static=a.q_static if a.q_static > 0 else None)
                P = est.tracker[1]; mode = getattr(est, "last_mode", "")
            ms = (time.perf_counter() - t0) * 1000
            xr = None
            if est_raw is not None:
                est_raw.dt = win_s; xr, _ = est_raw.estimate(counts)
            lam = est.lam(x); mon.update(counts, lam)
            sig = np.sqrt(np.clip(np.diag(P)[:3], 0, None)) * inflate
            A_kBq = float(np.exp(x[3])) / 1e3
            if mode:
                modes[mode] = modes.get(mode, 0) + 1
            err = float(np.linalg.norm(x[:3] - np.array(truth))) if truth is not None else None
            rows.append(dict(x=np.r_[x[:3], A_kBq], raw=None if xr is None else np.r_[xr[:3], np.exp(xr[3]) / 1e3],
                             truth=truth, resid=(counts - lam) / np.sqrt(np.maximum(lam, 1e-9)), ms=ms))
            H["t"].append(t_run); H["X"].append(rows[-1]["x"])
            H["TRU"].append(truth if truth is not None else [np.nan] * 3)
            if xr is not None:
                H["RAW"].append(xr[:3])

            line = (f"[{t_run:7.1f}s] counts={counts.astype(int).tolist()}  x={x[0]:6.1f} y={x[1]:6.1f} z={x[2]:5.1f} mm  "
                    f"A={A_kBq:8.1f} kBq  sigma=({sig[0]:.1f},{sig[1]:.1f},{sig[2]:.1f})  {ms:3.0f} ms"
                    + (f"  [{mode}]" if mode else "") + (f"  Fehler {err:5.1f} mm" if err is not None else ""))
            print(line, flush=True)
            if logw:
                logw.writerow([round(t_run, 3), round(win_s, 3), *counts.astype(int), *np.round(x[:3], 2), round(A_kBq, 2),
                               *np.round(sig, 2), *np.round(lam, 2), mode,
                               *(np.round(rows[-1]["raw"], 2) if xr is not None else [""] * 4), round(ms, 1),
                               *(truth if truth is not None else [""] * 3), "" if err is None else round(err, 2)])
                logf.flush()
            if view is not None and (view.gui or a.save_plot):
                X = np.array(H["X"]); n = len(X); k = min(n, 20)
                txt = [f"t = {t_run:.1f} s   Fenster {win_s:g} s   {ms:.0f} ms", "",
                       f"x = {x[0]:7.1f} ± {sig[0]:.1f} mm", f"y = {x[1]:7.1f} ± {sig[1]:.1f} mm",
                       f"z = {x[2]:7.1f} ± {sig[2]:.1f} mm", f"A = {A_kBq:7.1f} kBq", ""]
                if mode:
                    txt.append(f"Hypothese: {mode}")
                txt += [f"letzte {k} Fenster:",
                        f"  Mittel   {X[-k:,0].mean():6.1f} {X[-k:,1].mean():6.1f} {X[-k:,2].mean():6.1f}",
                        f"  Streuung {X[-k:,0].std():6.1f} {X[-k:,1].std():6.1f} {X[-k:,2].std():6.1f}"]
                if truth is not None:
                    E = [np.linalg.norm(r["x"][:3] - np.array(r["truth"])) for r in rows if r["truth"] is not None]
                    txt += ["", f"wahr = ({truth[0]:.1f}, {truth[1]:.1f}, {truth[2]:.1f})",
                            f"Fehler jetzt   {err:5.1f} mm", f"Median (alle)  {np.median(E):5.1f} mm"]
                    if est_raw is not None:
                        Er = [np.linalg.norm(r["raw"][:3] - np.array(r["truth"])) for r in rows if r["truth"] is not None]
                        txt.append(f"ohne Tracking  {np.median(Er):5.1f} mm")
                R = np.array([r["resid"] for r in rows[-k:]]).mean(0)
                txt += ["", "Dioden-Residuen (Mittel):", "  " + " ".join(f"{v:+.1f}" for v in R), "",
                        *cfg, "", "Taste r: zurücksetzen"]
                if view.gui or item is None:
                    view.update(H, sig, counts, lam, truth, true_A, "\n".join(txt))
                view._last = (sig, counts, lam, truth, "\n".join(txt))
            if a.duration and t_run >= a.duration:
                break
    except KeyboardInterrupt:
        print("\n[test] beendet (Strg+C)")
    finally:
        reader.stop()
        for f in (logf, recf):
            if f:
                f.close()
    if not rows:
        print("[test] keine Fenster ausgewertet"); return
    print("\n" + "=" * 78 + "\nZUSAMMENFASSUNG\n" + "=" * 78)
    print("\n".join(summarize(rows, true_A if (a.true_activity or a.activity) else None, modes)))
    if a.record:
        print(f"\nRohdaten: {a.record}  (erneut auswerten mit --replay {a.record})")
    if a.log:
        print(f"Protokoll: {a.log}")
    if view is not None and a.save_plot and hasattr(view, "_last"):
        sig, counts, lam, truth, txt = view._last
        view.update(H, sig, counts, lam, truth, true_A, txt); view.save(a.save_plot)
        print(f"Abschlussbild: {a.save_plot}")


if __name__ == "__main__":
    main()
