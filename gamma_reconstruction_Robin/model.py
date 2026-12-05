"""Vorwaertsmodelle: erwartete Counts je Diode fuer eine Punktquelle.

lambda_i(s, A) = dt * ( A * eta_i * G_i(s) + b_i )

G_i(s) ist die geometrische Nachweiswahrscheinlichkeit (Anteil der emittierten
Photonen, die im Kristall i wechselwirken). Drei Varianten:

  M0 'point'  : Kristall als Punkt, nur Deckflaeche:  a^2 cos(theta) / (4 pi r^2) * (1-exp(-mu L/cos(theta)))
  M1 'face'   : exakter Raumwinkel der Deckflaeche (Rechteck, analytisch) * Absorption entlang Zentralstrahl
  M2 'volume' : Volumenintegral ueber den Kristall inkl. Seitenflaechen und Selbstabschwaechung
                dP = mu * exp(-mu * l_in) / (4 pi r^2) dV   (l_in = Weg im Kristall bis zum Voxel)

Koordinaten: Deckflaeche der Kristalle bei z = z_top (Default 0), Kristall reicht bis z_top - L.
"""
import numpy as np


class Geometry:
    def __init__(self, geo, model="volume", z_top=0.0, nvox=(5, 5, 6), kappa=1.0, offset=(0.0, 0.0), corr=None,
                 rot=None):
        """kappa: Gewicht der Seitenflaechen-Beitraege (nur model='volume_k'); offset: (dx,dy) der Diodenebene.
        corr: (6, nfeat) Koeffizienten der empirischen Richtungskorrektur je Diode (s. dir_features)."""
        self.corr = None if corr is None else np.asarray(corr, float)
        # rot = (rx, ry, rz) in Grad: Drehung Roboter-/Phantomkoordinaten -> Detektorkoordinaten,
        # um den Schwerpunkt der Dioden. None = keine Drehung.
        self.R = None
        if rot is not None and np.any(np.asarray(rot) != 0):
            rx, ry, rz = np.deg2rad(rot)
            Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
            Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
            Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
            self.R = Rz @ Ry @ Rx
        self.pivot = np.r_[np.asarray(geo["pos"], float)[:, :2].mean(0), 0.0]
        self.det = np.asarray(geo["pos"], float).copy()
        self.det[:, 0] += offset[0]; self.det[:, 1] += offset[1]
        self.kappa = kappa
        self.mu, self.w, self.h, self.L = geo["mu"], geo["w"], geo["h"], geo["L"]
        self.model = model
        self.z_top = z_top
        nx, ny, nz = nvox
        gx = (np.arange(nx) + 0.5) / nx - 0.5
        gy = (np.arange(ny) + 0.5) / ny - 0.5
        gz = -(np.arange(nz) + 0.5) / nz
        X, Y, Z = np.meshgrid(gx * self.w, gy * self.h, gz * self.L, indexing="ij")
        self.vox = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)  # relativ zur Deckflaechenmitte
        self.dV = self.w * self.h * self.L / self.vox.shape[0]

    # ------------------------------------------------------------------
    def G(self, src):
        """src: (M,3) -> (M,6) Nachweiswahrscheinlichkeit je Diode."""
        src = self.to_det(src)
        if self.model == "point":
            G = self._G_point(src)
        elif self.model == "face":
            G = self._G_face(src)
        else:
            G = self._G_volume(src)
        if self.corr is not None:
            F = dir_features(self._rel(src), self.corr.shape[1])      # (M,6,nfeat)
            G = G * np.exp((F * self.corr[None]).sum(-1))
        return G

    def to_det(self, src):
        """Quellkoordinaten (Roboter/Phantom) -> Detektorkoordinaten."""
        src = np.atleast_2d(np.asarray(src, float))
        if self.R is None:
            return src
        return self.pivot + (src - self.pivot) @ self.R.T

    def _rel(self, src):
        top = self.det.copy(); top[:, 2] = self.z_top
        return src[:, None, :] - top[None, :, :]  # (M,6,3) Vektor Kristall->Quelle

    def _G_point(self, src):
        d = self._rel(src)
        r2 = (d ** 2).sum(-1)
        cos = np.clip(d[..., 2] / np.sqrt(r2), 1e-6, 1)
        return self.w * self.h * cos / (4 * np.pi * r2) * (1 - np.exp(-self.mu * self.L / cos))

    def _G_face(self, src):
        d = self._rel(src)
        z = np.maximum(d[..., 2], 1e-6)
        x0, y0 = -d[..., 0], -d[..., 1]  # Rechteckmitte relativ zur Quelle-Projektion

        def F(x, y):
            return np.arctan(x * y / (z * np.sqrt(x * x + y * y + z * z)))

        a, b = self.w / 2, self.h / 2
        omega = (F(x0 + a, y0 + b) - F(x0 - a, y0 + b) - F(x0 + a, y0 - b) + F(x0 - a, y0 - b))
        cos = z / np.sqrt((d ** 2).sum(-1))
        return omega / (4 * np.pi) * (1 - np.exp(-self.mu * self.L / cos))

    def _G_volume(self, src, chunk=4000):
        out = np.empty((len(src), len(self.det)))
        lo = np.array([-self.w / 2, -self.h / 2, -self.L])
        hi = np.array([self.w / 2, self.h / 2, 0.0])
        for k in range(0, len(src), chunk):
            s = src[k:k + chunk]
            top = self.det.copy(); top[:, 2] = self.z_top
            S = s[:, None, None, :] - top[None, :, None, :]           # Quelle rel. Deckflaechenmitte (M,6,1,3)
            V = self.vox[None, None, :, :]                            # Voxel (1,1,K,3)
            D = V - S                                                  # Quelle->Voxel
            r = np.sqrt((D ** 2).sum(-1))
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - S) / D
                t2 = (hi - S) / D
            tt = np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2))
            face = np.argmax(tt, axis=-1)                             # Eintrittsflaeche: 2 = Deckflaeche, sonst Seite
            tmin = np.clip(tt.max(-1), 0, 1)                          # Eintrittsparameter (0=Quelle, 1=Voxel)
            lin = (1 - tmin) * r
            dens = self.mu * np.exp(-self.mu * lin) / (4 * np.pi * r ** 2) * self.dV
            if self.model == "volume_k":
                dens = np.where(face == 2, dens, self.kappa * dens)
            out[k:k + chunk] = dens.sum(-1)
        return out
        return out


def expected(geomG, A, eta, bg, dt):
    """geomG (M,6), A (M,) -> lambda (M,6)."""
    return dt * (np.asarray(A)[:, None] * eta[None, :] * geomG + bg[None, :])


def dir_features(d, nfeat):
    """Merkmale der Einfallsrichtung u = d/|d| (Diode -> Quelle) fuer die Richtungskorrektur.
    nfeat=2: [ux, uy]  (wirkt wie Verkippung/einseitige Abschattung)
    nfeat=5: + [ux^2, ux*uy, uy^2]  (flacher Einfall, ux^2+uy^2 = sin^2(theta))"""
    u = d / np.linalg.norm(d, axis=-1, keepdims=True)
    ux, uy = u[..., 0], u[..., 1]
    f = [ux, uy]
    if nfeat == 3:   # Abstandsterm (Streuanteil / Abweichung vom 1/r^2-Gesetz)
        f += [np.log(np.linalg.norm(d, axis=-1) / 60.0)]
    if nfeat >= 5:
        f += [ux * ux, ux * uy, uy * uy]
    return np.stack(f[:nfeat], -1)
