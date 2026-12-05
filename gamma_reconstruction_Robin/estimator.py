"""Maximum-a-posteriori-Schaetzer fuer Position (x, y, z) und Aktivitaet A einer Punktquelle.

Parameter theta = (x, y, z, a) mit a = ln A.
Negative Log-Posterior:  NLP(theta) = NLL(c | lambda(theta)) + NLPrior(theta)

Likelihoods
  'poisson' : sum_i (lambda_i - c_i ln lambda_i)
  'quasi'   : Poisson-NLL / phi_i   (phi_i = kalibrierter Dispersionsfaktor, Fano > 1)
  'nb'      : negative Binomialverteilung, Var = fano*lambda + (sigma_m*lambda)^2
              -> rechnet den Modellfehler sigma_m ein: Dioden mit vielen Counts werden nicht uebergewichtet
  'robust'  : Student-t (nu=4) auf Anscombe-Residuen r_i = 2(sqrt(c+3/8) - sqrt(lambda+3/8)) / sqrt(phi_i)
              -> einzelne defekte/rauschende Dioden verlieren Einfluss

Priors (kombinierbar)
  Box (immer):  x in [-20,125], y in [-25,75], z in [3,130] mm
  'A'      : ln A ~ N(ln A0, sA)
  'z'      : ln z ~ N(ln z0, sz)
  'xy'     : x,y ~ N(Schwerpunkt der Dioden, sxy)  (Arbeitsvolumen / Sichtfeld der Sonde)
  Tracking : theta_k ~ N(theta_{k-1}, P_{k-1} + Q)  (Laplace-Approximation, rekursiv)
             optional robust als Mischung (1-rho) N(...) + rho * flach  -> erlaubt Spruenge

Ablauf je Frame: (1) Gitter-Suche mit profiliertem a (Newton), (2) L-BFGS-B ab den besten
Gitterpunkten (+ Tracking-Mittelwert), (3) bestes Optimum = MAP; optional Laplace-Kovarianz.
"""
import numpy as np
from scipy.optimize import minimize
from model import Geometry

BOX = np.array([[-20.0, 125.0], [-25.0, 75.0], [3.0, 130.0], [np.log(1e3), np.log(1e9)]])


class MAPEstimator:
    def __init__(self, geo, cal, dt, likelihood="poisson", prior_A=None, prior_z=None,
                 use=None, grid_step=(5.0, 5.0, 4.0), nstarts=3, prior_xy=None, sm_scale=1.0):
        self.g = Geometry(geo, cal["model"], **cal["geom"])
        self.eta, self.b, self.phi = cal["eta"], cal["b"], cal["phi"]
        self.dt = dt
        self.lik = likelihood
        self.prior_A, self.prior_z = prior_A, prior_z
        # Arbeitsvolumen-Prior: (cx, cy, sigma) -> x,y ~ N(c, sigma^2); None = aus
        self.prior_xy = prior_xy
        self.w = np.ones(6) if use is None else np.array([1.0 if i in use else 0.0 for i in range(6)])
        if likelihood in ("quasi", "robust"):
            self.wl = self.w / self.phi
        else:
            self.wl = self.w.copy()
        if likelihood == "nb":
            # Var = fano*lambda + (sigma_m*lambda)^2  ->  NB mit k = fano/sigma_m^2, NLL/fano
            fano = np.asarray(cal.get("fano", np.ones(6)), float)
            self.kk = fano / (cal["sigma_m"] * sm_scale) ** 2
            self.wl = self.w / fano
        self.nstarts = nstarts
        xs = np.arange(BOX[0, 0], BOX[0, 1] + 1e-9, grid_step[0])
        ys = np.arange(BOX[1, 0], BOX[1, 1] + 1e-9, grid_step[1])
        zs = np.arange(4.0, BOX[2, 1] + 1e-9, grid_step[2])
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        self.grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        self.Ggrid = self.g.G(self.grid) * self.eta  # (M,6) inkl. Effizienz
        self.tracker = None

    # ---------------------------------------------------------------- Bausteine (vektorisiert)
    def lam_b(self, TH):
        """TH (n,4) -> lambda (n,6)."""
        Ge = self.g.G(TH[:, :3]) * self.eta
        return self.dt * (np.exp(TH[:, 3:4]) * Ge + self.b)

    def lam(self, theta):
        return self.lam_b(np.asarray(theta, float)[None])[0]

    def nll_b(self, c, L):
        if self.lik == "robust":
            r = 2 * (np.sqrt(c + 0.375) - np.sqrt(L + 0.375)) / np.sqrt(self.phi)
            nu = 4.0
            return (self.w * 0.5 * (nu + 1) * np.log1p(r * r / nu)).sum(-1)
        if self.lik == "nb":
            k = self.kk
            return (-self.wl * (c * np.log(L / (L + k)) + k * np.log(k / (L + k)))).sum(-1)
        return (self.wl * (L - c * np.log(L))).sum(-1)

    def nll(self, c, lam):
        return float(self.nll_b(c, lam[None])[0])

    def nlprior_b(self, TH, track=None):
        p = np.zeros(len(TH))
        if self.prior_A is not None:
            m, s = self.prior_A
            p += 0.5 * ((TH[:, 3] - np.log(m)) / s) ** 2
        if self.prior_z is not None:
            m, s = self.prior_z
            p += 0.5 * ((np.log(TH[:, 2]) - np.log(m)) / s) ** 2
        if self.prior_xy is not None:
            cx, cy, sxy = self.prior_xy
            p += 0.5 * ((TH[:, 0] - cx) ** 2 + (TH[:, 1] - cy) ** 2) / sxy ** 2
        if track is not None:
            mt, Si = track
            d = TH - mt
            p += 0.5 * np.einsum("ij,jk,ik->i", d, Si, d)
        return p

    def nlprior_static(self, theta):
        return float(self.nlprior_b(np.asarray(theta)[None])[0])

    def nlp_b(self, TH, c, track=None):
        return self.nll_b(c, self.lam_b(TH)) + self.nlprior_b(TH, track)

    def nlp(self, theta, c, track=None):
        return float(self.nlp_b(np.asarray(theta, float)[None], c, track)[0])

    # ---------------------------------------------------------------- Gitter
    def grid_stage(self, c, track=None):
        """Profil ueber a per Newton (Poisson-/Quasi-NLL + A-Prior), liefert NLP je Gitterpunkt."""
        Ge = self.Ggrid * self.dt
        bb = self.b * self.dt
        wl = self.wl if self.lik != "robust" else self.w / self.phi
        num = (wl * np.maximum(c - bb, 0.5)).sum()
        a = np.log(num / (Ge * wl).sum(1))
        Am = sA2 = None
        if self.prior_A is not None:
            Am, sA = np.log(self.prior_A[0]), self.prior_A[1]; sA2 = sA * sA
        if track is not None:
            mt, Sit = track
            # Randverteilung von a unter Tracking-Prior (approx. ueber Diagonal-Precision)
            at, ia = mt[3], Sit[3, 3]
        for _ in range(8):
            e = np.exp(a)[:, None]
            lam = e * Ge + bb
            if self.lik == "nb":
                kk = self.kk
                g1 = (wl * (-c / lam + (c + kk) / (lam + kk)) * e * Ge).sum(1)
                h1 = (wl / (lam + lam * lam / kk) * (e * Ge) ** 2).sum(1) + 1e-12
            else:
                g1 = (wl * (1 - c / lam) * e * Ge).sum(1)
                h1 = (wl * (c * bb / lam ** 2) * e * Ge).sum(1) + 1e-12
            if Am is not None:
                g1 += (a - Am) / sA2; h1 += 1 / sA2
            if track is not None:
                g1 += ia * (a - at); h1 += ia
            a = np.clip(a - g1 / np.maximum(h1, 1e-9), BOX[3, 0], BOX[3, 1])
        lam = np.exp(a)[:, None] * Ge + bb
        f = self.nll_b(c, lam) if self.lik == "nb" else (wl * (lam - c * np.log(lam))).sum(1)
        if Am is not None:
            f += 0.5 * (a - Am) ** 2 / sA2
        if self.prior_z is not None:
            f += 0.5 * ((np.log(self.grid[:, 2]) - np.log(self.prior_z[0])) / self.prior_z[1]) ** 2
        if self.prior_xy is not None:
            cx, cy, sxy = self.prior_xy
            f += 0.5 * ((self.grid[:, 0] - cx) ** 2 + (self.grid[:, 1] - cy) ** 2) / sxy ** 2
        th = np.column_stack([self.grid, a])
        if track is not None:
            d = th - mt
            f += 0.5 * np.einsum("ij,jk,ik->i", d, Sit, d)
        return th, f

    def _starts(self, th, f, k):
        order = np.argsort(f)
        out = [th[order[0]]]
        for j in order[1:]:
            if len(out) >= k:
                break
            if all(np.linalg.norm(th[j, :3] - o[:3]) > 15.0 for o in out):
                out.append(th[j])
        return out

    def _dnll_dlam(self, c, lam):
        """Ableitung der NLL nach lambda und Gauss-Newton-Gewicht (Fisher) je Diode."""
        if self.lik == "robust":
            nu = 4.0
            sq = np.sqrt(lam + 0.375); sp = np.sqrt(self.phi)
            r = 2 * (np.sqrt(c + 0.375) - sq) / sp
            dr = -1.0 / (sq * sp)
            psi = self.w * (nu + 1) * r / (nu + r * r)
            g = psi * dr
            W = self.w * (nu + 1) / (nu + r * r) * dr * dr
            return g, W
        if self.lik == "nb":
            k = self.kk
            return self.wl * (-c / lam + (c + k) / (lam + k)), self.wl / (lam + lam * lam / k)
        return self.wl * (1 - c / lam), self.wl / lam

    def _refine(self, c, x0, track, iters=80):
        """Levenberg-Marquardt / Fisher-Scoring. Jacobi von lambda per Vorwaertsdifferenz (1 G-Aufruf)."""
        hstep = np.array([1e-3, 1e-3, 1e-3, 1e-5])
        E = np.vstack([np.zeros(4), np.diag(hstep)])
        x = np.clip(np.asarray(x0, float), BOX[:, 0] + 1e-3, BOX[:, 1] - 1e-3)
        mu = 1e-3
        L = self.lam_b(x + E)
        f = self.nll_b(c, L[:1])[0] + self.nlprior_b(x[None], track)[0]
        for _ in range(iters):
            J = (L[1:] - L[0]) / hstep[:, None]          # (4,6)
            g_l, W = self._dnll_dlam(c, L[0])
            g = J @ g_l
            H = (J * W) @ J.T
            # Prior: Gradient/Hesse numerisch (kein G-Aufruf noetig)
            P = self.nlprior_b(np.vstack([x, x + np.diag(hstep), x - np.diag(hstep)]), track)
            g += (P[1:5] - P[5:9]) / (2 * hstep)
            H += np.diag((P[1:5] - 2 * P[0] + P[5:9]) / hstep ** 2)
            improved = False
            for _k in range(8):
                D = np.diag(np.diag(H)) * mu + np.eye(4) * 1e-12
                step = -np.linalg.solve(H + D, g)
                xn = np.clip(x + step, BOX[:, 0] + 1e-3, BOX[:, 1] - 1e-3)
                Ln = self.lam_b(xn + E)
                fn = self.nll_b(c, Ln[:1])[0] + self.nlprior_b(xn[None], track)[0]
                if fn < f:
                    improved = True
                    conv = (f - fn) < 1e-7 and np.all(np.abs(xn - x) < [1e-2, 1e-2, 1e-2, 1e-4])
                    x, f, L = xn, fn, Ln
                    mu = max(mu / 5, 1e-7)
                    break
                mu *= 10
            if not improved or conv:
                break
        return x, float(f)

    def hessian(self, theta, c, track=None):
        h = np.array([0.3, 0.3, 0.3, 0.01])
        n = 4; I = np.eye(n) * h
        pts = [np.zeros(n)]
        for i in range(n):
            pts += [I[i], -I[i]]
        for i in range(n):
            for j in range(i + 1, n):
                pts += [I[i] + I[j], I[i] - I[j], -I[i] + I[j], -I[i] - I[j]]
        F = self.nlp_b(theta + np.array(pts), c, track)
        H = np.zeros((n, n)); f0 = F[0]; k = 1
        for i in range(n):
            H[i, i] = (F[k] - 2 * f0 + F[k + 1]) / h[i] ** 2; k += 2
        for i in range(n):
            for j in range(i + 1, n):
                H[i, j] = H[j, i] = (F[k] - F[k + 1] - F[k + 2] + F[k + 3]) / (4 * h[i] * h[j]); k += 4
        w, V = np.linalg.eigh(H)
        if w.min() <= 1e-9 * max(w.max(), 1e-12):
            # Finite Differenzen entlang des flachen z-A-Kamms koennen einen leicht negativen
            # Eigenwert liefern (gemessen: ca. 12 % der Frames, V2 0,5 s). Klemmen auf 1e-6
            # wuerde sigma ~ 1000 mm vortaeuschen -> stattdessen Fisher-Information (immer PSD).
            return self.fisher(theta, c, track)
        return V @ np.diag(np.maximum(w, 1e-6)) @ V.T

    def fisher(self, theta, c, track=None):
        """Gauss-Newton-/Fisher-Naeherung der Hesse-Matrix (positiv semidefinit)."""
        hstep = np.array([1e-3, 1e-3, 1e-3, 1e-5])
        L = self.lam_b(theta + np.vstack([np.zeros(4), np.diag(hstep)]))
        J = (L[1:] - L[0]) / hstep[:, None]
        _, W = self._dnll_dlam(c, L[0])
        H = (J * W) @ J.T
        P = self.nlprior_b(np.vstack([theta, theta + np.diag(hstep), theta - np.diag(hstep)]), track)
        H += np.diag(np.maximum((P[1:5] - 2 * P[0] + P[5:9]) / hstep ** 2, 0.0))
        if track is not None:
            H += track[1] - np.diag(np.diag(track[1]))  # Nebendiagonalen des Tracking-Priors
        w, V = np.linalg.eigh(H)
        return V @ np.diag(np.maximum(w, 1e-6)) @ V.T

    # ---------------------------------------------------------------- statisch
    def estimate(self, c, track=None, extra_starts=()):
        c = np.asarray(c, float)
        th, f = self.grid_stage(c, track)
        best = (None, np.inf)
        for x0 in list(self._starts(th, f, self.nstarts)) + list(extra_starts):
            x, v = self._refine(c, x0, track)
            if v < best[1]:
                best = (x, v)
        return best

    # ---------------------------------------------------------------- Tracking
    def reset_tracker(self):
        self.tracker = None

    def track(self, c, q_pos=10.0, q_a=0.05, rho=None, q_static=None, w_static=0.7):
        """Ein Tracking-Schritt. q_pos [mm/sqrt(s)], q_a [1/sqrt(s)] Random-Walk-Intensitaet.
        rho=None: rein Gaussscher Tracking-Prior; rho in (0,1): Mischung mit flachem Prior.
        q_static: adaptives Tracking mit drei Hypothesen (erfordert rho):
            'steht'   N(m, P + Q(q_static))   Gewicht (1-rho)*w_static
            'bewegt'  N(m, P + Q(q_pos))      Gewicht (1-rho)*(1-w_static)
            'springt' flach                   Gewicht rho"""
        c = np.asarray(c, float)
        if self.tracker is None:
            x, v = self.estimate(c)
            P = np.linalg.inv(self.hessian(x, c))
            self.tracker = (x, P)
            return x
        m, P = self.tracker
        if q_static is not None:
            return self._track_adaptive(c, m, P, q_pos, q_a, rho if rho is not None else 0.05, q_static, w_static)
        Q = np.diag([q_pos ** 2 * self.dt] * 3 + [q_a ** 2 * self.dt])
        S = P + Q
        Si = np.linalg.inv(S)
        xg, vg = self.estimate(c, track=(m, Si), extra_starts=[m])
        if rho is None:
            x, comp = xg, (m, Si)
        else:
            xf, vf = self.estimate(c)
            # NLP unter Mischprior fuer beide Kandidaten
            vol = np.prod(BOX[:, 1] - BOX[:, 0])
            lognorm = -0.5 * np.linalg.slogdet(2 * np.pi * S)[1]

            def mix(xx):
                d = xx - m
                lg = np.log(1 - rho) + lognorm - 0.5 * d @ Si @ d
                lf = np.log(rho) - np.log(vol)
                return self.nll(c, self.lam(xx)) + self.nlprior_static(xx) - np.logaddexp(lg, lf)

            if mix(xf) < mix(xg):
                x, comp = xf, None
            else:
                x, comp = xg, (m, Si)
        H = self.hessian(x, c, comp)
        self.tracker = (x, np.linalg.inv(H))
        return x


    def _track_adaptive(self, c, m, P, q_move, q_a, rho, q_static, w_static):
        comps = []
        for q, w in ((q_static, (1 - rho) * w_static), (q_move, (1 - rho) * (1 - w_static))):
            S = P + np.diag([q * q * self.dt] * 3 + [q_a * q_a * self.dt])
            Si = np.linalg.inv(S)
            comps.append((np.log(w) - 0.5 * np.linalg.slogdet(2 * np.pi * S)[1], Si))
        lf = np.log(rho) - np.log(np.prod(BOX[:, 1] - BOX[:, 0]))
        xf, _ = self.estimate(c)                               # globale Suche (Hypothese 'springt')
        cands = [xf]
        for _, Si in comps:                                     # lokale MAPs je Gauss-Hypothese
            best = (None, np.inf)
            for x0 in (m, xf):
                x, v = self._refine(c, x0, (m, Si))
                if v < best[1]:
                    best = (x, v)
            cands.append(best[0])

        def logs(xx):
            d = xx - m
            return np.array([lw - 0.5 * d @ Si @ d for lw, Si in comps] + [lf])

        def mix(xx):
            return self.nll(c, self.lam(xx)) + self.nlprior_static(xx) - np.logaddexp.reduce(logs(xx))

        x = min(cands, key=mix)
        j = int(np.argmax(logs(x)))                             # dominante Hypothese am MAP
        comp = None if j == 2 else (m, comps[j][1])
        self.last_mode = ("steht", "bewegt", "springt")[j]
        self.tracker = (x, np.linalg.inv(self.hessian(x, c, comp)))
        return x
