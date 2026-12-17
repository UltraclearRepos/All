"""Gamma source estimation of reconstruct_gamma.py: the estimator options of gamma_test.py.

Every value is one gamma_test.py option (named in the comment), set to the default it has when
gamma_test.py runs with no options. Change one here to test it; no code change is needed.
Data collection options of gamma_test.py (--port, --window, --record, ...) are not here: the
measurement window is DETECTOR_WINDOW_S in All/settings.py.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))  # All/settings.py
import settings  # noqa: E402

# --cal: calibration file in cal/ (All/settings.py: changes with the detector).
CAL = settings.GAMMA_CALIBRATION
# --activity: nominal activity of the source [Bq] -> activity prior; None = no prior
# (All/settings.py: changes with the source).
ACTIVITY = settings.GAMMA_ACTIVITY_BQ
# --activity-sigma: width of the activity prior (sigma of ln A).
ACTIVITY_SIGMA = 0.5
# --z-prior: "auto" (off for an M4 calibration, (30, 0.6) otherwise), "none" or (z0 [mm], sigma of ln z).
Z_PRIOR = "auto"
# --no-fov-prior: switch off the working-volume prior.
NO_FOV_PRIOR = False
# --fov-center: centre (x, y) of the working-volume prior [mm]; None = diode centroid (38.5, 21.8).
FOV_CENTER = None
# --fov-probe: centre of the working-volume prior = middle of the US probe face (x0, x1, y0, y1) [mm];
# None = not used (it takes precedence over FOV_CENTER).
FOV_PROBE = None
# --fov-sigma: width of the working-volume prior [mm].
FOV_SIGMA = 30.0
# --exclude: diodes left out, e.g. ["D1"].
EXCLUDE = []
# --no-auto-exclude: keep diodes whose calibration phi is above 10 (otherwise left out).
NO_AUTO_EXCLUDE = False
# --no-tracking: every window on its own; False = each window starts from the previous estimate.
NO_TRACKING = False
# --q-pos: movement of the source between windows [mm/sqrt(s)]; None = 15 with Q_STATIC > 0, else 10.
Q_POS = None
# --q-static: adaptive tracking (stays / moves / jumps) with this movement while it stays
# [mm/sqrt(s)]; 0 = off; None = 2 for an M4 calibration, 0 otherwise.
Q_STATIC = None
# --likelihood: "poisson", "quasi" or "robust".
LIKELIHOOD = "poisson"
# --inflate: factor on the Laplace standard deviation; None = "inflate" of the calibration file
# (2.0 when it has none).
INFLATE = None
