# Needle tracking

A second USB camera, fixed to the US probe, looks at the ArUco marker on the needle (`DICT_4X4_50`,
id 0, black square 20 mm). From the marker it computes how far the needle was moved along its axis
and its angle to the probe, and from these the needle tip in the probe frame.

- **Zero position.** The first frame with the marker visible is displacement 0: the needle tip must
  then be at the guide (`NEEDLE_GUIDE_IN_PROBE_MM` in `settings.py`). Positive = insertion.
- **Angle.** 0° = straight into the tissue, positive = the tip goes towards the middle of the probe.
- **Marker.** Glued with its x axis along the needle: the direction from the top left to the top
  right corner of the upright marker points to the needle tip.

| File | |
|---|---|
| `needle_displacement.py` | the tracker (`NeedleTracker`); run on a recording it prints displacement and angle per frame |
| `track_needle.py` | tracks the frames of a session folder; step of the live app stage `tracking` |
| `calibrate_needle_angle.py` | calibration of the angle |
| `visualize_needle.py` | shows the needle tracked in a recording (testing without the live app) |
| `calibration/` | camera calibration (640 × 480, focus 50) and `needle_angle.json`; always used, no options |

## In the live app

Phase 2 records the needle camera into `input/camera/needle` (no preview) and runs `track_needle.py`
on the newest frame. The results go to `needle/tracking/needle.csv` of the session, one row per
tracked frame, and the 3D view shows the needle next to the probe. Setup of the camera: main
[README](../README.md#7-needle-camera).

## Calibrating the angle

`calibration/needle_angle.json` is in git and used by default. Repeat the calibration when the needle
camera is mounted differently on the probe.

1. Record the marker with the needle camera (640 × 480, focus 50, autofocus off) with the needle held
   at a known angle, a few seconds per angle. At least two different angles, better 3–5.
2. Put the `.webm` recordings into one folder, e.g. `Needle_tracking/video/angles` (not in git), and
   name each one with its angle in degrees: `35.webm`, `45.webm`, `32.5.webm`; several of the same
   angle: `45_1.webm`, `45_2.webm`.
3. Run the calibration with that folder (from the repository folder):

```powershell
python .\Needle_tracking\calibrate_needle_angle.py .\Needle_tracking\video\angles
```

It prints the computed angle and the error of every recording and **overwrites**
`calibration/needle_angle.json`; the next phase 2 uses the new file. Errors of more than a few
degrees mean a wrong angle in a file name or a camera that moved between the recordings.

## Checking a recording

```powershell
python .\Needle_tracking\visualize_needle.py .\Needle_tracking\video\pos4_1_2026-12-23_14.01.12.webm
```
