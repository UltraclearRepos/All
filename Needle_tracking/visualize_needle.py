"""Shows the needle tracked in a recording: the video, the displacement over time and a schematic US probe.

Only the displacement and the angle are measured; the probe, the guide and the needle length are
for display only.

    python visualize_needle.py video/pos4_1_2026-12-23_14.01.12.webm
    python visualize_needle.py video/pos4_1_2026-12-23_14.01.12.webm --save results

Keys: space = pause, q or Esc = quit.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from needle_displacement import GUIDE_IN_PROBE_MM, MARKER_LENGTH_MM, NeedleTracker, needle_in_probe, read_video

# --- Schematic [mm]: x along the probe face, y into the tissue ------------------------------------
GUIDE_MM = GUIDE_IN_PROBE_MM[:2]  # guide; the tip is here in the first frame
NEEDLE_LENGTH_MM = 120.0  # only for drawing the top of the needle
US_DEPTH_MM = 70

# --- Layout [px] ----------------------------------------------------------------------------------
VIDEO_SIZE = (720, 540)
VIDEO_MARGIN = 120  # at both sides of the video
PLOT_WIDTH, PLOT_HEIGHT = VIDEO_SIZE[0] + 2 * VIDEO_MARGIN, 220
PROBE_WIDTH = 640
HEIGHT = VIDEO_SIZE[1] + PLOT_HEIGHT
PX_PER_MM = 3.6
ORIGIN_PX = np.array([230.0, 440.0])  # middle of the probe face

BACKGROUND = (28, 22, 18)
BODY = (225, 213, 203)
FACE = (248, 189, 56)
GRID = (75, 65, 55)
TEXT = (235, 235, 235)
GRAY = (150, 140, 130)
NEEDLE = (80, 200, 255)
LOST = (80, 80, 240)


def put_text(image, text, position, color=TEXT, scale=0.55, thickness=1):
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def to_px(point_mm):
    return tuple(int(v) for v in np.round(ORIGIN_PX + np.asarray(point_mm) * PX_PER_MM))


def needle_points(state):
    """Top of the needle, its tip and its direction on the schematic."""
    tip, direction = (vector[:2] for vector in needle_in_probe(state))
    return tip - direction * NEEDLE_LENGTH_MM, tip, direction


def draw_probe(first, last, visible):
    """Schematic probe with the needle in its first (gray) and last known state."""
    panel = np.full((HEIGHT, PROBE_WIDTH, 3), BACKGROUND, np.uint8)

    for depth in range(0, US_DEPTH_MM + 1, 10):
        left = to_px((-19, depth))
        cv2.line(panel, left, to_px((19, depth)), GRID, 1)
        put_text(panel, f"{depth}", (left[0] - 28, left[1] + 4), GRAY, 0.4)
    cv2.rectangle(panel, to_px((-19, 0)), to_px((19, US_DEPTH_MM)), GRID, 1)

    cv2.rectangle(panel, to_px((-12, -74)), to_px((12, -14)), BODY, -1)  # handle
    cv2.rectangle(panel, to_px((-20, -14)), to_px((20, 0)), BODY, -1)    # head
    cv2.rectangle(panel, to_px((-19, -1)), to_px((19, 0)), FACE, -1)     # transducer face
    cv2.line(panel, to_px((20 * np.sign(GUIDE_MM[0]), GUIDE_MM[1])), to_px(GUIDE_MM), GRAY, 6)

    if last is not None:
        color = NEEDLE if visible else LOST
        top, tip, _ = needle_points(first)
        cv2.line(panel, to_px(top), to_px(tip), GRAY, 1, cv2.LINE_AA)

        top, tip, along = needle_points(last)
        cv2.line(panel, to_px(top), to_px(tip), color, 3, cv2.LINE_AA)
        across = np.array([-along[1], along[0]])
        marker = np.array([to_px(top + (along * a + across * b) * MARKER_LENGTH_MM / 2)
                           for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        cv2.fillPoly(panel, [marker], (245, 245, 245), cv2.LINE_AA)
        cv2.polylines(panel, [marker], True, color, 2, cv2.LINE_AA)
        cv2.circle(panel, to_px(tip), 5, color, -1, cv2.LINE_AA)

        put_text(panel, f"displacement: {last.displacement_mm:+.1f} mm", (16, 34), color, 0.75, 2)
        put_text(panel, f"angle: {last.angle_deg:.1f} deg", (16, 62))
    if not visible:
        put_text(panel, "marker not visible", (16, 88), LOST)
    cv2.circle(panel, to_px(GUIDE_MM), 7, GRAY, -1, cv2.LINE_AA)
    put_text(panel, "gray: initial position", (16, HEIGHT - 16), GRAY, 0.45)
    return panel


def draw_video(frame, state):
    image = cv2.resize(frame, VIDEO_SIZE, interpolation=cv2.INTER_AREA)
    if state is not None:
        corners = np.round(state.corners * VIDEO_SIZE[0] / frame.shape[1]).astype(np.int32)
        cv2.polylines(image, [corners], True, (0, 255, 0), 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(image, 0, 0, VIDEO_MARGIN, VIDEO_MARGIN, cv2.BORDER_CONSTANT, value=BACKGROUND)


def draw_plot(times, displacements):
    """Displacement over time; None = marker not visible, a gap in the line."""
    plot = np.full((PLOT_HEIGHT, PLOT_WIDTH, 3), BACKGROUND, np.uint8)
    left, right, top, bottom = 60, PLOT_WIDTH - 20, 30, PLOT_HEIGHT - 28
    seen = [d for d in displacements if d is not None]
    low = min([-5.0] + [d - 2 for d in seen])
    high = max([20.0] + [d + 2 for d in seen])
    end = max(10.0, times[-1])

    def row(value):
        return int(bottom - (value - low) / (high - low) * (bottom - top))

    step = 10 if high - low < 60 else 20
    for value in range(int(np.ceil(low / step)) * step, int(high) + 1, step):
        cv2.line(plot, (left, row(value)), (right, row(value)), GRAY if value == 0 else GRID, 1)
        put_text(plot, f"{value}", (18, row(value) + 4), GRAY, 0.4)
    put_text(plot, "displacement [mm]", (left, 18), GRAY, 0.45)
    put_text(plot, f"{times[-1]:.1f} s", (right - 50, PLOT_HEIGHT - 8), GRAY, 0.45)

    points = [None if d is None else (int(left + t / end * (right - left)), row(d))
              for t, d in zip(times, displacements)]
    for a, b in zip(points, points[1:]):
        if a and b:
            cv2.line(plot, a, b, NEEDLE, 2, cv2.LINE_AA)
    if points[-1]:
        cv2.circle(plot, points[-1], 4, NEEDLE, -1, cv2.LINE_AA)
    return plot


def draw_frames(video):
    """Yield (time [s], image) for every frame of the recording."""
    tracker = NeedleTracker()
    times, displacements = [], []
    first = last = None
    for time_s, frame in read_video(video):
        state = tracker.update(frame)
        first = first or state
        last = state or last
        times.append(time_s)
        displacements.append(state.displacement_mm if state else None)
        yield time_s, np.hstack([np.vstack([draw_video(frame, state), draw_plot(times, displacements)]),
                                 draw_probe(first, last, state is not None)])


def show(video):
    start = time.perf_counter()
    for time_s, image in draw_frames(video):
        cv2.imshow("Needle", image)
        wait_ms = int((time_s - (time.perf_counter() - start)) * 1000)  # original speed
        key = cv2.waitKey(max(1, wait_ms)) & 0xFF
        if key == ord(" "):
            paused = time.perf_counter()
            key = cv2.waitKey(0) & 0xFF
            start += time.perf_counter() - paused
        if key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


def save(video, folder):
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{video.stem}.mp4"
    size = (PLOT_WIDTH + PROBE_WIDTH, HEIGHT)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
    for _, image in draw_frames(video):
        writer.write(image)
    writer.release()
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description="Show the tracked needle on a schematic US probe.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--save", type=Path, metavar="FOLDER",
                        help="write FOLDER/<video name>.mp4 instead of opening a window")
    args = parser.parse_args()

    if args.save:
        save(args.video, args.save)
    else:
        show(args.video)


if __name__ == "__main__":
    main()
