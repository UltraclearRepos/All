"""Folder layout and file formats shared with All/orchestrator (one place for both tools)."""

import ast
import sys
from pathlib import Path

ORCHESTRATOR_DIR = Path(__file__).resolve().parents[1] / "orchestrator"
sys.path.insert(0, str(ORCHESTRATOR_DIR))

from run_session_online import (  # noqa: E402
    CAMERA_MAPPING_DIR,
    CAMERA_NEEDLE_DIR,
    CAMERA_TRACKING_DIR,
    DATA_DIR,
    DETECTOR_DIR,
    FINISHED_MARKER,
    GAMMA_DIR,
    GAMMA_SCRIPT,
    LOGS_DIR,
    MAPPING_DIR,
    NEEDLE_DIR,
    TRACKING_DIR,
    US_MAPPING_DIR,
    US_TRACKING_DIR,
    US_RECONSTRUCTION_DIR,
    OnlineSession,
)
from run_session_online import say as print_line  # noqa: E402  "[name] text" to the terminal, thread-safe
from unpack_common import FrameWriter  # noqa: E402
from unpack_detector import DETECTOR_COUNT  # noqa: E402
from unpack_us import crop_sides as crop_us_sides  # noqa: E402


def script_constant(script, name):
    """Value of a top-level NAME = <literal> of a script, read without running (importing) it."""
    for node in ast.parse(Path(script).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {script}")


# A measurement needs a valid pose this close to the middle of its window, else gamma skips it.
GAMMA_MAX_POSE_GAP_S = script_constant(GAMMA_SCRIPT, "MAX_POSE_GAP_S")

__all__ = [
    "CAMERA_MAPPING_DIR", "CAMERA_NEEDLE_DIR", "CAMERA_TRACKING_DIR", "DATA_DIR", "DETECTOR_DIR", "FINISHED_MARKER",
    "GAMMA_DIR", "LOGS_DIR", "MAPPING_DIR", "NEEDLE_DIR", "TRACKING_DIR", "US_MAPPING_DIR", "US_TRACKING_DIR",
    "US_RECONSTRUCTION_DIR",
    "OnlineSession", "FrameWriter", "DETECTOR_COUNT", "crop_us_sides", "ORCHESTRATOR_DIR",
    "GAMMA_MAX_POSE_GAP_S", "print_line",
]
