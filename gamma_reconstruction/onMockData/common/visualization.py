"""
Shared visualization helpers.
"""

from pathlib import Path

import numpy as np

from common.geometry import EPS


ACTIVITY_COLORBAR_LABEL = "activity per voxel [MBq] (log scale)"
DEFAULT_PHOTON_YIELD = 0.885  # Tc-99m 140 keV; used only if the dataset does not store photon_yield.


def activity_to_mbq(activity, dataset):
    """
    Convert voxel activity from photons emitted per measurement to MBq.

    MBq = photons_per_measurement / (measurement_duration_seconds * 1e6 * photon_yield)
    """
    duration = float(dataset.get("measurement_duration_seconds", 1.0))
    photon_yield = float(dataset.get("photon_yield", DEFAULT_PHOTON_YIELD))
    return np.asarray(activity, dtype=float) / (duration * 1e6 * photon_yield)


def activity_color_mapping(values_mbq, limits_mbq=None):
    """
    Return (color_values, LogNorm) for a scatter colored by activity in MBq.

    limits_mbq=(vmin, vmax) keeps the same color scale across frames. Values
    below vmin are clipped to vmin so they stay visible on the log scale.
    """
    from matplotlib.colors import LogNorm

    values_mbq = np.asarray(values_mbq, dtype=float)
    if limits_mbq is not None:
        vmin, vmax = float(limits_mbq[0]), float(limits_mbq[1])
    else:
        positive = values_mbq[values_mbq > 0.0]
        if positive.size == 0:
            vmin, vmax = 1e-12, 1.0
        else:
            vmin, vmax = float(np.min(positive)), float(np.max(positive))
    vmin = max(vmin, 1e-12)
    if vmax <= vmin:
        vmax = vmin * 10.0
    return np.clip(values_mbq, vmin, None), LogNorm(vmin=vmin, vmax=vmax)


def set_equal_3d_axes(ax, points, margin=0.15):
    """
    Make 3D axes use the same visual scale on X, Y and Z.

    Without this, matplotlib often distorts the geometry.
    """
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    half_range = 0.5 * np.max(maxs - mins)

    if half_range < EPS:
        half_range = 1.0

    half_range *= 1.0 + margin

    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)


def set_3d_axis_limits(ax, axis_limits):
    """Set fixed 3D axis limits from ((xmin, xmax), (ymin, ymax), (zmin, zmax))."""
    x_limits, y_limits, z_limits = axis_limits
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.set_zlim(*z_limits)


def finalize_figure(fig, save_path=None, show=False):
    """Save figure to file and optionally display it."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")

    if show:
        import matplotlib.pyplot as plt

        plt.show()

    import matplotlib.pyplot as plt

    plt.close(fig)
