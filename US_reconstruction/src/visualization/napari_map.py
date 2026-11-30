"""Napari view of one reconstruction in the map frame (axes z, y, x in mm)."""

from pathlib import Path

import numpy as np

from src.visualization.common import load_volume
from src.visualization.qt_environment import prepare_qt_environment


def create_viewer(labels_path, surfaces_dir, show=True):
    prepare_qt_environment()

    import napari

    labels, spacing_zyx = load_volume(labels_path, dtype=np.int32)
    with np.load(labels_path, allow_pickle=True) as data:
        origin_zyx = np.asarray(data["origin_xyz"], dtype=np.float64)[::-1]

    viewer = napari.Viewer(title="Reconstruction (map frame)", ndisplay=3, show=show)
    viewer.add_labels(
        labels,
        name="labels",
        scale=spacing_zyx,
        translate=origin_zyx + 0.5 * np.asarray(spacing_zyx),
        units=("mm", "mm", "mm"),
    )
    for path in sorted(Path(surfaces_dir).glob("class_*_surface.npz")):
        with np.load(path, allow_pickle=True) as data:
            vertices_map = data["verts"] + data["mesh_to_mapping"][:3, 3]
            viewer.add_surface(
                (vertices_map[:, ::-1], data["faces"], data["values"]),  # xyz -> zyx
                name=path.stem,
                opacity=0.6,
                shading="smooth",
                units=("mm", "mm", "mm"),
            )
    viewer.dims.axis_labels = ("z", "y", "x")
    viewer.axes.visible = True
    viewer.scale_bar.visible = True
    return viewer


def show_reconstruction(labels_path, surfaces_dir):
    """Open the window and wait until it is closed."""
    import napari

    create_viewer(labels_path, surfaces_dir)
    print("[NAPARI] close the window to finish")
    napari.run()
