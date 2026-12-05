"""Picture of one gamma result: US surface (transparent) + source in the map frame.

    2 x 2 figure: 3D view and the three orthogonal projections (x-y, x-z, y-z).
    Current source: red dot with its 1-sigma ellipse in the projections; earlier sources: grey
    dots; probe bottom of the measurement: blue triangle.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

MAX_PLOT_FACES = 6000       # faces drawn in the 3D view (matplotlib is slow with full meshes)
MAX_PLOT_VERTICES = 20000   # vertices drawn in the projections
SURFACE_COLORS = {1: "#d9a441", 2: "#8b4fc7"}  # thyroid, nodule
SURFACE_ALPHA_3D = 0.25     # transparency of the surface in the 3D view (0 = invisible)
PADDING_MM = 15.0
PROJECTIONS = (((0, 1), "x-y (top)"), ((0, 2), "x-z"), ((1, 2), "y-z"))
AXIS_NAMES = "xyz"


def load_surfaces(surfaces_dir):
    """Return [(class_id, vertices (N,3) map frame [mm], faces (M,3))] of class_*_surface.npz."""
    surfaces = []
    if surfaces_dir is None:
        return surfaces
    for path in sorted(Path(surfaces_dir).glob("class_*_surface.npz")):
        with np.load(path, allow_pickle=False) as data:
            # Same placement as the napari view: local mesh mm + mesh_to_mapping translation.
            vertices = data["verts"].astype(np.float64) + data["mesh_to_mapping"][:3, 3]
            surfaces.append((int(data["class_id"]), vertices, data["faces"]))
    return surfaces


class SourcePlotter:
    def __init__(self, surfaces_dir):
        self.surfaces = load_surfaces(surfaces_dir)
        generator = np.random.default_rng(0)
        self.plot_faces, self.plot_vertices = [], []
        for class_id, vertices, faces in self.surfaces:
            face_subset = faces[generator.choice(len(faces), min(len(faces), MAX_PLOT_FACES), replace=False)]
            vertex_subset = vertices[generator.choice(len(vertices), min(len(vertices), MAX_PLOT_VERTICES), replace=False)]
            self.plot_faces.append((class_id, vertices[face_subset]))
            self.plot_vertices.append((class_id, vertex_subset))

    def bounds(self, points):
        """Axis limits around the surfaces and the given points, equal size on every axis."""
        clouds = [vertices for _, vertices in self.plot_vertices] + [np.atleast_2d(points)]
        everything = np.vstack(clouds)
        low, high = everything.min(axis=0), everything.max(axis=0)
        centre, half = (low + high) / 2, (high - low).max() / 2 + PADDING_MM
        return centre - half, centre + half

    def save(self, path, source_map, covariance_map, probe_map, earlier_sources, title):
        source_map = np.asarray(source_map, float)
        covariance_map = np.asarray(covariance_map, float)
        earlier = np.asarray(earlier_sources, float).reshape(-1, 3)
        low, high = self.bounds(np.vstack([source_map, probe_map]))

        figure = plt.figure(figsize=(12, 10))
        axes_3d = figure.add_subplot(2, 2, 1, projection="3d")
        for class_id, triangles in self.plot_faces:
            axes_3d.add_collection3d(Poly3DCollection(
                triangles, facecolor=SURFACE_COLORS.get(class_id, "#999999"), edgecolor="none", alpha=SURFACE_ALPHA_3D,
            ))
        for class_id, vertices in self.plot_vertices:
            axes_3d.scatter(*vertices[::4].T, s=0.3, alpha=0.08, color=SURFACE_COLORS.get(class_id, "#999999"),
                            depthshade=False, rasterized=True)
        if len(earlier):
            axes_3d.scatter(*earlier.T, color="#888888", s=8, depthshade=False)
        axes_3d.scatter(*probe_map, color="#2a78d6", marker="^", s=60, depthshade=False)
        axes_3d.scatter(*source_map, color="#d62a2a", s=70, depthshade=False)
        axes_3d.set_xlim(low[0], high[0]); axes_3d.set_ylim(low[1], high[1]); axes_3d.set_zlim(low[2], high[2])
        axes_3d.set_box_aspect((1, 1, 1))
        axes_3d.set_xlabel("x [mm]"); axes_3d.set_ylabel("y [mm]"); axes_3d.set_zlabel("z [mm]")
        axes_3d.set_title("3D (map frame)")

        for panel, ((a, b), name) in enumerate(PROJECTIONS, start=2):
            axes = figure.add_subplot(2, 2, panel)
            for class_id, vertices in self.plot_vertices:
                axes.scatter(vertices[:, a], vertices[:, b], s=0.3, alpha=0.15,
                             color=SURFACE_COLORS.get(class_id, "#999999"), rasterized=True)
            if len(earlier):
                axes.scatter(earlier[:, a], earlier[:, b], color="#888888", s=10, label="earlier sources")
            axes.scatter(probe_map[a], probe_map[b], color="#2a78d6", marker="^", s=60, label="probe bottom")
            axes.scatter(source_map[a], source_map[b], color="#d62a2a", s=60, zorder=5, label="source")
            axes.add_patch(sigma_ellipse(source_map[[a, b]], covariance_map[np.ix_([a, b], [a, b])]))
            axes.set_xlim(low[a], high[a]); axes.set_ylim(low[b], high[b])
            axes.set_aspect("equal")
            axes.set_xlabel(f"{AXIS_NAMES[a]} [mm]"); axes.set_ylabel(f"{AXIS_NAMES[b]} [mm]")
            axes.set_title(name)
            axes.grid(True, alpha=0.3)
            if panel == 2:
                axes.legend(fontsize=8, loc="upper right")

        figure.suptitle(title)
        figure.tight_layout()
        temporary_path = Path(path).with_name(Path(path).stem + ".tmp.png")
        figure.savefig(temporary_path, dpi=100)
        plt.close(figure)
        temporary_path.replace(path)


def sigma_ellipse(centre, covariance_2d):
    """1-sigma ellipse of a 2x2 covariance."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_2d)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
    return Ellipse(centre, 2 * np.sqrt(eigenvalues[1]), 2 * np.sqrt(eigenvalues[0]), angle=angle,
                   fill=False, edgecolor="#d62a2a", linestyle="--", linewidth=1.2)
