"""3D reconstruction of the posed US segmentation and its surfaces (map frame).

    <input-dir>/labels.h5  ->  <output-dir>/thyroid_labels.npz, volumes.json
                               <output-dir>/surfaces/class_<id>_surface.npz/.obj, summary.json

Settings: config_orchestrator.py.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from config_orchestrator import ISO_CLASSES, SHOW_NAPARI, VOXEL_SIZE
from src.isosurface_extraction.extract import extract_surfaces_from_labels, load_labels
from src.reconstruction.runner import reconstruct_segmentation_file
from src.reconstruction.volumes import save_volumes

INPUT_FILENAME = "labels.h5"            # output of attach_poses.py
OUTPUT_FILENAME = "thyroid_labels.npz"  # volume (Dz,Dy,Dx) 0/1/2, voxel_size, origin_xyz (map frame)
VOLUMES_FILENAME = "volumes.json"       # thyroid_with_nodules_ml, nodules_ml (segmentation tasks run)
SURFACES_DIRNAME = "surfaces"           # one mesh per class (1 thyroid, 2 nodule); vertices in local
                                        # index*spacing mm, mesh_to_mapping moves them to the map frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-viewer", action="store_true",
                        help="Do not open the napari window (SHOW_NAPARI), e.g. when live_session shows the result.")
    arguments = parser.parse_args()

    labels_path = reconstruct_segmentation_file(
        arguments.input_dir / INPUT_FILENAME,
        arguments.output_dir / OUTPUT_FILENAME,
        voxel=VOXEL_SIZE,
    )
    labels, spacing_zyx = load_labels(labels_path)
    save_volumes(labels, spacing_zyx, arguments.output_dir / VOLUMES_FILENAME)
    del labels
    surfaces_dir = arguments.output_dir / SURFACES_DIRNAME
    extract_surfaces_from_labels(labels_path, surfaces_dir, ISO_CLASSES)
    if SHOW_NAPARI and not arguments.no_viewer:
        from src.visualization.napari_map import show_reconstruction

        show_reconstruction(labels_path, surfaces_dir)


if __name__ == "__main__":
    main()
