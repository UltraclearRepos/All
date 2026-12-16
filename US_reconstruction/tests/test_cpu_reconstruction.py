import unittest

import numpy as np

import config_orchestrator

config_orchestrator.DEVICE = "cpu"  # before mask_postprocessing selects its device

from src.reconstruction.mask_postprocessing import postprocess_segmentation_labels
from src.reconstruction.vnn import voxel_nearest_reconstruct_torch


class CpuReconstructionTests(unittest.TestCase):
    def test_postprocessing_keeps_nodules_inside_largest_thyroid(self):
        labels = np.zeros((12, 12, 12), dtype=np.uint16)
        labels[2:9, 2:9, 2:9] = 1
        labels[4:6, 4:6, 4:6] = 2
        labels[10, 10, 10] = 2

        result, report = postprocess_segmentation_labels(
            labels, (1, 1, 1), closing_radius_mm=1,
            smoothing_sigma_mm=0, nodule_smoothing_sigma_mm=0,
        )

        self.assertEqual(result[4, 4, 4], 2)
        self.assertEqual(result[10, 10, 10], 0)
        self.assertEqual(result[3, 3, 3], 1)
        self.assertEqual([item["backend"] for item in report], ["scipy", "scipy"])
        self.assertEqual(report[1]["voxels_outside_thyroid_removed"], 1)
        self.assertEqual(labels[10, 10, 10], 2)

    def test_smoothing_preserves_tiny_thyroid_if_threshold_erases_it(self):
        labels = np.zeros((5, 5, 5), dtype=np.uint8)
        labels[2, 2, 2] = 1
        result, report = postprocess_segmentation_labels(
            labels, (1, 1, 1), closing_radius_mm=0, smoothing_sigma_mm=1,
        )
        self.assertEqual(result.sum(), 1)
        self.assertTrue(report[0]["smoothing_fallback"])

    def test_voxel_reconstruction_runs_on_cpu(self):
        volume, weights, _, _ = voxel_nearest_reconstruct_torch(
            img=np.ones((1, 4, 4), dtype=np.uint8),
            Ts=np.eye(4, dtype=np.float32)[None],
            sx=1, sy=1, origin=None, voxel=(1, 1, 1),
            device_str="cpu", center=False,
        )
        self.assertGreater(weights.sum(), 0)
        np.testing.assert_array_equal(volume, weights)


if __name__ == "__main__":
    unittest.main()
