
import unittest

import numpy as np
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from networks import UNet3D
from xai import gradcam_3d


class GradCAMTests(unittest.TestCase):

    def test_gradcam_output_shape_and_range(self):
        torch.manual_seed(42)

        model = UNet3D(channels=4, base=8, dropout=0.1)
        images = np.random.default_rng(42).normal(
            size=(32, 4, 32, 32)
        ).astype(np.float32)

        heatmap = gradcam_3d(
            model,
            images,
            torch.device("cpu"),
            patch=(32, 32, 32),
            channels=(0, 1, 2, 3),
            target_class=3
        )

        self.assertEqual(heatmap.shape, (32, 32, 32))
        self.assertTrue(np.isfinite(heatmap).all())
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)
        self.assertGreater(float(heatmap.max()), 0.0)

    def test_invalid_target_class(self):
        model = UNet3D(channels=4, base=8)
        images = np.zeros((16, 4, 16, 16), dtype=np.float32)

        with self.assertRaises(ValueError):
            gradcam_3d(
                model,
                images,
                torch.device("cpu"),
                patch=(16, 16, 16),
                channels=(0, 1, 2, 3),
                target_class=4
            )


if __name__ == "__main__":
    unittest.main()
