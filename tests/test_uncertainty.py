
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from volumes import uncertainty_maps


class StochasticSegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout3d(p=0.5)

    def forward(self, x):
        x = self.dropout(x)
        return x


class UncertaintyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = StochasticSegmentationModel()
        self.images = np.ones((4, 4, 4, 4), dtype=np.float32)
        self.device = torch.device('cpu')
        self.patch = (4, 4, 4)
        self.channels = (0, 1, 2, 3)

    def test_uncertainty_output_shapes(self):
        mean, entropy, mutual_information = uncertainty_maps(
            self.model,
            self.images,
            self.device,
            self.patch,
            self.channels,
            passes=8
        )

        self.assertEqual(mean.shape, (4, 4, 4, 4))
        self.assertEqual(entropy.shape, (4, 4, 4))
        self.assertEqual(mutual_information.shape, (4, 4, 4))

        self.assertTrue(np.isfinite(mean).all())
        self.assertTrue(np.isfinite(entropy).all())
        self.assertTrue(np.isfinite(mutual_information).all())

    def test_probabilities_sum_to_one(self):
        mean, _, _ = uncertainty_maps(
            self.model,
            self.images,
            self.device,
            self.patch,
            self.channels,
            passes=8
        )

        np.testing.assert_allclose(
            mean.sum(axis=0),
            1.0,
            atol=1e-5
        )

    def test_model_training_state_is_restored(self):
        self.model.train()

        uncertainty_maps(
            self.model,
            self.images,
            self.device,
            self.patch,
            self.channels,
            passes=4
        )

        self.assertTrue(self.model.training)
        self.assertTrue(self.model.dropout.training)

    def test_model_evaluation_state_is_restored(self):
        self.model.eval()

        uncertainty_maps(
            self.model,
            self.images,
            self.device,
            self.patch,
            self.channels,
            passes=4
        )

        self.assertFalse(self.model.training)
        self.assertFalse(self.model.dropout.training)

    def test_invalid_pass_count(self):
        for passes in (0, 1, -1):
            with self.assertRaises(ValueError):
                uncertainty_maps(
                    self.model,
                    self.images,
                    self.device,
                    self.patch,
                    self.channels,
                    passes=passes
                )


if __name__ == '__main__':
    unittest.main()
