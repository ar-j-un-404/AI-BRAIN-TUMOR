import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from quantification import quantify_segmentation


class QuantificationTests(unittest.TestCase):

    def setUp(self):
        self.affine = np.diag([1.0, 1.0, 2.0, 1.0])
        self.mask = np.zeros((20, 20, 20), dtype=np.uint8)
        self.mask[2:6, 3:7, 4:8] = 1
        self.mask[10:14, 10:14, 10:14] = 3
        self.mask[16:18, 16:18, 16:18] = 3

    def test_physical_volume(self):
        result = quantify_segmentation(self.mask, self.affine)

        self.assertAlmostEqual(
            result['regions']['whole_tumor']['volume_ml'],
            0.272
        )

        self.assertAlmostEqual(
            result['labels']['edema']['volume_ml'],
            0.128
        )

    def test_connected_components(self):
        result = quantify_segmentation(self.mask, self.affine)

        enhancing = result['labels']['enhancing_tumor']['components']

        self.assertEqual(enhancing['component_count'], 2)
        self.assertAlmostEqual(
            enhancing['largest_component']['volume_ml'],
            0.128
        )

    def test_reference_dice(self):
        result = quantify_segmentation(
            self.mask,
            self.affine,
            self.mask.copy()
        )

        for region in result['reference_regions'].values():
            self.assertAlmostEqual(region['dice'], 1.0)

    def test_shape_mismatch(self):
        reference = np.zeros((10, 10, 10), dtype=np.uint8)

        with self.assertRaises(ValueError):
            quantify_segmentation(self.mask, self.affine, reference)

    def test_invalid_affine(self):
        affine = np.zeros((4, 4))

        with self.assertRaises(ValueError):
            quantify_segmentation(self.mask, affine)

    def test_invalid_labels(self):
        mask = self.mask.copy()
        mask[0, 0, 0] = 4

        with self.assertRaises(ValueError):
            quantify_segmentation(mask, self.affine)


if __name__ == '__main__':
    unittest.main()