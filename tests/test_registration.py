
import tempfile
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from app.registration import register_to_reference


class RegistrationTests(unittest.TestCase):

    def test_registration_resamples_to_reference_grid(self):
        size = 48
        z, y, x = np.mgrid[:size, :size, :size]

        data = (
            np.exp(-((x - 24) ** 2 + (y - 24) ** 2 + (z - 24) ** 2) / 100)
            + 0.5 * np.exp(-((x - 15) ** 2 + (y - 30) ** 2 + (z - 20) ** 2) / 30)
        ).astype(np.float32)

        fixed = sitk.GetImageFromArray(data)
        moving = sitk.GetImageFromArray(data)
        moving.SetOrigin((3.0, -2.0, 1.0))

        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.nii.gz"
            moving_path = Path(directory) / "moving.nii.gz"

            sitk.WriteImage(fixed, str(reference_path))
            sitk.WriteImage(moving, str(moving_path))

            result = register_to_reference(reference_path, moving_path)

            self.assertEqual(result["registered_size"], result["reference_size"])
            self.assertTrue(np.isfinite(result["array"]).all())
            self.assertGreater(np.count_nonzero(result["array"]), 0)
            self.assertTrue(np.isfinite(result["affine"]).all())

    def test_registration_recovers_known_translation(self):
        size = 64
        z, y, x = np.mgrid[:size, :size, :size]

        data = (
            np.exp(-((x - 30) ** 2 + (y - 25) ** 2 + (z - 35) ** 2) / 80)
            + 0.7 * np.exp(-((x - 18) ** 2 + (y - 42) ** 2 + (z - 20) ** 2) / 35)
            + 0.4 * np.exp(-((x - 45) ** 2 + (y - 17) ** 2 + (z - 43) ** 2) / 20)
        ).astype(np.float32)

        fixed = sitk.GetImageFromArray(data)
        moving = sitk.GetImageFromArray(data)

        known_translation = sitk.TranslationTransform(
            3, (4.0, -3.0, 2.0)
        )

        moving = sitk.Resample(
            moving,
            moving,
            known_translation,
            sitk.sitkLinear,
            0.0,
            sitk.sitkFloat32
        )

        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.nii.gz"
            moving_path = Path(directory) / "moving.nii.gz"

            sitk.WriteImage(fixed, str(reference_path))
            sitk.WriteImage(moving, str(moving_path))

            result = register_to_reference(reference_path, moving_path)

            registered = result["array"]
            reference = sitk.GetArrayFromImage(fixed)

            identity = sitk.Resample(
                moving,
                fixed,
                sitk.Transform(3, sitk.sitkIdentity),
                sitk.sitkLinear,
                0.0,
                sitk.sitkFloat32
            )

            before = np.mean(
                (reference - sitk.GetArrayFromImage(identity)) ** 2
            )

            after = np.mean((reference - registered) ** 2)

            print("MSE before:", float(before))
            print("MSE after:", float(after))
            print(
                "Estimated translation:",
                result["transform"].GetTranslation()
            )
            print(
                "Estimated matrix:",
                result["transform"].GetMatrix()
            )

            self.assertLess(after, before * 0.5)


if __name__ == "__main__":
    unittest.main()
