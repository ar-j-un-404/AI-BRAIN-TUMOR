
from pathlib import Path

import numpy as np
import SimpleITK as sitk

try:
    from .imaging import load_volume
except ImportError:
    from imaging import load_volume


MODALITIES = ("FLAIR", "T1w", "T1ce", "T2w")


def read_mri(path):
    volume = load_volume(path)

    if volume["unit"] != "mm":
        raise ValueError("Registration requires millimetre spatial units.")

    image = sitk.ReadImage(str(path), sitk.sitkFloat32)

    if image.GetDimension() != 3:
        raise ValueError("Registration requires 3D MRI volumes.")

    array = sitk.GetArrayViewFromImage(image)

    if not np.isfinite(array).all():
        raise ValueError("MRI contains non-finite intensities.")

    if np.ptp(array) <= 0:
        raise ValueError("MRI has no intensity contrast.")

    return image


def registration_method():
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(50)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(0.5, seed=42)
    method.SetInterpolator(sitk.sitkLinear)

    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0,
        minStep=0.001,
        numberOfIterations=500,
        gradientMagnitudeTolerance=1e-8
    )

    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    return method


def register_to_reference(fixed, moving):
    if isinstance(fixed, (str, Path)):
        fixed = read_mri(fixed)

    if isinstance(moving, (str, Path)):
        moving = read_mri(moving)

    if fixed.GetDimension() != 3 or moving.GetDimension() != 3:
        raise ValueError("Registration requires 3D MRI volumes.")

    initial_transform = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY
    )

    method = registration_method()
    method.SetInitialTransform(initial_transform, inPlace=False)

    final_transform = method.Execute(fixed, moving)

    if isinstance(final_transform, sitk.CompositeTransform):
        rigid_transform = sitk.Euler3DTransform(
            final_transform.GetBackTransform()
        )
    else:
        rigid_transform = sitk.Euler3DTransform(final_transform)

    matrix = np.asarray(
        rigid_transform.GetMatrix(),
        dtype=np.float64
    ).reshape(3, 3)

    determinant = float(np.linalg.det(matrix))
    singular_values = np.linalg.svd(matrix, compute_uv=False)

    if not np.isfinite(matrix).all() or determinant <= 0:
        raise ValueError("Registration produced an invalid spatial transform.")

    if not np.isclose(determinant, 1.0, atol=1e-3):
        raise ValueError("Rigid registration produced an unexpected deformation.")

    registered = sitk.Resample(
        moving,
        fixed,
        final_transform,
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32
    )

    result = sitk.GetArrayFromImage(registered)

    if not np.isfinite(result).all() or np.ptp(result) <= 0:
        raise ValueError("Registration produced an invalid or empty image.")

    return {
        "image": registered,
        "array": result,
        "affine": matrix,
        "rigid_metric": float(method.GetMetricValue()),
        "affine_metric": None,
        "reference_size": list(fixed.GetSize()),
        "registered_size": list(registered.GetSize()),
        "reference_spacing": list(fixed.GetSpacing()),
        "registered_spacing": list(registered.GetSpacing()),
        "reference_origin": list(fixed.GetOrigin()),
        "registered_origin": list(registered.GetOrigin()),
        "reference_direction": list(fixed.GetDirection()),
        "registered_direction": list(registered.GetDirection()),
        "transform": rigid_transform,
        "affine_determinant": determinant,
        "affine_singular_values": singular_values.tolist(),
        "iterations_rigid": int(method.GetOptimizerIteration()),
        "iterations_affine": 0
    }


def register_modalities(paths, output_dir):
    if len(paths) != 4:
        raise ValueError("Registration requires four assigned MRI modalities.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = [read_mri(path) for path in paths]
    fixed = images[0]

    registered_paths = []
    reports = {}

    fixed_path = output_dir / "FLAIR_registered.nii.gz"
    sitk.WriteImage(fixed, str(fixed_path), True)
    registered_paths.append(str(fixed_path))

    for index, name in enumerate(MODALITIES[1:], start=1):
        result = register_to_reference(fixed, images[index])

        destination = output_dir / (name + "_registered.nii.gz")
        sitk.WriteImage(result["image"], str(destination), True)
        registered_paths.append(str(destination))

        reports[name] = {
            key: value
            for key, value in result.items()
            if key not in ("image", "array", "transform")
        }

    reports["reference"] = "FLAIR"
    reports["registration_type"] = "Rigid 3D"
    reports["registered_grid_size"] = list(fixed.GetSize())
    reports["registered_grid_spacing_mm"] = list(fixed.GetSpacing())
    reports["registered_grid_origin"] = list(fixed.GetOrigin())
    reports["registered_grid_direction"] = list(fixed.GetDirection())
    reports["registered_files"] = registered_paths

    return registered_paths, reports
