from __future__ import annotations

import numpy as np
from scipy import ndimage


REGIONS = {
    "whole_tumor": (1, 2, 3),
    "tumor_core": (2, 3),
    "enhancing_tumor": (3,),
}

LABEL_NAMES = {
    1: "edema",
    2: "non_enhancing_tumor",
    3: "enhancing_tumor",
}


def _validate(prediction, affine):
    mask = np.asarray(prediction)
    transform = np.asarray(affine, dtype=np.float64)

    if mask.ndim != 3 or any(n <= 0 for n in mask.shape):
        raise ValueError("Segmentation must be a non-empty 3D array.")

    if not np.issubdtype(mask.dtype, np.number):
        raise ValueError("Segmentation must contain numeric labels.")

    if not np.isfinite(mask).all():
        raise ValueError("Segmentation contains non-finite values.")

    if not np.equal(mask, np.rint(mask)).all():
        raise ValueError("Segmentation labels must be integers.")

    labels = set(np.unique(mask).astype(int).tolist())
    if not labels.issubset({0, 1, 2, 3}):
        raise ValueError("Segmentation contains labels outside 0, 1, 2, 3.")

    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Affine must be a finite 4x4 matrix.")

    linear = transform[:3, :3]
    determinant = float(np.linalg.det(linear))

    if abs(determinant) < 1e-9:
        raise ValueError("Affine is singular; physical measurements are invalid.")

    voxel_volume_mm3 = abs(determinant)

    return mask.astype(np.uint8, copy=False), transform, voxel_volume_mm3


def _world_coordinate(index, affine):
    voxel = np.asarray([*index, 1.0], dtype=np.float64)
    world = affine @ voxel
    return [float(x) for x in world[:3]]


def _component_summary(binary, affine, voxel_volume_mm3):
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    components, count = ndimage.label(binary, structure=structure)

    objects = ndimage.find_objects(components)
    records = []

    for component_id, slices in enumerate(objects, start=1):
        if slices is None:
            continue

        component = components[slices] == component_id
        voxel_count = int(component.sum())

        if voxel_count == 0:
            continue

        local_center = ndimage.center_of_mass(component)
        center = [
            float(s.start + offset)
            for s, offset in zip(slices, local_center)
        ]

        bbox = {
            axis: [int(s.start), int(s.stop)]
            for axis, s in zip(("i", "j", "k"), slices)
        }

        records.append({
            "component_id": int(component_id),
            "voxel_count": voxel_count,
            "volume_ml": float(voxel_count * voxel_volume_mm3 / 1000.0),
            "centroid_voxel": center,
            "centroid_world_mm": _world_coordinate(center, affine),
            "bounding_box_voxel": bbox,
        })

    records.sort(key=lambda item: item["voxel_count"], reverse=True)

    return {
        "component_count": int(count),
        "largest_component": records[0] if records else None,
        "components": records,
    }


def quantify_segmentation(prediction, affine, reference=None):
    mask, transform, voxel_volume_mm3 = _validate(prediction, affine)

    result = {
        "units": {
            "volume": "ml",
            "distance": "mm",
            "voxel_volume": "mm3",
        },
        "voxel_volume_mm3": float(voxel_volume_mm3),
        "segmentation_shape": [int(x) for x in mask.shape],
        "labels": {},
        "regions": {},
    }

    for label, name in LABEL_NAMES.items():
        binary = mask == label
        voxel_count = int(binary.sum())

        result["labels"][name] = {
            "label": label,
            "voxel_count": voxel_count,
            "volume_ml": float(voxel_count * voxel_volume_mm3 / 1000.0),
            "components": _component_summary(
                binary, transform, voxel_volume_mm3
            ),
        }

    for region_name, region_labels in REGIONS.items():
        binary = np.isin(mask, region_labels)
        voxel_count = int(binary.sum())

        result["regions"][region_name] = {
            "included_labels": list(region_labels),
            "voxel_count": voxel_count,
            "volume_ml": float(voxel_count * voxel_volume_mm3 / 1000.0),
            "components": _component_summary(
                binary, transform, voxel_volume_mm3
            ),
        }

    if reference is not None:
        ref = np.asarray(reference)

        if ref.shape != mask.shape:
            raise ValueError("Reference mask shape does not match prediction.")

        if not np.isfinite(ref).all() or not np.equal(ref, np.rint(ref)).all():
            raise ValueError("Reference mask contains invalid labels.")

        if not set(np.unique(ref).astype(int).tolist()).issubset({0, 1, 2, 3}):
            raise ValueError("Reference mask contains unknown labels.")

        ref = ref.astype(np.uint8, copy=False)
        result["reference_regions"] = {}

        for region_name, region_labels in REGIONS.items():
            predicted_region = np.isin(mask, region_labels)
            reference_region = np.isin(ref, region_labels)

            p_count = int(predicted_region.sum())
            r_count = int(reference_region.sum())
            intersection = int(np.logical_and(
                predicted_region, reference_region
            ).sum())

            denominator = p_count + r_count
            dice = (
                1.0 if denominator == 0
                else 2.0 * intersection / denominator
            )

            result["reference_regions"][region_name] = {
                "prediction_volume_ml": float(
                    p_count * voxel_volume_mm3 / 1000.0
                ),
                "reference_volume_ml": float(
                    r_count * voxel_volume_mm3 / 1000.0
                ),
                "dice": float(dice),
            }

    return result