"""SURE-3D: Subregion-specific uncertainty and reliability features."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


SUBREGIONS = {
    "WT": (1, 2, 3),
    "TC": (2, 3),
    "ET": (3,),
}


def _finite_array(value, name):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"{name} must be a 3D array.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values.")
    return array


def _uncertainty_stats(values, mask, prefix):
    selected = values[mask]
    if selected.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_p95": 0.0,
            f"{prefix}_high_fraction": 0.0,
        }
    return {
        f"{prefix}_mean": float(np.mean(selected)),
        f"{prefix}_std": float(np.std(selected)),
        f"{prefix}_p95": float(np.percentile(selected, 95)),
        f"{prefix}_high_fraction": float(np.mean(selected >= 0.5)),
    }


def _region_features(mask, spacing_mm, entropy=None, mutual_information=None):
    voxel_count = int(mask.sum())
    voxel_volume_ml = float(np.prod(spacing_mm) / 1000.0)
    volume_ml = voxel_count * voxel_volume_ml

    if voxel_count == 0:
        components = 0
        largest_component_fraction = 0.0
        boundary_fraction = 0.0
    else:
        structure = ndi.generate_binary_structure(3, 1)
        labels, components = ndi.label(mask, structure=structure)
        sizes = np.bincount(labels.ravel())[1:]
        largest_component_fraction = float(sizes.max() / voxel_count) if sizes.size else 0.0
        eroded = ndi.binary_erosion(mask, structure=structure, border_value=0)
        boundary_fraction = float(np.count_nonzero(mask & ~eroded) / voxel_count)

    features = {
        "voxel_count": voxel_count,
        "volume_ml": float(volume_ml),
        "connected_components": int(components),
        "largest_component_fraction": largest_component_fraction,
        "boundary_voxel_fraction": boundary_fraction,
    }

    if entropy is not None:
        features.update(_uncertainty_stats(entropy, mask, "entropy"))
        if voxel_count:
            boundary = mask & ~ndi.binary_erosion(
                mask, structure=ndi.generate_binary_structure(3, 1), border_value=0
            )
            features["boundary_entropy_mean"] = (
                float(entropy[boundary].mean()) if boundary.any() else 0.0
            )
        else:
            features["boundary_entropy_mean"] = 0.0

    if mutual_information is not None:
        features.update(_uncertainty_stats(mutual_information, mask, "mi"))

    return features


def extract_sure3d_features(segmentation, spacing_mm, entropy=None, mutual_information=None):
    """Extract inference-time features for WT, TC and ET.

    Arrays must share the same 3D voxel grid. Spacing is supplied in
    (x, y, z) millimetres, matching the image geometry metadata.
    Uncertainty maps must be finite and expressed on a consistent scale.
    """
    segmentation = np.asarray(segmentation)
    if segmentation.ndim != 3:
        raise ValueError("Segmentation must be a 3D label map.")
    if not np.issubdtype(segmentation.dtype, np.number):
        raise ValueError("Segmentation must contain numeric labels.")
    if not np.isfinite(segmentation).all():
        raise ValueError("Segmentation contains non-finite values.")

    spacing = tuple(float(v) for v in spacing_mm)
    if len(spacing) != 3 or any(not np.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError("spacing_mm must contain three positive finite values.")

    entropy_array = None if entropy is None else _finite_array(entropy, "entropy")
    mi_array = None if mutual_information is None else _finite_array(mutual_information, "mutual_information")
    for name, array in (("entropy", entropy_array), ("mutual_information", mi_array)):
        if array is not None and array.shape != segmentation.shape:
            raise ValueError(f"{name} shape must match segmentation shape.")
        if array is not None and (array.min() < 0 or array.max() > 1.0001):
            raise ValueError(f"{name} must be normalized to the [0, 1] range.")

    result = {
        "method": "SURE-3D-feature-extraction-v1",
        "status": "features_only_not_calibrated",
        "spacing_mm": list(spacing),
        "subregions": {},
    }

    for name, labels in SUBREGIONS.items():
        mask = np.isin(segmentation, labels)
        result["subregions"][name] = _region_features(
            mask, spacing, entropy_array, mi_array
        )

    return result
