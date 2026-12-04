import numpy as np
import pytest
from app.reliability import extract_sure3d_features


def test_subregion_volumes():
    seg = np.zeros((10, 10, 10), dtype=np.uint8)
    seg[0:2, 0:2, 0:2] = 1
    seg[2:4, 0:2, 0:2] = 2
    seg[4:6, 0:2, 0:2] = 3
    result = extract_sure3d_features(seg, (1, 1, 1))
    regions = result["subregions"]
    assert regions["WT"]["voxel_count"] == 24
    assert regions["TC"]["voxel_count"] == 16
    assert regions["ET"]["voxel_count"] == 8
    assert regions["WT"]["volume_ml"] == pytest.approx(0.024)


def test_uncertainty_features():
    seg = np.zeros((4, 4, 4), dtype=np.uint8)
    seg[1:3, 1:3, 1:3] = 3
    entropy = np.full(seg.shape, 0.25, dtype=np.float32)
    mi = np.full(seg.shape, 0.10, dtype=np.float32)
    result = extract_sure3d_features(seg, (1, 1, 1), entropy, mi)
    et = result["subregions"]["ET"]
    assert et["entropy_mean"] == pytest.approx(0.25)
    assert et["mi_mean"] == pytest.approx(0.10)
    assert et["boundary_entropy_mean"] == pytest.approx(0.25)


def test_empty_segmentation():
    seg = np.zeros((3, 3, 3), dtype=np.uint8)
    result = extract_sure3d_features(seg, (1, 1, 1))
    assert result["subregions"]["WT"]["voxel_count"] == 0
    assert result["subregions"]["ET"]["connected_components"] == 0


def test_rejects_wrong_uncertainty_shape():
    seg = np.zeros((3, 3, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        extract_sure3d_features(seg, (1, 1, 1), np.zeros((2, 2, 2)))


def test_rejects_invalid_spacing():
    seg = np.zeros((3, 3, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        extract_sure3d_features(seg, (1, 0, 1))
