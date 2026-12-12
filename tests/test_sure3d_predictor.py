import numpy as np
import pytest

from app import sure3d_predictor as predictor


class DummyModel:
    def __init__(self, value):
        self.value = value
        self.seen = None

    def predict(self, X):
        self.seen = np.asarray(X)
        return np.array([self.value], dtype=float)


@pytest.fixture
def fake_models(monkeypatch):
    columns = [f"{region}_feature_{i}" for region in ("WT", "TC", "ET") for i in range(14)]
    models = {
        f"{region}_RandomForest": DummyModel(value)
        for region, value in (("WT", 12.5), ("TC", 4.0), ("ET", -2.0))
    }
    manifest = {
        "training_cases": 338,
        "internal_test_used": False,
        "external_validation_used": False,
    }
    monkeypatch.setattr(
        predictor,
        "load_sure3d_models",
        lambda: (manifest, columns, models),
    )
    regions = {
        region: {f"feature_{i}": float(i + 1) for i in range(14)}
        for region in ("WT", "TC", "ET")
    }
    return regions, models


def test_predict_sure3d_returns_all_regions_and_clamps_negative(fake_models):
    regions, models = fake_models

    result = predictor.predict_sure3d({"subregions": regions})

    assert result["method"] == "SURE-3D-random-forest-v1"
    assert result["models"]["WT"]["RandomForest"] == 12.5
    assert result["models"]["TC"]["RandomForest"] == 4.0
    assert result["models"]["ET"]["RandomForest"] == 0.0
    assert result["training_cases"] == 338
    assert all(model.seen.shape == (1, 42) for model in models.values())


def test_predict_sure3d_rejects_non_dictionary_input():
    with pytest.raises(ValueError, match="Invalid SURE-3D feature result"):
        predictor.predict_sure3d(None)


def test_predict_sure3d_rejects_missing_subregions():
    with pytest.raises(ValueError, match="subregion features are missing"):
        predictor.predict_sure3d({"subregions": {}})


def test_predict_sure3d_rejects_missing_region_feature(fake_models):
    regions, _ = fake_models
    del regions["ET"]["feature_13"]

    with pytest.raises(ValueError, match="Missing SURE-3D feature"):
        predictor.predict_sure3d({"subregions": regions})


def test_predict_sure3d_rejects_non_finite_features(fake_models):
    regions, _ = fake_models
    regions["WT"]["feature_0"] = float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        predictor.predict_sure3d({"subregions": regions})
