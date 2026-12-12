
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np


MODEL_DIR = Path(__file__).resolve().parent / "models" / "sure3d_rf_v1"
REGIONS = ("WT", "TC", "ET")
MODEL_NAMES = ("RandomForest",)


@lru_cache(maxsize=1)
def load_sure3d_models():
    manifest_path = MODEL_DIR / "manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError("SURE-3D model manifest is missing.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_columns = manifest.get("feature_columns")

    if not isinstance(feature_columns, list) or len(feature_columns) != 42:
        raise ValueError("Invalid SURE-3D feature manifest.")

    if manifest.get("training_cases") != 338:
        raise ValueError("Unexpected SURE-3D training cohort.")

    models = {}

    for region in REGIONS:
        for model_name in MODEL_NAMES:
            key = f"{region}_{model_name}"
            filename = manifest.get("artifacts", {}).get(key)

            if not filename:
                raise ValueError(f"Missing artifact entry: {key}")

            artifact_path = MODEL_DIR / filename

            if not artifact_path.is_file():
                raise FileNotFoundError(f"Missing model artifact: {filename}")

            models[key] = joblib.load(artifact_path)

    return manifest, feature_columns, models


def predict_sure3d(sure3d):
    if not isinstance(sure3d, dict):
        raise ValueError("Invalid SURE-3D feature result.")

    if not sure3d.get("subregions"):
        raise ValueError("SURE-3D subregion features are missing.")

    manifest, feature_columns, models = load_sure3d_models()
    regions = sure3d["subregions"]
    feature_values = {}

    for column in feature_columns:
        region, feature_name = column.split("_", 1)

        if region not in regions:
            raise ValueError(f"Missing SURE-3D region: {region}")

        if feature_name not in regions[region]:
            raise ValueError(f"Missing SURE-3D feature: {column}")

        feature_values[column] = float(regions[region][feature_name])

    X = np.asarray(
        [[feature_values[column] for column in feature_columns]],
        dtype=np.float64,
    )

    if not np.isfinite(X).all():
        raise ValueError("SURE-3D feature vector contains non-finite values.")

    predictions = {}

    for region in REGIONS:
        predictions[region] = {}

        for model_name in MODEL_NAMES:
            key = f"{region}_{model_name}"
            value = float(models[key].predict(X)[0])

            if not np.isfinite(value):
                raise ValueError(f"Invalid prediction from {key}.")

            predictions[region][model_name] = max(0.0, value)

    return {
        "method": "SURE-3D-random-forest-v1",
        "status": "experimental_development_trained_estimates",
        "target": "absolute_segmentation_volume_error",
        "unit": "mL",
        "models": predictions,
        "training_cases": manifest["training_cases"],
        "internal_test_used": manifest.get("internal_test_used"),
        "external_validation_used": manifest.get("external_validation_used"),
    }
