
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURE_FILE = ROOT / "research_suite" / "features" / "sure3d_oof_features.csv"
TARGET_FILE = ROOT / "research_suite" / "targets" / "sure3d_volume_error_targets.csv"
OUT = ROOT / "app" / "models" / "sure3d_rf_v1"

TARGETS = {
    "WT": "WT_absolute_error_ml",
    "TC": "TC_absolute_error_ml",
    "ET": "ET_absolute_error_ml",
}

MODELS = {
    "RandomForest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=4,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    ),
}


def main():
    if OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing artifacts: {OUT}"
        )

    features = pd.read_csv(FEATURE_FILE)
    targets = pd.read_csv(TARGET_FILE)

    if len(features) != 338 or len(targets) != 338:
        raise ValueError("Expected exactly 338 development cases.")

    features["case_id"] = features["case_id"].astype(str)
    targets["case_id"] = targets["case_id"].astype(str)

    if features["case_id"].duplicated().any():
        raise ValueError("Duplicate feature case IDs.")

    if targets["case_id"].duplicated().any():
        raise ValueError("Duplicate target case IDs.")

    if set(features["case_id"]) != set(targets["case_id"]):
        raise ValueError("Feature and target patient IDs do not match.")

    target_lookup = targets.set_index(
        "case_id",
        verify_integrity=True,
    )

    targets = target_lookup.loc[
        features["case_id"]
    ].reset_index()

    if not np.array_equal(
        features["oof_fold"].to_numpy(),
        targets["oof_fold"].to_numpy(),
    ):
        raise ValueError("Feature and target fold assignments do not match.")

    feature_columns = [
        column
        for column in features.columns
        if column not in {"case_id", "oof_fold"}
    ]

    if len(feature_columns) != 42:
        raise ValueError(
            f"Expected 42 features, found {len(feature_columns)}."
        )

    X = features[feature_columns].to_numpy(dtype=np.float64)

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains non-finite values.")

    for region, target_column in TARGETS.items():
        y = targets[target_column].to_numpy(dtype=np.float64)

        if not np.isfinite(y).all() or np.any(y < 0):
            raise ValueError(f"Invalid target values for {region}.")

    OUT.mkdir(parents=True)

    artifact_files = {}

    for region, target_column in TARGETS.items():
        y = targets[target_column].to_numpy(dtype=np.float64)

        for model_name, estimator in MODELS.items():
            model = estimator
            model.fit(X, y)

            filename = f"{region.lower()}_{model_name.lower()}.joblib"
            artifact_path = OUT / filename

            joblib.dump(model, artifact_path, compress=3)

            artifact_files[f"{region}_{model_name}"] = filename

            predictions = np.asarray(
                model.predict(X),
                dtype=np.float64,
            )

            training_mae = np.mean(np.abs(y - predictions))

            print(
                f"{region} {model_name}: "
                f"training MAE={training_mae:.4f} ml"
            )

    manifest = {
        "name": "SURE-3D Random Forest deployment predictors",
        "version": "1.0",
        "training_cases": 338,
        "training_partition": "development_only",
        "internal_test_used": False,
        "external_validation_used": False,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "regions": list(TARGETS),
        "models": list(MODELS),
        "targets": TARGETS,
        "artifacts": artifact_files,
        "random_forest": {
            "n_estimators": 300,
            "min_samples_leaf": 4,
            "max_features": 0.8,
            "random_state": 42,
        },
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "feature_source": "segmentation five-fold OOF development predictions",
        "deployment_status": "research_only_pending_feature_distribution_and_internal_test_validation",
    }

    manifest_path = OUT / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("SURE-3D DEPLOYMENT ARTIFACTS CREATED")
    print("Models:", len(artifact_files))
    print("Features:", len(feature_columns))
    print("Output:", OUT)


if __name__ == "__main__":
    main()
