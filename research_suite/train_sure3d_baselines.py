
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
FEATURE_FILE = ROOT / "research_suite/features/sure3d_oof_features.csv"
TARGET_FILE = ROOT / "research_suite/targets/sure3d_volume_error_targets.csv"
OUT = ROOT / "research_suite/baseline_results"

TARGETS = [
    "WT_absolute_error_ml",
    "TC_absolute_error_ml",
    "ET_absolute_error_ml",
]

MODELS = {
    "Ridge": make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0),
    ),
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
            f"Results directory already exists: {OUT}"
        )

    features = pd.read_csv(FEATURE_FILE)
    targets = pd.read_csv(TARGET_FILE)

    if features.case_id.duplicated().any():
        raise ValueError("Duplicate feature patient IDs")

    if targets.case_id.duplicated().any():
        raise ValueError("Duplicate target patient IDs")

    merged = features.merge(
        targets,
        on=["case_id", "oof_fold"],
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != 338:
        raise ValueError(f"Expected 338 matched patients, got {len(merged)}")

    excluded = {
        "case_id",
        "oof_fold",
        *TARGETS,
    }

    feature_columns = [
        c for c in features.columns if c not in {"case_id", "oof_fold"}
    ]

    X = merged[feature_columns].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError("Non-finite feature values")

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    predictions = []

    for target_name in TARGETS:
        y = merged[target_name].to_numpy(dtype=float)

        for model_name, model in MODELS.items():
            oof_prediction = np.full(len(y), np.nan)

            for train_idx, test_idx in cv.split(X):
                fitted = clone(model)
                fitted.fit(X[train_idx], y[train_idx])
                oof_prediction[test_idx] = fitted.predict(X[test_idx])

            predictions.append(pd.DataFrame({
                "case_id": merged.case_id,
                "target": target_name,
                "model": model_name,
                "actual_error_ml": y,
                "predicted_error_ml": np.maximum(oof_prediction, 0),
            }))

        # Training-fold median baseline, evaluated on identical splits.
        median_prediction = np.full(len(y), np.nan)

        for train_idx, test_idx in cv.split(X):
            median_prediction[test_idx] = np.median(y[train_idx])

        predictions.append(pd.DataFrame({
            "case_id": merged.case_id,
            "target": target_name,
            "model": "MedianBaseline",
            "actual_error_ml": y,
            "predicted_error_ml": np.maximum(median_prediction, 0),
        }))

    prediction_df = pd.concat(predictions, ignore_index=True)

    for (target_name, model_name), group in prediction_df.groupby(
        ["target", "model"]
    ):
        actual = group.actual_error_ml.to_numpy()
        predicted = group.predicted_error_ml.to_numpy()

        rows.append({
            "target": target_name,
            "model": model_name,
            "MAE_ml": mean_absolute_error(actual, predicted),
            "RMSE_ml": np.sqrt(mean_squared_error(actual, predicted)),
            "R2": r2_score(actual, predicted),
            "Spearman": spearmanr(actual, predicted).statistic,
        })

    results = pd.DataFrame(rows).sort_values(["target", "MAE_ml"])

    OUT.mkdir(parents=True)
    results.to_csv(OUT / "metrics.csv", index=False)
    prediction_df.to_csv(OUT / "oof_predictions.csv", index=False)

    manifest = {
        "experiment": "SURE-3D baseline reliability regression",
        "patients": len(merged),
        "features": feature_columns,
        "targets": TARGETS,
        "cross_validation": "5-fold shuffled KFold, random_state=42",
        "oof_fold_used_as_feature": False,
        "internal_test_used": False,
        "external_validation_used": False,
    }

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nSURE-3D BASELINE EXPERIMENT COMPLETE")
    print(results.round(4).to_string(index=False))
    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
