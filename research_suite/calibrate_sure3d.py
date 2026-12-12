from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURE_FILE = ROOT / "research_suite" / "features" / "sure3d_oof_features.csv"
TARGET_FILE = ROOT / "research_suite" / "targets" / "sure3d_volume_error_targets.csv"
OUTPUT_DIR = ROOT / "research_suite" / "calibration_results"

TARGETS = [
    "WT_absolute_error_ml",
    "TC_absolute_error_ml",
    "ET_absolute_error_ml",
]
COVERAGE = 0.90
SEED = 42

MODELS = {
    "Ridge": lambda: make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0),
    ),
    "RandomForest": lambda: RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=4,
        max_features=0.8,
        random_state=SEED,
        n_jobs=-1,
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def split_indices(folds):
    indices = np.arange(len(folds))

    development, test = train_test_split(
        indices,
        test_size=0.20,
        random_state=SEED,
        stratify=folds,
    )

    train_calibration, conformal = train_test_split(
        development,
        test_size=0.125,
        random_state=SEED + 1,
        stratify=folds[development],
    )

    train, calibration = train_test_split(
        train_calibration,
        test_size=1 / 7,
        random_state=SEED + 2,
        stratify=folds[train_calibration],
    )

    return {
        "train": np.sort(train),
        "calibration": np.sort(calibration),
        "conformal": np.sort(conformal),
        "test": np.sort(test),
    }


def conformal_quantile(residuals, coverage):
    values = np.sort(np.asarray(residuals, dtype=float))
    n = len(values)
    rank = int(np.ceil((n + 1) * coverage))
    return float(values[min(rank, n) - 1])


def regression_metrics(actual, predicted):
    rho = spearmanr(actual, predicted).statistic
    return {
        "MAE_ml": float(mean_absolute_error(actual, predicted)),
        "RMSE_ml": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "Spearman": float(rho) if np.isfinite(rho) else None,
        "mean_bias_ml": float(np.mean(predicted - actual)),
    }


def calibration_bins(actual, predicted, target, model):
    frame = pd.DataFrame({
        "actual_error_ml": actual,
        "predicted_error_ml": predicted,
    })
    frame["prediction_bin"] = pd.qcut(
        frame["predicted_error_ml"],
        q=min(5, frame["predicted_error_ml"].nunique()),
        duplicates="drop",
    )
    rows = []
    for bin_id, (_, group) in enumerate(frame.groupby(
        "prediction_bin", observed=True
    ), start=1):
        rows.append({
            "target": target,
            "model": model,
            "bin": bin_id,
            "n": len(group),
            "mean_predicted_error_ml": float(
                group["predicted_error_ml"].mean()
            ),
            "mean_observed_error_ml": float(
                group["actual_error_ml"].mean()
            ),
        })
    return rows


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing results: {OUTPUT_DIR}"
        )

    if not FEATURE_FILE.is_file() or not TARGET_FILE.is_file():
        raise FileNotFoundError(
            "SURE-3D inputs are missing. Generate the OOF feature and "
            "volume-error target CSV files before running calibration."
        )

    features = pd.read_csv(FEATURE_FILE)
    targets = pd.read_csv(TARGET_FILE)

    for frame, label in ((features, "features"), (targets, "targets")):
        required = {"case_id", "oof_fold"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{label} file must contain case_id and oof_fold.")
        if frame["case_id"].duplicated().any():
            raise ValueError(f"Duplicate case_id values in {label} file.")

    missing_targets = set(TARGETS) - set(targets.columns)
    if missing_targets:
        raise ValueError(f"Missing target columns: {sorted(missing_targets)}")

    merged = features.merge(
        targets[["case_id", "oof_fold", *TARGETS]],
        on=["case_id", "oof_fold"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_target"),
    )

    if len(merged) != 338:
        raise ValueError(f"Expected 338 matched development cases; got {len(merged)}.")

    feature_columns = [
        column for column in features.columns
        if column not in {"case_id", "oof_fold"}
    ]

    non_numeric = [
        column for column in feature_columns
        if not pd.api.types.is_numeric_dtype(merged[column])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns: {non_numeric}")

    X = merged[feature_columns].to_numpy(dtype=float)
    folds = merged["oof_fold"].to_numpy(dtype=int)

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    if set(np.unique(folds)) != {0, 1, 2, 3, 4}:
        raise ValueError("Expected OOF folds 0 through 4.")

    splits = split_indices(folds)
    split_ids = {
        name: merged.iloc[index]["case_id"].astype(str).tolist()
        for name, index in splits.items()
    }

    all_indices = np.concatenate(list(splits.values()))
    if len(all_indices) != len(merged) or len(np.unique(all_indices)) != len(merged):
        raise ValueError("Calibration partitions overlap or omit cases.")

    metric_rows = []
    prediction_rows = []
    bin_rows = []
    interval_rows = []

    for target_name in TARGETS:
        y = merged[target_name].to_numpy(dtype=float)

        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError(f"{target_name} contains invalid absolute errors.")

        for model_name, model_factory in MODELS.items():
            train_idx = splits["train"]
            calibration_idx = splits["calibration"]
            conformal_idx = splits["conformal"]
            test_idx = splits["test"]

            model = model_factory()
            model.fit(X[train_idx], y[train_idx])

            calibration_prediction = np.maximum(
                model.predict(X[calibration_idx]), 0.0
            )
            conformal_prediction = np.maximum(
                model.predict(X[conformal_idx]), 0.0
            )
            test_raw = np.maximum(model.predict(X[test_idx]), 0.0)

            calibrator = IsotonicRegression(
                y_min=0.0,
                out_of_bounds="clip",
            )
            calibrator.fit(calibration_prediction, y[calibration_idx])

            test_calibrated = np.maximum(
                calibrator.predict(test_raw), 0.0
            )
            conformal_calibrated = np.maximum(
                calibrator.predict(conformal_prediction), 0.0
            )

            conformal_residuals = np.abs(
                y[conformal_idx] - conformal_calibrated
            )
            radius = conformal_quantile(conformal_residuals, COVERAGE)

            lower = np.maximum(0.0, test_calibrated - radius)
            upper = test_calibrated + radius
            covered = (y[test_idx] >= lower) & (y[test_idx] <= upper)

            for calibration_name, prediction in (
                ("uncalibrated", test_raw),
                ("isotonic_calibrated", test_calibrated),
            ):
                metric_rows.append({
                    "target": target_name,
                    "model": model_name,
                    "prediction_type": calibration_name,
                    "n_train": len(train_idx),
                    "n_calibration": len(calibration_idx),
                    "n_conformal": len(conformal_idx),
                    "n_test": len(test_idx),
                    **regression_metrics(y[test_idx], prediction),
                })

            metric_rows.append({
                "target": target_name,
                "model": model_name,
                "prediction_type": "conformal_interval",
                "n_train": len(train_idx),
                "n_calibration": len(calibration_idx),
                "n_conformal": len(conformal_idx),
                "n_test": len(test_idx),
                "nominal_coverage": COVERAGE,
                "observed_test_coverage": float(np.mean(covered)),
                "mean_interval_width_ml": float(np.mean(upper - lower)),
                "conformal_radius_ml": radius,
            })

            bin_rows.extend(calibration_bins(
                y[test_idx], test_raw, target_name, model_name + "_raw"
            ))
            bin_rows.extend(calibration_bins(
                y[test_idx], test_calibrated,
                target_name, model_name + "_isotonic"
            ))

            for local_index, source_index in enumerate(test_idx):
                prediction_rows.append({
                    "case_id": str(merged.iloc[source_index]["case_id"]),
                    "oof_fold": int(folds[source_index]),
                    "target": target_name,
                    "model": model_name,
                    "actual_error_ml": float(y[source_index]),
                    "uncalibrated_error_prediction_ml": float(test_raw[local_index]),
                    "calibrated_error_prediction_ml": float(test_calibrated[local_index]),
                    "conformal_lower_90_ml": float(lower[local_index]),
                    "conformal_upper_90_ml": float(upper[local_index]),
                })

            interval_rows.append({
                "target": target_name,
                "model": model_name,
                "nominal_coverage": COVERAGE,
                "conformal_radius_ml": radius,
                "test_coverage": float(np.mean(covered)),
                "mean_test_interval_width_ml": float(np.mean(upper - lower)),
            })

    OUTPUT_DIR.mkdir(parents=True)
    pd.DataFrame(metric_rows).to_csv(
        OUTPUT_DIR / "calibration_metrics.csv", index=False
    )
    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT_DIR / "calibrated_test_predictions.csv", index=False
    )
    pd.DataFrame(bin_rows).to_csv(
        OUTPUT_DIR / "test_calibration_bins.csv", index=False
    )
    pd.DataFrame(interval_rows).to_csv(
        OUTPUT_DIR / "conformal_interval_summary.csv", index=False
    )

    manifest = {
        "experiment": "SURE-3D post-hoc error calibration",
        "patients": len(merged),
        "targets": TARGETS,
        "features": feature_columns,
        "split": {
            "method": "patient-level stratified random split by OOF fold",
            "seed": SEED,
            "proportions_approximate": {
                "train": 0.60,
                "calibration": 0.10,
                "conformal": 0.10,
                "test": 0.20,
            },
            "case_ids": split_ids,
        },
        "calibrator": "isotonic regression fitted on calibration partition",
        "interval_method": "split conformal absolute residual interval",
        "nominal_interval_coverage": COVERAGE,
        "models": list(MODELS),
        "feature_file_sha256": sha256(FEATURE_FILE),
        "target_file_sha256": sha256(TARGET_FILE),
        "interpretation": (
            "Predictions estimate absolute WT/TC/ET volume error in mL. "
            "Conformal intervals quantify uncertainty around that error "
            "estimate; they are not voxel-wise segmentation confidence "
            "or clinical safety guarantees."
        ),
        "validation_limitations": [
            "This is a development-partition calibration experiment, not external validation.",
            "Input features are derived from five-fold OOF segmentations. "
            "The upstream segmentation-model fold training sets overlap "
            "across cases, so this experiment does not replace a fully "
            "nested end-to-end validation in which the outer test patients "
            "are excluded from every upstream segmentation model used to "
            "construct meta-training features.",
            "The conformal coverage guarantee relies on exchangeability; "
            "distribution shift and patient/site clustering can invalidate it.",
        ],
    }
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    results = pd.DataFrame(metric_rows)
    print("\nSURE-3D CALIBRATION COMPLETE")
    print(results.round(4).to_string(index=False))
    print("\nSaved results:", OUTPUT_DIR)
    print("No validation or internal-test partition was accessed.")


if __name__ == "__main__":
    main()
