
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "research_suite" / "baseline_results"

PREDICTIONS = RESULTS_DIR / "oof_predictions.csv"
FEATURES = ROOT / "research_suite" / "features" / "sure3d_oof_features.csv"

CURVE_OUTPUT = RESULTS_DIR / "risk_coverage_curves.csv"
SUMMARY_OUTPUT = RESULTS_DIR / "risk_coverage_summary.csv"

SEED = 42
RANDOM_TRIALS = 1000
COVERAGES = np.round(np.arange(0.1, 1.01, 0.1), 2)


def load_and_validate():
    predictions = pd.read_csv(PREDICTIONS)
    features = pd.read_csv(FEATURES)

    required_predictions = {
        "case_id", "target", "model",
        "actual_error_ml", "predicted_error_ml"
    }
    required_features = {"case_id", "oof_fold"}

    if not required_predictions.issubset(predictions.columns):
        raise ValueError("Prediction file is missing required columns.")

    if not required_features.issubset(features.columns):
        raise ValueError("Feature file must contain case_id and oof_fold.")

    if features["case_id"].duplicated().any():
        raise ValueError("Duplicate case IDs found in feature file.")

    if predictions.duplicated(["case_id", "target", "model"]).any():
        raise ValueError("Duplicate case-target-model predictions found.")

    fold_map = features[["case_id", "oof_fold"]].copy()

    data = predictions.merge(
        fold_map,
        on="case_id",
        how="left",
        validate="many_to_one"
    )

    if data["oof_fold"].isna().any():
        raise ValueError("Some prediction cases have no OOF fold mapping.")

    if data[
        ["actual_error_ml", "predicted_error_ml"]
    ].isna().any().any():
        raise ValueError("Missing actual or predicted error values.")

    if not np.isfinite(
        data[["actual_error_ml", "predicted_error_ml"]].to_numpy()
    ).all():
        raise ValueError("Non-finite prediction or error values found.")

    if (data["actual_error_ml"] < 0).any():
        raise ValueError("Actual absolute errors cannot be negative.")

    return data


def add_foldwise_risk_scores(group):
    group = group.copy()

    group["risk_score"] = group.groupby(
        "oof_fold"
    )["predicted_error_ml"].rank(
        method="average",
        pct=True
    )

    return group


def evaluate_ranked_selection(group):
    group = group.sort_values(
        ["risk_score", "case_id"],
        ascending=[True, True]
    ).reset_index(drop=True)

    actual = group["actual_error_ml"].to_numpy()
    n = len(actual)

    rows = []

    for coverage in COVERAGES:
        accepted_count = max(1, int(np.floor(coverage * n)))
        accepted_error = actual[:accepted_count].mean()

        rows.append({
            "coverage": coverage,
            "accepted_cases": accepted_count,
            "reviewed_cases": n - accepted_count,
            "review_rate": 1 - accepted_count / n,
            "selective_risk_ml": accepted_error,
            "overall_risk_ml": actual.mean(),
            "risk_reduction_percent": (
                100 * (1 - accepted_error / actual.mean())
                if actual.mean() > 0 else 0.0
            )
        })

    return rows


def evaluate_random_selection(actual, rng):
    n = len(actual)
    rows = []

    for coverage in COVERAGES:
        accepted_count = max(1, int(np.floor(coverage * n)))
        risks = []

        for _ in range(RANDOM_TRIALS):
            selected = rng.choice(
                n,
                size=accepted_count,
                replace=False
            )
            risks.append(actual[selected].mean())

        rows.append({
            "coverage": coverage,
            "accepted_cases": accepted_count,
            "reviewed_cases": n - accepted_count,
            "review_rate": 1 - accepted_count / n,
            "selective_risk_ml": float(np.mean(risks)),
            "random_risk_std_ml": float(np.std(risks, ddof=1)),
            "overall_risk_ml": actual.mean(),
            "risk_reduction_percent": (
                100 * (
                    1 - np.mean(risks) / actual.mean()
                ) if actual.mean() > 0 else 0.0
            )
        })

    return rows


def main():
    data = load_and_validate()
    rng = np.random.default_rng(SEED)

    curve_rows = []
    summary_rows = []

    for target, target_data in data.groupby("target"):
        actual_by_case = target_data[
            ["case_id", "actual_error_ml", "oof_fold"]
        ].drop_duplicates("case_id")

        if len(actual_by_case) != 338:
            raise ValueError(
                f"{target}: expected 338 unique cases, "
                f"found {len(actual_by_case)}."
            )

        actual = actual_by_case["actual_error_ml"].to_numpy()
        overall_risk = actual.mean()

        for model in ["Ridge", "RandomForest"]:
            model_data = target_data[
                target_data["model"] == model
            ].copy()

            if model_data["case_id"].nunique() != len(actual):
                raise ValueError(
                    f"{target}/{model}: case count mismatch."
                )

            model_data = add_foldwise_risk_scores(model_data)
            rows = evaluate_ranked_selection(model_data)

            for row in rows:
                curve_rows.append({
                    "target": target,
                    "model": model,
                    "selection_method": "foldwise_predicted_risk",
                    **row
                })

            at_80 = min(
                rows,
                key=lambda row: abs(row["coverage"] - 0.8)
            )

            summary_rows.append({
                "target": target,
                "model": model,
                "coverage": at_80["coverage"],
                "review_rate": at_80["review_rate"],
                "selective_risk_ml": at_80["selective_risk_ml"],
                "overall_risk_ml": overall_risk,
                "risk_reduction_percent": at_80[
                    "risk_reduction_percent"
                ]
            })

        random_rows = evaluate_random_selection(actual, rng)

        for row in random_rows:
            curve_rows.append({
                "target": target,
                "model": "RandomReference",
                "selection_method": "repeated_random_selection",
                **row
            })

        median_data = target_data[
            target_data["model"] == "MedianBaseline"
        ]

        fold_prediction_counts = median_data.groupby(
            "oof_fold"
        )["predicted_error_ml"].nunique()

        if (fold_prediction_counts == 1).all():
            for row in random_rows:
                curve_rows.append({
                    "target": target,
                    "model": "MedianBaseline",
                    "selection_method": (
                        "non_personalized_fold_constant_"
                        "random_tie_reference"
                    ),
                    **row
                })

    curves = pd.DataFrame(curve_rows)
    summary = pd.DataFrame(summary_rows)

    curves.to_csv(CURVE_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\nSURE-3D RISK-VERSUS-COVERAGE ANALYSIS")
    print("\nRisk at 80% coverage:")
    print(summary.round(4).to_string(index=False))

    print("\nSaved curve data:", CURVE_OUTPUT)
    print("Saved summary:", SUMMARY_OUTPUT)
    print("\nRandom reference trials:", RANDOM_TRIALS)
    print("Random seed:", SEED)


if __name__ == "__main__":
    main()
