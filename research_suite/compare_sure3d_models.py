from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "research_suite" / "baseline_results" / "oof_predictions.csv"
FEATURES = ROOT / "research_suite" / "features" / "sure3d_oof_features.csv"
OUTPUT = ROOT / "research_suite" / "baseline_results"

MODELS = ["Ridge", "RandomForest"]
COVERAGES = np.linspace(0.1, 1.0, 10)
TARGET_COVERAGE = 0.80
BOOTSTRAP_REPLICATES = 2000
SEED = 42


def load_data():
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
        raise ValueError("Feature file is missing case_id or oof_fold.")

    if features["case_id"].duplicated().any():
        raise ValueError("Duplicate case_id values in feature file.")

    if predictions.duplicated(["case_id", "target", "model"]).any():
        raise ValueError("Duplicate case-target-model prediction rows.")

    data = predictions.merge(
        features[["case_id", "oof_fold"]],
        on="case_id",
        how="left",
        validate="many_to_one"
    )

    if data["oof_fold"].isna().any():
        raise ValueError("Some predictions have no OOF fold mapping.")

    if not np.isfinite(
        data[["actual_error_ml", "predicted_error_ml"]].to_numpy()
    ).all():
        raise ValueError("Non-finite values found in prediction data.")

    return data


def prepare_target(data, target):
    subset = data[
        (data["target"] == target)
        & (data["model"].isin(MODELS))
    ].copy()

    actual_counts = subset.groupby("case_id")["actual_error_ml"].nunique()
    if (actual_counts != 1).any():
        raise ValueError(f"Inconsistent actual errors for {target}.")

    actual = (
        subset[["case_id", "oof_fold", "actual_error_ml"]]
        .drop_duplicates("case_id")
        .set_index("case_id")
        .sort_index()
    )

    wide = subset.pivot(
        index="case_id",
        columns="model",
        values="predicted_error_ml"
    ).sort_index()

    if not set(MODELS).issubset(wide.columns):
        raise ValueError(f"Missing model predictions for {target}.")

    if not actual.index.equals(wide.index):
        raise ValueError(f"Case alignment failure for {target}.")

    result = actual.join(wide, validate="one_to_one")

    if result[MODELS].isna().any().any():
        raise ValueError(f"Missing model predictions for {target}.")

    return result.reset_index()


def foldwise_percentile_scores(frame, model):
    scores = pd.Series(index=frame.index, dtype=float)

    for _, indices in frame.groupby("oof_fold").groups.items():
        values = frame.loc[indices, model]
        scores.loc[indices] = values.rank(method="average", pct=True)

    return scores


def selective_risk(actual, scores, coverage):
    count = max(1, int(np.floor(coverage * len(actual))))
    selected = np.argsort(scores, kind="mergesort")[:count]
    return float(np.mean(actual[selected]))


def metrics_for_sample(frame):
    actual = frame["actual_error_ml"].to_numpy()
    risks = {}

    for model in MODELS:
        scores = foldwise_percentile_scores(frame, model).to_numpy()

        risk_80 = selective_risk(
            actual, scores, TARGET_COVERAGE
        )

        curve = np.array([
            selective_risk(actual, scores, coverage)
            for coverage in COVERAGES
        ])

        # Normalize AURC over the evaluated coverage interval [0.1, 1.0].
        aurc = float(
            np.trapezoid(curve, COVERAGES)
            / (COVERAGES[-1] - COVERAGES[0])
        )

        risks[model] = {
            "risk_80": risk_80,
            "aurc": aurc,
        }

    return risks


def stratified_bootstrap_sample(frame, rng):
    samples = []

    for _, group in frame.groupby("oof_fold", sort=True):
        positions = rng.integers(0, len(group), size=len(group))
        samples.append(group.iloc[positions].copy())

    return pd.concat(samples, ignore_index=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    rng = np.random.default_rng(SEED)

    targets = sorted(data["target"].unique())
    observed_rows = []
    bootstrap_rows = []

    for target in targets:
        frame = prepare_target(data, target)
        observed = metrics_for_sample(frame)

        observed_risk_difference = (
            observed["RandomForest"]["risk_80"]
            - observed["Ridge"]["risk_80"]
        )
        observed_aurc_difference = (
            observed["RandomForest"]["aurc"]
            - observed["Ridge"]["aurc"]
        )

        observed_rows.append({
            "target": target,
            "n_cases": len(frame),
            "coverage": TARGET_COVERAGE,
            "ridge_selective_risk_ml": observed["Ridge"]["risk_80"],
            "rf_selective_risk_ml": observed["RandomForest"]["risk_80"],
            "rf_minus_ridge_risk_ml": observed_risk_difference,
            "ridge_aurc_ml": observed["Ridge"]["aurc"],
            "rf_aurc_ml": observed["RandomForest"]["aurc"],
            "rf_minus_ridge_aurc_ml": observed_aurc_difference,
        })

        for replicate in range(BOOTSTRAP_REPLICATES):
            sample = stratified_bootstrap_sample(frame, rng)
            result = metrics_for_sample(sample)

            bootstrap_rows.append({
                "target": target,
                "replicate": replicate,
                "rf_minus_ridge_risk_ml": (
                    result["RandomForest"]["risk_80"]
                    - result["Ridge"]["risk_80"]
                ),
                "rf_minus_ridge_aurc_ml": (
                    result["RandomForest"]["aurc"]
                    - result["Ridge"]["aurc"]
                ),
            })

        print(f"Completed paired bootstrap: {target}")

    observed_df = pd.DataFrame(observed_rows)
    bootstrap_df = pd.DataFrame(bootstrap_rows)

    summary_rows = []

    for _, row in observed_df.iterrows():
        target = row["target"]
        boot = bootstrap_df[bootstrap_df["target"] == target]

        risk_diff = boot["rf_minus_ridge_risk_ml"].to_numpy()
        aurc_diff = boot["rf_minus_ridge_aurc_ml"].to_numpy()

        risk_ci = np.percentile(risk_diff, [2.5, 97.5])
        aurc_ci = np.percentile(aurc_diff, [2.5, 97.5])

        summary_rows.append({
            "target": target,
            "observed_rf_minus_ridge_risk_ml":
                row["rf_minus_ridge_risk_ml"],
            "risk_difference_ci_lower": risk_ci[0],
            "risk_difference_ci_upper": risk_ci[1],
            "bootstrap_probability_rf_lower_risk":
                float(np.mean(risk_diff < 0)),
            "observed_rf_minus_ridge_aurc_ml":
                row["rf_minus_ridge_aurc_ml"],
            "aurc_difference_ci_lower": aurc_ci[0],
            "aurc_difference_ci_upper": aurc_ci[1],
            "bootstrap_probability_rf_lower_aurc":
                float(np.mean(aurc_diff < 0)),
        })

    observed_df.to_csv(
        OUTPUT / "paired_model_comparison_observed.csv",
        index=False
    )
    bootstrap_df.to_csv(
        OUTPUT / "paired_model_comparison_bootstrap.csv",
        index=False
    )
    pd.DataFrame(summary_rows).to_csv(
        OUTPUT / "paired_model_comparison_summary.csv",
        index=False
    )

    print("\nObserved comparison:")
    print(observed_df.round(4).to_string(index=False))

    print("\nPaired bootstrap summary:")
    print(pd.DataFrame(summary_rows).round(4).to_string(index=False))

    print("\nSaved comparison files in:")
    print(OUTPUT)


if __name__ == "__main__":
    main()