
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research_suite" / "baseline_results"

PREDICTIONS = RESULTS / "oof_predictions.csv"
FEATURES = ROOT / "research_suite" / "features" / "sure3d_oof_features.csv"

OUTPUT_CSV = RESULTS / "risk_coverage_bootstrap.csv"
OUTPUT_PLOT = RESULTS / "risk_coverage_curves.png"

SEED = 42
BOOTSTRAP_REPLICATES = 2000
RANDOM_TRIALS = 2000
COVERAGES = np.round(np.arange(0.1, 1.01, 0.1), 2)


def load_data():
    predictions = pd.read_csv(PREDICTIONS)
    features = pd.read_csv(FEATURES)

    required = {
        "case_id", "target", "model",
        "actual_error_ml", "predicted_error_ml"
    }

    if not required.issubset(predictions.columns):
        raise ValueError("Prediction file is missing required columns.")

    if not {"case_id", "oof_fold"}.issubset(features.columns):
        raise ValueError("Feature file is missing fold information.")

    if features["case_id"].duplicated().any():
        raise ValueError("Duplicate case IDs in feature file.")

    if predictions.duplicated(["case_id", "target", "model"]).any():
        raise ValueError("Duplicate prediction records.")

    data = predictions.merge(
        features[["case_id", "oof_fold"]],
        on="case_id",
        how="left",
        validate="many_to_one"
    )

    if data["oof_fold"].isna().any():
        raise ValueError("Missing OOF fold assignments.")

    values = data[
        ["actual_error_ml", "predicted_error_ml"]
    ].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Non-finite values found.")

    if (data["actual_error_ml"] < 0).any():
        raise ValueError("Negative absolute errors found.")

    return data


def prepare_model_data(target_data, model):
    group = target_data[
        target_data["model"] == model
    ].copy()

    group["risk_score"] = group.groupby(
        "oof_fold"
    )["predicted_error_ml"].rank(
        method="average",
        pct=True
    )

    group = group.sort_values(
        ["risk_score", "case_id"]
    )

    if group["case_id"].nunique() != 338:
        raise ValueError(
            f"{model}: expected 338 unique cases."
        )

    return group


def bootstrap_metrics(actual, scores, rng):
    n = len(actual)
    accepted_count = int(np.floor(0.8 * n))

    risks = []
    reductions = []

    for _ in range(BOOTSTRAP_REPLICATES):
        indices = rng.integers(0, n, size=n)

        sampled_actual = actual[indices]
        sampled_scores = scores[indices]

        order = np.argsort(sampled_scores, kind="stable")
        accepted = sampled_actual[order[:accepted_count]]

        overall_risk = sampled_actual.mean()
        selective_risk = accepted.mean()

        risks.append(selective_risk)

        if overall_risk > 0:
            reductions.append(
                100 * (1 - selective_risk / overall_risk)
            )

    risks = np.asarray(risks)
    reductions = np.asarray(reductions)

    return {
        "selective_risk_ci_low": np.percentile(risks, 2.5),
        "selective_risk_ci_high": np.percentile(risks, 97.5),
        "risk_reduction_ci_low": np.percentile(reductions, 2.5),
        "risk_reduction_ci_high": np.percentile(reductions, 97.5),
        "bootstrap_selective_risk_mean": risks.mean(),
        "bootstrap_risk_reduction_mean": reductions.mean()
    }


def random_reference(actual, rng):
    n = len(actual)
    accepted_count = int(np.floor(0.8 * n))

    risks = np.empty(RANDOM_TRIALS)

    for i in range(RANDOM_TRIALS):
        indices = rng.choice(
            n,
            size=accepted_count,
            replace=False
        )
        risks[i] = actual[indices].mean()

    return {
        "random_selective_risk_mean": risks.mean(),
        "random_selective_risk_ci_low": np.percentile(
            risks, 2.5
        ),
        "random_selective_risk_ci_high": np.percentile(
            risks, 97.5
        )
    }


def calculate_curve(group):
    group = group.sort_values(
        ["risk_score", "case_id"]
    )

    actual = group["actual_error_ml"].to_numpy()
    n = len(actual)
    overall = actual.mean()

    rows = []

    for coverage in COVERAGES:
        count = max(1, int(np.floor(coverage * n)))
        risk = actual[:count].mean()

        rows.append({
            "coverage": coverage,
            "selective_risk_ml": risk,
            "overall_risk_ml": overall
        })

    return rows


def main():
    data = load_data()
    rng = np.random.default_rng(SEED)

    summary_rows = []
    plot_data = {}

    for target, target_data in data.groupby("target"):
        actual_table = target_data[
            ["case_id", "actual_error_ml"]
        ].drop_duplicates("case_id")

        if len(actual_table) != 338:
            raise ValueError(
                f"{target}: expected 338 cases."
            )

        actual = actual_table[
            "actual_error_ml"
        ].to_numpy()

        random_result = random_reference(actual, rng)

        for model in ["Ridge", "RandomForest"]:
            group = prepare_model_data(target_data, model)

            if not group["case_id"].reset_index(
                drop=True
            ).equals(
                actual_table["case_id"].reset_index(drop=True)
            ):
                pass

            actual_by_case = group[
                "actual_error_ml"
            ].to_numpy()

            scores = group["risk_score"].to_numpy()

            bootstrap_result = bootstrap_metrics(
                actual_by_case,
                scores,
                rng
            )

            curve = calculate_curve(group)
            plot_data[(target, model)] = curve

            accepted_count = int(np.floor(0.8 * len(group)))
            ordered = group.sort_values(
                ["risk_score", "case_id"]
            )
            selective_risk = ordered[
                "actual_error_ml"
            ].iloc[:accepted_count].mean()

            overall_risk = actual_by_case.mean()
            reduction = (
                100 * (1 - selective_risk / overall_risk)
                if overall_risk > 0 else 0
            )

            summary_rows.append({
                "target": target,
                "model": model,
                "coverage": 0.8,
                "review_rate": 1 - accepted_count / len(group),
                "selective_risk_ml": selective_risk,
                "risk_reduction_percent": reduction,
                **bootstrap_result,
                **random_result
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_CSV, index=False)

    targets = sorted(data["target"].unique())

    fig, axes = plt.subplots(
        1, len(targets),
        figsize=(18, 5),
        squeeze=False
    )

    for axis, target in zip(axes[0], targets):
        target_data = data[
            data["target"] == target
        ]

        overall = target_data[
            ["case_id", "actual_error_ml"]
        ].drop_duplicates("case_id")[
            "actual_error_ml"
        ].mean()

        axis.axhline(
            overall,
            linestyle="--",
            label="Accept-all baseline"
        )

        for model in ["Ridge", "RandomForest"]:
            curve = plot_data[(target, model)]
            axis.plot(
                [row["coverage"] for row in curve],
                [row["selective_risk_ml"] for row in curve],
                marker="o",
                label=model
            )

        axis.set_title(target.replace("_absolute_error_ml", ""))
        axis.set_xlabel("Coverage")
        axis.set_ylabel("Mean absolute volume error (ml)")
        axis.grid(True, alpha=0.3)
        axis.legend()

    fig.suptitle(
        "SURE-3D Risk-versus-Coverage (Development OOF)"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, dpi=200)
    plt.close(fig)

    print("\nBOOTSTRAP RESULTS AT 80% COVERAGE")
    print(summary.round(4).to_string(index=False))

    print("\nSaved:", OUTPUT_CSV)
    print("Saved:", OUTPUT_PLOT)
    print("Bootstrap replicates:", BOOTSTRAP_REPLICATES)
    print("Random trials:", RANDOM_TRIALS)
    print("Seed:", SEED)


if __name__ == "__main__":
    main()
