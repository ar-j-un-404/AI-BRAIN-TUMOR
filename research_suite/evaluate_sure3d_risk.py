
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "research_suite" / "baseline_results" / "oof_predictions.csv"
OUTPUT = ROOT / "research_suite" / "baseline_results" / "risk_metrics.csv"



df = pd.read_csv(INPUT)
results = []

for target, target_df in df.groupby("target"):
    threshold = target_df["actual_error_ml"].quantile(0.75)

    for model, group in target_df.groupby("model"):
        actual = group["actual_error_ml"].to_numpy()
        predicted = group["predicted_error_ml"].to_numpy()

        actual_high = (actual >= threshold).astype(int)
        predicted_high = (predicted >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            actual_high, predicted_high, labels=[0, 1]
        ).ravel()

        results.append({
            "target": target,
            "model": model,
            "high_error_threshold_ml": threshold,
            "high_error_cases": int(actual_high.sum()),
            "AUROC": roc_auc_score(actual_high, predicted),
            "average_precision": average_precision_score(
                actual_high, predicted
            ),
            "precision": precision_score(
                actual_high, predicted_high, zero_division=0
            ),
            "recall": recall_score(
                actual_high, predicted_high, zero_division=0
            ),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
        })

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT, index=False)

print("\nSURE-3D HIGH-ERROR DETECTION RESULTS")
print(result_df.round(4).to_string(index=False))
print("\nSaved:", OUTPUT)
print("\nDefinition: high error = top 25% of actual errors per region.")
