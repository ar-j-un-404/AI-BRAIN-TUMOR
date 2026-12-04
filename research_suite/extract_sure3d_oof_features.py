
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.reliability import extract_sure3d_features

PROJECT = Path(__file__).resolve().parents[1]
OOF_ROOT = PROJECT / "research_suite" / "oof"
OUTPUT_DIR = PROJECT / "research_suite" / "features"
OUTPUT_CSV = OUTPUT_DIR / "sure3d_oof_features.csv"
OUTPUT_MANIFEST = OUTPUT_DIR / "feature_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}. "
            "Do not overwrite existing research outputs."
        )

    records = []
    provenance = []

    for fold in range(5):
        fold_dir = OOF_ROOT / f"fold{fold}"
        if not fold_dir.is_dir():
            raise FileNotFoundError(f"Missing fold directory: {fold_dir}")

        patient_dirs = sorted(p for p in fold_dir.iterdir() if p.is_dir())

        for patient_dir in patient_dirs:
            case_id = patient_dir.name
            metadata_path = patient_dir / "metadata.json"
            prediction_path = patient_dir / "prediction.npy"
            entropy_path = patient_dir / "entropy.npy"
            mi_path = patient_dir / "mutual_information.npy"

            for path in (
                metadata_path,
                prediction_path,
                entropy_path,
                mi_path,
            ):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing file: {path}")

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

            if metadata["case_id"] != case_id:
                raise ValueError(f"Case ID mismatch: {case_id}")

            if int(metadata["fold"]) != fold:
                raise ValueError(f"Fold mismatch: {case_id}")

            if metadata.get("reference_mask_used_for_prediction") is not False:
                raise ValueError(
                    f"Reference-mask provenance check failed: {case_id}"
                )

            prediction = np.load(prediction_path, allow_pickle=False)
            entropy = np.load(entropy_path, allow_pickle=False)
            mutual_information = np.load(mi_path, allow_pickle=False)

            if prediction.ndim != 3:
                raise ValueError(f"Prediction is not 3D: {case_id}")

            if not np.issubdtype(prediction.dtype, np.integer):
                raise ValueError(f"Prediction labels are not integer: {case_id}")

            if not set(np.unique(prediction).tolist()).issubset({0, 1, 2, 3}):
                raise ValueError(f"Invalid prediction labels: {case_id}")

            if entropy.shape != prediction.shape:
                raise ValueError(f"Entropy shape mismatch: {case_id}")

            if mutual_information.shape != prediction.shape:
                raise ValueError(f"MI shape mismatch: {case_id}")

            spacing = metadata["spacing_mm"]

            features = extract_sure3d_features(
                segmentation=prediction,
                spacing_mm=spacing,
                entropy=entropy,
                mutual_information=mutual_information,
            )

            record = {
                "case_id": case_id,
                "oof_fold": fold,
            }

            for region, values in features["subregions"].items():
                for feature_name, value in values.items():
                    record[f"{region}_{feature_name}"] = value

            records.append(record)

            provenance.append({
                "case_id": case_id,
                "fold": fold,
                "metadata_sha256": sha256_file(metadata_path),
                "prediction_sha256": sha256_file(prediction_path),
                "entropy_sha256": sha256_file(entropy_path),
                "mutual_information_sha256": sha256_file(mi_path),
                "reference_mask_used_for_prediction": False,
            })

        print(f"Fold {fold}: extracted {len(patient_dirs)} patients")

    dataframe = pd.DataFrame(records)

    if len(dataframe) != 338:
        raise ValueError(f"Expected 338 patients, found {len(dataframe)}")

    if dataframe["case_id"].duplicated().any():
        raise ValueError("Duplicate patient IDs detected")

    if dataframe.isna().any().any():
        raise ValueError("Feature matrix contains missing values")

    if not np.isfinite(
        dataframe.select_dtypes(include=[np.number]).to_numpy()
    ).all():
        raise ValueError("Feature matrix contains non-finite values")

    OUTPUT_DIR.mkdir(parents=True)

    dataframe.to_csv(OUTPUT_CSV, index=False)

    manifest = {
        "method": "SURE-3D OOF inference-only feature extraction",
        "feature_version": "SURE-3D-feature-extraction-v1",
        "patients": len(dataframe),
        "fold_counts": {
            str(fold): int((dataframe["oof_fold"] == fold).sum())
            for fold in range(5)
        },
        "feature_columns": [
            column for column in dataframe.columns
            if column not in ("case_id", "oof_fold")
        ],
        "reference_masks_used_for_features": False,
        "records": provenance,
        "csv_sha256": sha256_file(OUTPUT_CSV),
    }

    OUTPUT_MANIFEST.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nFEATURE EXTRACTION PASSED")
    print("Patients:", len(dataframe))
    print("Feature count:", len(manifest["feature_columns"]))
    print("CSV:", OUTPUT_CSV)
    print("Manifest:", OUTPUT_MANIFEST)
    print("\nFeature columns:")
    print("\n".join(manifest["feature_columns"]))


if __name__ == "__main__":
    main()
