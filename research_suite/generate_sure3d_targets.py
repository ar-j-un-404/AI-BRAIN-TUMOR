
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from msd_data import load_splits, prepare_case, sha256


REGIONS = {
    "WT": (1, 2, 3),
    "TC": (2, 3),
    "ET": (3,),
}


def file_sha256(path):
    return sha256(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=".")
    parser.add_argument("--data-project", required=True)
    args = parser.parse_args()

    project = Path(args.project).resolve()
    data_project = Path(args.data_project).resolve()

    fold_manifest_path = project / "research_suite/sure3d_folds.json"
    oof_root = project / "research_suite/oof"
    output_dir = project / "research_suite/targets"

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Preserve existing results; choose a new output location."
        )

    fold_manifest = json.loads(
        fold_manifest_path.read_text(encoding="utf-8")
    )
    fold_manifest_hash = hashlib.sha256(
        fold_manifest_path.read_bytes()
    ).hexdigest()

    if fold_manifest["n_folds"] != 5:
        raise ValueError("Expected exactly five folds.")

    heldout_to_fold = {}
    for fold_info in fold_manifest["folds"]:
        fold = int(fold_info["fold"])
        for case_id in fold_info["held_out_ids"]:
            if case_id in heldout_to_fold:
                raise ValueError(f"Patient assigned to multiple folds: {case_id}")
            heldout_to_fold[case_id] = fold

    root, partitions, split_hashes = load_splits(data_project)
    train_rows = partitions["train"]

    train_ids = {row["case_id"] for row in train_rows}
    if len(train_ids) != 338:
        raise ValueError(f"Expected 338 development patients, got {len(train_ids)}")

    if set(heldout_to_fold) != train_ids:
        raise ValueError("Fold held-out IDs do not exactly match development patients.")

    cache_root = data_project / "data" / "stage3_cache_v1"

    # Build and verify the OOF record lookup.
    oof_records = {}
    oof_manifest_hashes = {}

    for fold in range(5):
        folder = oof_root / f"fold{fold}"
        manifest_path = folder / "manifest.json"

        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if manifest["fold"] != fold:
            raise ValueError(f"OOF manifest fold mismatch: {fold}")

        if manifest["fold_manifest_sha256"] != fold_manifest_hash:
            raise ValueError(f"Fold manifest hash mismatch in fold {fold}")

        oof_manifest_hashes[str(fold)] = file_sha256(manifest_path)

        for record in manifest["records"]:
            case_id = record["case_id"]
            if case_id in oof_records:
                raise ValueError(f"Duplicate OOF prediction: {case_id}")
            if heldout_to_fold.get(case_id) != fold:
                raise ValueError(
                    f"{case_id} is not held out in its prediction fold."
                )
            oof_records[case_id] = (folder, record)

    if set(oof_records) != train_ids:
        raise ValueError("OOF predictions do not exactly match development patients.")

    output_dir.mkdir(parents=True)

    output_csv = output_dir / "sure3d_volume_error_targets.csv"
    rows_written = 0

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = None

        for index, row in enumerate(train_rows, start=1):
            case_id = row["case_id"]
            fold = heldout_to_fold[case_id]
            folder, record = oof_records[case_id]
            case_dir = folder / case_id

            prediction_path = case_dir / "prediction.npy"
            metadata_path = case_dir / "metadata.json"

            if file_sha256(prediction_path) != record["prediction_sha256"]:
                raise ValueError(f"{case_id}: prediction hash mismatch")
            if file_sha256(metadata_path) != record["metadata_sha256"]:
                raise ValueError(f"{case_id}: metadata hash mismatch")

            prediction = np.load(prediction_path, allow_pickle=False)
            prediction_metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

            if prediction_metadata["case_id"] != case_id:
                raise ValueError(f"{case_id}: prediction metadata ID mismatch")
            if prediction_metadata["fold"] != fold:
                raise ValueError(f"{case_id}: prediction fold mismatch")
            if prediction_metadata["reference_mask_used_for_prediction"] is not False:
                raise ValueError(f"{case_id}: reference mask used for prediction")

            # This validates the source files and cached reference mask.
            cache_info = prepare_case(root, row, cache_root)
            mask_path = cache_root / case_id / "masks.npy"

            if file_sha256(mask_path) != cache_info["cache_hashes"]["masks.npy"]:
                raise ValueError(f"{case_id}: cached reference mask hash mismatch")

            reference = np.load(mask_path, mmap_mode="r", allow_pickle=False)

            if prediction.shape != reference.shape:
                raise ValueError(f"{case_id}: prediction/reference shape mismatch")
            if prediction.ndim != 3:
                raise ValueError(f"{case_id}: prediction must be 3D")
            if not np.isin(prediction, [0, 1, 2, 3]).all():
                raise ValueError(f"{case_id}: invalid prediction labels")
            if not np.isin(reference, [0, 1, 2, 3]).all():
                raise ValueError(f"{case_id}: invalid reference labels")

            affine = np.asarray(cache_info["canonical_affine"], dtype=np.float64)
            voxel_volume_mm3 = abs(float(np.linalg.det(affine[:3, :3])))

            if not np.isfinite(voxel_volume_mm3) or voxel_volume_mm3 <= 0:
                raise ValueError(f"{case_id}: invalid physical voxel volume")

            voxel_volume_ml = voxel_volume_mm3 / 1000.0

            result = {
                "case_id": case_id,
                "oof_fold": fold,
                "voxel_volume_mm3": voxel_volume_mm3,
                "reference_mask_sha256": cache_info["cache_hashes"]["masks.npy"],
            }

            for region, labels in REGIONS.items():
                pred_count = int(np.isin(prediction, labels).sum())
                ref_count = int(np.isin(reference, labels).sum())

                pred_ml = pred_count * voxel_volume_ml
                ref_ml = ref_count * voxel_volume_ml
                abs_error_ml = abs(pred_ml - ref_ml)

                relative_error_pct = (
                    abs_error_ml / ref_ml * 100.0
                    if ref_ml > 0
                    else None
                )

                result[f"{region}_predicted_ml"] = pred_ml
                result[f"{region}_reference_ml"] = ref_ml
                result[f"{region}_absolute_error_ml"] = abs_error_ml
                result[f"{region}_relative_error_pct"] = relative_error_pct
                result[f"{region}_reference_volume_zero"] = ref_ml == 0

            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(result.keys()))
                writer.writeheader()

            writer.writerow(result)
            rows_written += 1

            del prediction, reference

            if index % 25 == 0 or index == len(train_rows):
                print(f"Generated targets: {index}/{len(train_rows)}")

    if rows_written != 338:
        raise ValueError(f"Expected 338 target rows, wrote {rows_written}")

    metadata = {
        "method": "oof_reference_volume_error_targets_v1",
        "patients": rows_written,
        "regions": REGIONS,
        "target_units": {
            "volume": "ml",
            "absolute_error": "ml",
            "relative_error": "percent of reference volume",
        },
        "voxel_volume_method": "absolute determinant of canonical affine 3x3",
        "prediction_source": "five-fold out-of-fold predictions",
        "reference_masks_used_for": "target generation only",
        "reference_masks_used_for_prediction": False,
        "development_partition_only": True,
        "validation_and_internal_test_used": False,
        "fold_manifest_sha256": fold_manifest_hash,
        "oof_manifest_sha256": oof_manifest_hashes,
        "split_hashes": split_hashes,
        "csv_sha256": file_sha256(output_csv),
    }

    (output_dir / "target_manifest.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nTARGET GENERATION PASSED")
    print("Patients:", rows_written)
    print("CSV:", output_csv)
    print("Manifest:", output_dir / "target_manifest.json")


if __name__ == "__main__":
    main()
