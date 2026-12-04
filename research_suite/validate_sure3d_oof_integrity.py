
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("research_suite/oof")
FOLD_MANIFEST = Path("research_suite/sure3d_folds.json")
EXPECTED = {0: 68, 1: 68, 2: 68, 3: 67, 4: 67}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


fold_manifest_hash = hashlib.sha256(
    FOLD_MANIFEST.read_bytes()
).hexdigest()

errors = []
total = 0

for fold, expected_count in EXPECTED.items():
    folder = ROOT / f"fold{fold}"
    manifest = json.loads(
        (folder / "manifest.json").read_text(encoding="utf-8")
    )

    print(f"\nChecking fold {fold}...")
    check(manifest["fold"] == fold, f"Fold {fold}: manifest index mismatch")
    check(
        manifest["fold_manifest_sha256"] == fold_manifest_hash,
        f"Fold {fold}: fold manifest hash mismatch",
    )
    check(
        manifest["mc_passes"] == 4,
        f"Fold {fold}: expected four MC passes",
    )

    records = manifest["records"]
    check(
        len(records) == expected_count,
        f"Fold {fold}: incorrect record count",
    )

    for record in records:
        case_id = record["case_id"]
        case_dir = folder / case_id

        prediction_path = case_dir / "prediction.npy"
        entropy_path = case_dir / "entropy.npy"
        mi_path = case_dir / "mutual_information.npy"
        metadata_path = case_dir / "metadata.json"

        check(prediction_path.is_file(), f"{case_id}: missing prediction")
        check(entropy_path.is_file(), f"{case_id}: missing entropy")
        check(mi_path.is_file(), f"{case_id}: missing mutual information")
        check(metadata_path.is_file(), f"{case_id}: missing metadata")

        check(
            sha(prediction_path) == record["prediction_sha256"],
            f"{case_id}: prediction hash mismatch",
        )
        check(
            sha(metadata_path) == record["metadata_sha256"],
            f"{case_id}: metadata hash mismatch",
        )

        prediction = np.load(prediction_path, allow_pickle=False)
        entropy = np.load(entropy_path, allow_pickle=False)
        mi = np.load(mi_path, allow_pickle=False)

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        check(prediction.ndim == 3, f"{case_id}: prediction is not 3D")
        check(
            list(prediction.shape) == metadata["prediction_shape"],
            f"{case_id}: prediction shape mismatch",
        )
        check(
            prediction.shape == entropy.shape == mi.shape,
            f"{case_id}: array shape mismatch",
        )
        check(
            np.isin(prediction, [0, 1, 2, 3]).all(),
            f"{case_id}: invalid segmentation labels",
        )
        check(
            np.isfinite(entropy).all() and np.isfinite(mi).all(),
            f"{case_id}: non-finite uncertainty values",
        )
        check(
            entropy.min() >= 0 and entropy.max() <= 1.001,
            f"{case_id}: entropy outside normalized range",
        )
        check(
            mi.min() >= -0.001 and mi.max() <= 1.001,
            f"{case_id}: mutual information outside normalized range",
        )
        check(
            metadata["fold"] == fold,
            f"{case_id}: metadata fold mismatch",
        )
        check(
            metadata["case_id"] == case_id,
            f"{case_id}: metadata patient ID mismatch",
        )
        check(
            metadata["reference_mask_used_for_prediction"] is False,
            f"{case_id}: reference-mask flag is not false",
        )
        check(
            np.allclose(metadata["spacing_mm"], [1, 1, 1], atol=1e-3),
            f"{case_id}: unexpected voxel spacing",
        )

        total += 1

        del prediction, entropy, mi

    print(f"Fold {fold}: {len(records)} patients passed.")

print(f"\nTotal patients checked: {total}")
print("OOF integrity validation PASSED.")
