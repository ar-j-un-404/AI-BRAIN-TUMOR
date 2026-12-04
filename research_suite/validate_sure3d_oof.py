
import json
from pathlib import Path

ROOT = Path("research_suite/oof")
EXPECTED = {0: 68, 1: 68, 2: 68, 3: 67, 4: 67}

all_ids = []
errors = []

for fold, expected_count in EXPECTED.items():
    folder = ROOT / f"fold{fold}"
    manifest_path = folder / "manifest.json"

    if not manifest_path.is_file():
        errors.append(f"Fold {fold}: missing manifest.json")
        continue

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records", [])
    ids = [r["case_id"] for r in records]

    print(f"\nFold {fold}: {len(ids)}/{expected_count} records")

    if len(ids) != expected_count:
        errors.append(f"Fold {fold}: incorrect record count")

    if len(ids) != len(set(ids)):
        errors.append(f"Fold {fold}: duplicate patient IDs")

    for record in records:
        case_dir = folder / record["case_id"]
        prediction = case_dir / "prediction.npy"
        metadata = case_dir / "metadata.json"

        if not prediction.is_file():
            errors.append(f"Missing prediction: {prediction}")

        if not metadata.is_file():
            errors.append(f"Missing metadata: {metadata}")

    all_ids.extend(ids)

print("\nTotal records:", len(all_ids))
print("Unique patients:", len(set(all_ids)))

if len(all_ids) != 338:
    errors.append("Expected exactly 338 total predictions")

if len(set(all_ids)) != len(all_ids):
    errors.append("Patients appear in multiple folds")

if errors:
    print("\nVALIDATION FAILED")
    for error in errors:
        print("-", error)
else:
    print("\nOOF STRUCTURAL VALIDATION PASSED")
