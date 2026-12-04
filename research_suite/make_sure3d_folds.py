
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SPLIT_DIR = Path(r"C:\Users\ARJUN\Downloads\BrainTumor_AI_Stage2\BrainTumor_AI_Stage2\data\splits")
OUTPUT = PROJECT / "research_suite" / "sure3d_folds.json"
TRAIN_CSV = SPLIT_DIR / "train.csv"


SEED = 42
N_FOLDS = 5


def main():
    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(TRAIN_CSV)

    with TRAIN_CSV.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames or []

    id_field = next(
        (name for name in ("case_id", "case", "id") if name in fields),
        None,
    )
    if id_field is None:
        raise ValueError(f"Cannot identify patient ID column. Columns: {fields}")

    case_ids = [row[id_field] for row in rows]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate patient IDs in training split.")

    if len(case_ids) < N_FOLDS:
        raise ValueError("Not enough patients for five folds.")

    rng = np.random.default_rng(SEED)
    shuffled = np.array(case_ids, dtype=object)
    rng.shuffle(shuffled)

    folds = [[] for _ in range(N_FOLDS)]
    for index, case_id in enumerate(shuffled):
        folds[index % N_FOLDS].append(str(case_id))

    all_ids = set(case_ids)
    held_out = []

    for fold in folds:
        if held_out and set(fold) & set(held_out):
            raise RuntimeError("Patient overlap detected.")
        held_out.extend(fold)

    if set(held_out) != all_ids:
        raise RuntimeError("Fold coverage check failed.")

    payload = {
        "method": "deterministic_patient_level_5_fold",
        "seed": SEED,
        "n_folds": N_FOLDS,
        "source": "data/splits/train.csv",
        "train_csv_sha256": hashlib.sha256(
            TRAIN_CSV.read_bytes()
        ).hexdigest(),
        "total_patients": len(case_ids),
        "folds": [
            {
                "fold": i,
                "train_ids": sorted(all_ids - set(validation_ids)),
                "held_out_ids": sorted(validation_ids),
            }
            for i, validation_ids in enumerate(folds)
        ],
    }

    OUTPUT.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("SURE-3D fold manifest created.")
    print("Patients:", len(case_ids))
    print("Folds:", N_FOLDS)

    for fold in payload["folds"]:
        print(
            f"Fold {fold['fold']}: "
            f"train={len(fold['train_ids'])}, "
            f"held_out={len(fold['held_out_ids'])}"
        )

    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
