
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from common import load_checkpoint, read, sha, dump, device
from msd_data import load_splits, prepare_case
from networks import UNet3D
from volumes import sliding, uncertainty_maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=".")
    parser.add_argument("--data-project", required=True)
    parser.add_argument("--manifest", default="research_suite/sure3d_folds.json")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mc-passes", type=int, default=4)
    args = parser.parse_args()

    project = Path(args.project).resolve()
    data_project = Path(args.data_project).resolve()

    manifest_path = (project / args.manifest).resolve()
    checkpoint_path = (project / args.checkpoint).resolve()
    output = (project / args.output).resolve()
    cache_root = data_project / "data" / "stage3_cache_v1"

    manifest = read(manifest_path)
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    if args.fold < 0 or args.fold >= len(manifest["folds"]):
        raise ValueError("Invalid fold index.")

    fold = manifest["folds"][args.fold]
    held_out_ids = set(fold["held_out_ids"])

    root, splits, split_hashes = load_splits(data_project)
    available = {row["case_id"]: row for row in splits["train"]}

    if not held_out_ids.issubset(available):
        raise ValueError("Held-out IDs do not belong to training partition.")

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")

    ck = load_checkpoint(checkpoint_path)
    config = ck["config"]

    recorded_manifest = config.get("fold_manifest")
    if not recorded_manifest:
        raise ValueError("Checkpoint does not record its fold manifest.")

    if Path(recorded_manifest).resolve() != manifest_path:
        raise ValueError("Checkpoint fold-manifest path mismatch.")

    if config.get("fold_index") != args.fold:
        raise ValueError("Checkpoint fold index mismatch.")

    if config.get("selection_method") != "fixed_final_epoch":
        raise ValueError("Checkpoint was not trained with fixed final-epoch selection.")

    if set(config["case_ids"]["train"]) != set(fold["train_ids"]):
        raise ValueError("Checkpoint training IDs do not match fold manifest.")

    if set(config["case_ids"]["train"]) & held_out_ids:
        raise ValueError("Data leakage: held-out patients appear in training IDs.")

    output.mkdir(parents=True, exist_ok=True)

    channels = config["channels"]
    patch = tuple(config["patch"])

    dev = device()
    model = UNet3D(len(channels)).to(dev)
    model.load_state_dict(ck["model_state"])
    model.eval()

    records = []

    for index, case_id in enumerate(sorted(held_out_ids), 1):
        print(
            f"Fold {args.fold}: predicting {index}/{len(held_out_ids)} "
            f"{case_id}",
            flush=True,
        )

        row = available[case_id]

        # Preprocessing validates and caches the reference mask,
        # but the reference mask is never passed to prediction.
        info = prepare_case(root, row, cache_root)

        if not np.allclose(info["spacing"], [1, 1, 1], atol=1e-3):
            raise ValueError(f"Unexpected spacing for {case_id}")

        images = np.load(
            cache_root / case_id / "images.npy",
            mmap_mode="r",
        )

        if args.mc_passes > 0:
            probabilities, entropy, mutual_information = uncertainty_maps(
                model,
                images,
                dev,
                patch,
                channels,
                passes=args.mc_passes,
            )
        else:
            probabilities = sliding(model, images, dev, patch, channels)
            entropy = None
            mutual_information = None

        prediction = probabilities.argmax(axis=0).astype(np.uint8)

        case_dir = output / case_id
        case_dir.mkdir()

        np.save(case_dir / "prediction.npy", prediction)

        if entropy is not None:
            np.save(case_dir / "entropy.npy", entropy.astype(np.float16))
            np.save(
                case_dir / "mutual_information.npy",
                mutual_information.astype(np.float16),
            )

        metadata = {
            "case_id": case_id,
            "fold": args.fold,
            "checkpoint_sha256": sha(checkpoint_path),
            "fold_manifest_sha256": manifest_hash,
            "canonical_affine": info["canonical_affine"],
            "canonical_shape": info["canonical_shape"],
            "spacing_mm": info["spacing"],
            "prediction_shape": list(prediction.shape),
            "mc_passes": args.mc_passes,
            "reference_mask_used_for_prediction": False,
        }

        dump(case_dir / "metadata.json", metadata)

        records.append({
            "case_id": case_id,
            "prediction_sha256": sha(case_dir / "prediction.npy"),
            "metadata_sha256": sha(case_dir / "metadata.json"),
        })

        del images, probabilities, prediction
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    dump(output / "manifest.json", {
        "method": "SURE-3D out-of-fold predictions",
        "fold": args.fold,
        "checkpoint_sha256": sha(checkpoint_path),
        "fold_manifest_sha256": manifest_hash,
        "source_train_split_hashes": split_hashes,
        "mc_passes": args.mc_passes,
        "records": records,
        "reference_masks_used_for_prediction": False,
    })

    print(f"Completed fold {args.fold}: {len(records)} predictions.")
    print("Output:", output)


if __name__ == "__main__":
    main()
