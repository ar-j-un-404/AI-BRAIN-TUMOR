
from pathlib import Path

target = Path(__file__).with_name("train3d.py")
source = target.read_text(encoding="utf-8")

replacements = [
(
"""    root, splits, split_hashes = load_splits(project)
    selected = {s: splits[s][:args.pilot_train if s=='train' else args.pilot_validation] if args.pilot else splits[s]
                for s in ['train','validation']}
""",
"""    root, splits, split_hashes = load_splits(project)

    if args.fold_manifest:
        if args.pilot:
            raise ValueError("Pilot mode cannot be combined with fold mode.")
        manifest = read(Path(args.fold_manifest))
        folds = manifest["folds"]
        if args.fold_index < 0 or args.fold_index >= len(folds):
            raise ValueError("Invalid fold index.")

        fold = folds[args.fold_index]
        train_ids = set(fold["train_ids"])
        held_out_ids = set(fold["held_out_ids"])
        available = {row["case_id"]: row for row in splits["train"]}

        if train_ids & held_out_ids:
            raise ValueError("Training and held-out patients overlap.")
        if train_ids | held_out_ids != set(available):
            raise ValueError("Fold does not exactly cover the training partition.")

        selected = {
            "train": [available[cid] for cid in sorted(train_ids)],
            "validation": [],
        }
        print(
            f"FOLD {args.fold_index}: "
            f"train={len(selected['train'])}, "
            f"held_out={len(held_out_ids)}",
            flush=True,
        )
    else:
        selected = {
            s: splits[s][:args.pilot_train if s == "train" else args.pilot_validation]
            if args.pilot else splits[s]
            for s in ["train", "validation"]
        }
"""
),
(
"""        'split_sha256':split_hashes,'code_sha256':code_hashes(),'torch_version':str(torch.__version__)}
""",
"""        'split_sha256':split_hashes,'code_sha256':code_hashes(),'torch_version':str(torch.__version__),
        'fold_manifest':str(Path(args.fold_manifest).resolve()) if args.fold_manifest else None,
        'fold_index':args.fold_index if args.fold_manifest else None,
        'selection_method':'fixed_final_epoch' if args.fold_manifest else 'best_validation_dice'}
"""
),
(
"""        if epoch%args.validate_every==0 or epoch==args.epochs:
""",
"""        if not args.fold_manifest and (epoch%args.validate_every==0 or epoch==args.epochs):
"""
),
(
"""        entry['seconds']=time.perf_counter()-began; history.append(entry); dump(out/'history.json',history)
""",
"""        if args.fold_manifest and epoch == args.epochs:
            save_checkpoint(out/'best.pt', {
                'model_state': model.state_dict(),
                'config': config,
                'epoch': epoch,
                'validation': None,
                'selection': 'fixed final epoch; no held-out fold used for selection',
                'data_fingerprint_sha256': sha(out/'fingerprints.json'),
            })
            print('Saved fixed final-epoch fold checkpoint.', flush=True)

        entry['seconds']=time.perf_counter()-began; history.append(entry); dump(out/'history.json',history)
"""
),
(
"""    dump(out/'completion.json',{'best_validation_mean_regional_dice':best,'checkpoint_sha256':sha(out/'best.pt'),
        'internal_test_opened':False,'external_validation':False,'pilot':args.pilot})
""",
"""    dump(out/'completion.json', {
        'best_validation_mean_regional_dice': None if args.fold_manifest else best,
        'checkpoint_sha256': sha(out/'best.pt'),
        'internal_test_opened': False,
        'external_validation': False,
        'pilot': args.pilot,
        'fold_index': args.fold_index if args.fold_manifest else None,
        'selection_method': 'fixed_final_epoch' if args.fold_manifest else 'best_validation_dice',
    })
"""
),
(
"""    p.add_argument('--resume',action='store_true'); p.add_argument('--smoke-only',action='store_true'); return p
""",
"""    p.add_argument('--resume',action='store_true'); p.add_argument('--smoke-only',action='store_true')
    p.add_argument('--fold-manifest',default=None)
    p.add_argument('--fold-index',type=int,default=0)
    return p
"""
),
]

for old, new in replacements:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match, found {count}. "
            "No changes written."
        )
    source = source.replace(old, new, 1)

backup = target.with_suffix(".py.before_sure3d_folds")
if backup.exists():
    raise FileExistsError(f"Backup already exists: {backup}")

backup.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
target.write_text(source, encoding="utf-8")

print("Fold support added.")
print("Backup:", backup)
print("Updated:", target)
