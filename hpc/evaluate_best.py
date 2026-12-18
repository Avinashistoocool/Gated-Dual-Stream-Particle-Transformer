"""Evaluate one completed wide run's frozen best-validation checkpoint on test."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from data.jetclass_cache import CLASS_LIST, CachedJetLoader, build_cache
from gds_part_colab import GDSParT, GDSParTConfig
from hpc.verify_matched_manifest import verify as verify_frozen_manifest
from train_gds_part import _jsonable, evaluate


def preflight(run):
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    args = results["args"]
    history = results["history"]
    if args.get("embedding_mode") != "wide" or args.get("test") is not None:
        raise ValueError("Expected a wide training run that has never used the test split")
    if [epoch["epoch"] for epoch in history] != list(range(1, args["epochs"] + 1)):
        raise ValueError("Training must finish all requested epochs before test evaluation")
    if "test" in results or (run / "test_predictions.npz").exists() or (
        run / "test_eval_started"
    ).exists():
        raise FileExistsError("Test evaluation already started or completed for this RUN")
    if not (run / "best.pt").is_file():
        raise FileNotFoundError(f"Missing best-validation checkpoint: {run / 'best.pt'}")
    return results, args


def verify_test(test_dir, manifest_path):
    hashes = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {key[5:]: sha for key, sha in hashes.items() if key.startswith("test/")}
    actual = {p.name for p in test_dir.glob("*.root")}
    if not expected or actual != set(expected):
        raise ValueError("Test split filenames do not match the source SHA256 manifest")
    for name, sha in sorted(expected.items()):
        with (test_dir / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Test file SHA256 mismatch: {name}")


def evaluate_once(run, test_dir, manifest_path, frozen_manifest_path):
    results, args = preflight(run)
    if not torch.cuda.is_available():
        raise RuntimeError("Held-out evaluation must run in a scheduled GPU job")
    verify_test(test_dir, manifest_path)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    config = GDSParTConfig(**checkpoint["config"])
    if config.embedding_mode != "wide":
        raise ValueError("Best checkpoint does not contain the wide embedding")
    best = max(results["history"], key=lambda epoch: epoch["val_acc"])
    if checkpoint["epoch"] + 1 != best["epoch"] or checkpoint["val_acc"] != best["val_acc"]:
        raise ValueError("Best checkpoint disagrees with validation-only selection")
    model = GDSParT(config).cuda()
    model.load_state_dict(checkpoint["model_state"], strict=True)

    cache = Path(args["cache_dir"]) / f"test_{test_dir.name}_all_{config.max_particles}"
    build_cache(str(test_dir), str(cache), max_particles=config.max_particles,
                jets_per_class=None)
    frozen_attestation = verify_frozen_manifest(
        test_dir.parent, Path(args["cache_dir"]), frozen_manifest_path,
    )
    loader = CachedJetLoader(str(cache), args["eval_batch_size"], shuffle=False,
                             seed=args["seed"])
    marker = run / "test_eval_started"
    fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(dt.datetime.now().isoformat(timespec="seconds") + "\n")

    metrics = evaluate(model, loader, "cuda", len(CLASS_LIST), class_names=CLASS_LIST,
                       use_amp=bool(args["amp"]), max_pairs=2 * args["max_pairs_per_step"])
    scores, labels = metrics.pop("scores"), metrics.pop("labels")
    predictions = run / "test_predictions.npz"
    temporary_predictions = run / "test_predictions.tmp.npz"
    np.savez_compressed(temporary_predictions, scores=scores, labels=labels,
                        class_names=np.array(CLASS_LIST))
    os.replace(temporary_predictions, predictions)
    results["test"] = _jsonable(metrics)
    results["args"]["test"] = str(test_dir)
    with (run / "best.pt").open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    with manifest_path.open("rb") as stream:
        manifest_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    results["test_evaluation"] = {
        "best_checkpoint_sha256": checkpoint_sha256,
        "source_manifest_sha256": manifest_sha256,
        "best_validation_epoch": best["epoch"],
        **frozen_attestation,
    }
    temporary_results = run / "results.tmp.json"
    temporary_results.write_text(json.dumps(results, indent=2, default=float),
                                 encoding="utf-8")
    os.replace(temporary_results, run / "results.json")
    with (run / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "time": dt.datetime.now().isoformat(timespec="seconds"), "kind": "final_test",
            "epoch": best["epoch"], "accuracy": metrics["accuracy"],
            "auc_macro_ovo": metrics["auc_macro_ovo"], "n_jets": metrics["n_jets"],
        }) + "\n")
    print(f"Held-out test on {metrics['n_jets']:,} jets, best validation epoch "
          f"{best['epoch']}: accuracy={metrics['accuracy']:.4f}, "
          f"AUC={metrics['auc_macro_ovo']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--data_hashes", type=Path, required=True)
    parser.add_argument("--frozen_manifest", type=Path, required=True)
    args = parser.parse_args()
    evaluate_once(args.run, args.test, args.data_hashes, args.frozen_manifest)


if __name__ == "__main__":
    main()
