"""Resume-safe extraction and full-dataset PCA of all jets in one JetClass split.

The source cache and checkpoint are read-only. Work products are written under
--output-dir. `--extract-only` allows fitting/rendering to run later without
repeating inference. No jets are subsampled.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data.jetclass_cache import CLASS_LIST, CachedJetLoader, pairwise_features
from gds_part_colab import GDSParT, GDSParTConfig
from latent_hooks import classifier_input, verify_root_rows


def extract(args, cache, out, checkpoint):
    offsets = np.load(cache / "offsets.npy", mmap_mode="r")
    labels = np.load(cache / "labels.npy", mmap_mode="r")
    n = len(labels)
    class_size = 100_000 if args.split == "test" else 1_000_000
    if n != 10 * class_size or not np.array_equal(np.bincount(labels, minlength=10),
                                                   np.full(10, class_size)):
        raise ValueError(f"Expected complete {args.split} cache with {class_size:,} in each class")
    if any(not np.all(labels[k * class_size:(k + 1) * class_size] == k)
           for k in range(10)):
        raise ValueError("Full-view class mapping requires contiguous cache class blocks")
    meta = json.loads((cache / "meta.json").read_text())
    cfg = GDSParTConfig(**checkpoint["config"])
    if cfg.n_classes != 10 or cfg.embed_dim != 128 or cfg.n_cls_layers == 0:
        raise ValueError("Expected the reported 128D class-token checkpoint")
    if meta["classes"] != CLASS_LIST or meta["max_particles"] != cfg.max_particles:
        raise ValueError("Cache class/preprocessing configuration mismatch")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    model = GDSParT(cfg)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model.to(device)

    raw_path, pred_path, progress_path = (out / name for name in
                                          ("latents_128d.f32", "predictions.u8", "progress.json"))
    checksum = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    fingerprint = {"checkpoint_sha256": checksum, "cache": str(cache.resolve()),
                   "cache_offsets_end": int(offsets[-1]), "cache_n": n,
                   "batch_size": args.batch_size}
    if args.split != "test":
        fingerprint["split"] = args.split
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        previous = progress["fingerprint"]
        if ({k: v for k, v in previous.items() if k != "batch_size"} !=
                {k: v for k, v in fingerprint.items() if k != "batch_size"} or
                not raw_path.exists() or not pred_path.exists()):
            raise ValueError("Resume files mismatch checkpoint/cache/split; use another output directory")
        if raw_path.stat().st_size != n * 128 * 4 or pred_path.stat().st_size != n:
            raise ValueError("Incomplete resume file sizes")
        previous_batch = int(previous["batch_size"])
        previous_count = int(progress["completed_batches"])
        if previous_batch < 1 or not 0 <= previous_count <= (n + previous_batch - 1) // previous_batch:
            raise ValueError("Invalid resume batch progress")
        completed = min(n, previous_count * previous_batch) // args.batch_size
    else:
        if raw_path.exists() or pred_path.exists():
            raise ValueError("Untracked extraction files exist; use another output directory")
        np.memmap(raw_path, dtype=np.float32, mode="w+", shape=(n, 128)).flush()
        np.memmap(pred_path, dtype=np.uint8, mode="w+", shape=(n,)).flush()
        completed = 0
        progress_path.write_text(json.dumps({"fingerprint": fingerprint,
                                             "completed_batches": 0}, indent=2))
    latent = np.memmap(raw_path, dtype=np.float32, mode="r+", shape=(n, 128))
    predictions = np.memmap(pred_path, dtype=np.uint8, mode="r+", shape=(n,))
    features = np.memmap(cache / "feats.bin", dtype=np.float16, mode="r",
                         shape=(int(offsets[-1]), 17))
    vectors = np.memmap(cache / "vectors.bin", dtype=np.float32, mode="r",
                        shape=(int(offsets[-1]), 4))
    order = np.argsort(np.diff(offsets), kind="stable")
    batches = (n + args.batch_size - 1) // args.batch_size
    with torch.inference_mode():
        for batch in range(completed, batches):
            indices = order[batch * args.batch_size:(batch + 1) * args.batch_size]
            f, v, mask, _ = CachedJetLoader._pad(features, vectors, offsets, labels, indices)
            ft = torch.from_numpy(f).to(device)
            vec = torch.from_numpy(v).to(device)
            keep = torch.from_numpy(mask).to(device)
            state, scores = classifier_input(model, ft, pairwise_features(vec, keep), keep)
            if not np.isfinite(state).all() or state.shape != (len(indices), 128):
                raise ValueError(f"Invalid CLS state in batch {batch}")
            latent[indices] = state
            predictions[indices] = scores.argmax(axis=1).astype(np.uint8)
            if (batch + 1) % args.save_every == 0 or batch + 1 == batches:
                latent.flush()
                predictions.flush()
                progress_path.write_text(json.dumps(
                    {"fingerprint": fingerprint, "completed_batches": batch + 1}, indent=2))
                print(f"{batch + 1}/{batches} batches; "
                      f"{min((batch + 1)*args.batch_size,n):,}/{n:,} jets", flush=True)
    return labels, offsets, latent, predictions, fingerprint


def project_all(args, cache, out, labels, offsets, latent, predictions, fingerprint):
    """Exact full-sample PCA from centered 128D covariance; project every jet."""
    n = len(labels)
    chunk = 8_192
    means = np.zeros(128, dtype=np.float64)
    cross = np.zeros((128, 128), dtype=np.float64)
    by_class = np.zeros((10, 128), dtype=np.float64)
    by_class_sq = np.zeros(10, dtype=np.float64)
    for start in range(0, n, chunk):
        x = np.asarray(latent[start:start+chunk], dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite latent in rows {start}: {start+len(x)}")
        means += x.sum(axis=0)
        cross += x.T @ x
        batch_labels = np.asarray(labels[start:start+len(x)])
        for cls in range(10):
            group = x[batch_labels == cls]
            by_class[cls] += group.sum(axis=0)
            by_class_sq[cls] += np.square(group).sum()
        if start % 131_072 == 0:
            print(f"PCA covariance {start:,}/{n:,}", flush=True)
    mu = means / n
    covariance = (cross - n * np.outer(mu, mu)) / (n - 1)
    values, vectors = np.linalg.eigh(covariance)
    basis = vectors[:, -3:][:, ::-1].copy()
    explained = values[-3:][::-1] / values.sum()
    for axis in range(3):
        if basis[np.abs(basis[:, axis]).argmax(), axis] < 0:
            basis[:, axis] *= -1
    class_size = n // 10
    centers = by_class / class_size
    distance128 = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    within = np.sqrt(np.maximum(0, by_class_sq / class_size - np.square(centers).sum(axis=1)))
    raw_xyz = out / "points_xyz.f32"
    xyz = np.memmap(raw_xyz, dtype=np.float32, mode="w+", shape=(n, 3))
    bounds = np.array([[np.inf] * 3, [-np.inf] * 3], dtype=np.float64)
    for start in range(0, n, chunk):
        coords = (np.asarray(latent[start:start+chunk], dtype=np.float64) - mu) @ basis
        xyz[start:start+len(coords)] = coords.astype(np.float32)
        bounds[0] = np.minimum(bounds[0], coords.min(axis=0))
        bounds[1] = np.maximum(bounds[1], coords.max(axis=0))
    xyz.flush()
    projected_centers = (centers - mu) @ basis
    distance3 = np.linalg.norm(projected_centers[:, None] - projected_centers[None, :], axis=2)
    root_verification = verify_root_rows(cache, Path(args.root_dir),
                                         np.arange(0, n, class_size, dtype=np.int64))
    metadata = {
        "split": args.split, "n_jets": n, "counts_per_class": [class_size] * 10,
        "classes": CLASS_LIST, "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch_zero_based": 9, "weights": "model_state (EMA evaluation state)",
        "fingerprint": fingerprint, "source_root_dir": str(Path(args.root_dir).resolve()),
        "root_preprocessing_verification": root_verification,
        "representation": "final_norm(cls.squeeze(1)), captured as model.classifier input",
        "projection": f"Exact PCA from covariance of ALL {n:,} {args.split} CLS vectors; all projected",
        "explained_variance_ratio": explained.tolist(), "retained": float(explained.sum()),
        "mean": mu.tolist(), "components": basis.T.tolist(),
        "xyz_bounds": bounds.tolist(),
        "distance128": distance128.tolist(), "distance3": distance3.tolist(),
        "within_class_rms_128d": within.tolist(),
        "note": ("All points represented. Screen pixels occlude/overplot points; PCA loses "
                 "dimensions. Training split is in-sample and is not held-out evaluation.")
    }
    (out / "full_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Finished full PCA: {n:,} jets, {explained.sum():.1%} retained", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/v2_shared_10M_10ep/best.pt")
    parser.add_argument("--cache-dir", default=r"D:\JetClass\cache\test_test_all_128")
    parser.add_argument("--root-dir", "--test-root-dir", dest="root_dir", default=r"D:\JetClass\test")
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=400)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    if args.save_every < 1:
        parser.error("--save-every must be positive")
    cache, out = Path(args.cache_dir), Path(args.output_dir)
    if not (cache / "DONE").is_file():
        parser.error(f"Completed {args.split} cache required")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("epoch") != 9:
        parser.error("Expected best checkpoint after ten epochs (zero-based epoch 9)")
    labels, offsets, latent, pred, fingerprint = extract(args, cache, out, checkpoint)
    if not args.extract_only:
        project_all(args, cache, out, labels, offsets, latent, pred, fingerprint)


if __name__ == "__main__":
    main()
