"""Select a reproducible balanced 5M-jet view of the full 10M train PCA.

The original 128D vectors and the all-10M PCA fit stay in the source directory.
The output contains selected projected coordinates, predictions, and original
cache indices. Class-center distances are recomputed from selected 128D vectors.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 20261215
SOURCE_PER_CLASS = 1_000_000
SELECTED_PER_CLASS = 500_000


def select(source_dir, output_dir, seed=SEED):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("Source and selection output must differ")
    source = json.loads((source_dir / "full_provenance.json").read_text())
    if (source["split"] != "train" or source["n_jets"] != 10_000_000 or
            source["counts_per_class"] != [SOURCE_PER_CLASS] * 10 or
            source["fingerprint"]["cache_n"] != 10_000_000):
        raise ValueError("Expected complete ten-million-jet training provenance")
    raw = source_dir / "latents_128d.f32"
    xyz_file = source_dir / "points_xyz.f32"
    pred_file = source_dir / "predictions.u8"
    for path, size in ((raw, 10_000_000 * 128 * 4),
                       (xyz_file, 10_000_000 * 3 * 4),
                       (pred_file, 10_000_000)):
        if path.stat().st_size != size:
            raise ValueError(f"Incomplete source: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / name for name in (
        "points_xyz.f32", "predictions.u8", "source_indices.u32", "full_provenance.json"
    )]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Selection outputs already exist; use a new directory")

    latent = np.memmap(raw, dtype=np.float32, mode="r", shape=(10_000_000, 128))
    xyz = np.memmap(xyz_file, dtype=np.float32, mode="r", shape=(10_000_000, 3))
    pred = np.memmap(pred_file, dtype=np.uint8, mode="r", shape=(10_000_000,))
    points = np.memmap(outputs[0], dtype=np.float32, mode="w+", shape=(5_000_000, 3))
    predictions = np.memmap(outputs[1], dtype=np.uint8, mode="w+", shape=(5_000_000,))
    indices = np.memmap(outputs[2], dtype=np.uint32, mode="w+", shape=(5_000_000,))
    means = np.zeros((10, 128), dtype=np.float64)
    mean3 = np.zeros((10, 3), dtype=np.float64)
    squared = np.zeros(10, dtype=np.float64)
    bounds = np.array([[np.inf] * 3, [-np.inf] * 3])
    rng = np.random.default_rng(seed)
    for cls in range(10):
        chosen = np.sort(rng.choice(SOURCE_PER_CLASS, SELECTED_PER_CLASS, replace=False))
        chosen += cls * SOURCE_PER_CLASS
        dest = cls * SELECTED_PER_CLASS
        for offset in range(0, SELECTED_PER_CLASS, 8192):
            src = chosen[offset:offset + 8192]
            dst = slice(dest + offset, dest + offset + len(src))
            block = np.asarray(latent[src], dtype=np.float64)
            projected = np.asarray(xyz[src], dtype=np.float64)
            if not np.isfinite(block).all() or not np.isfinite(projected).all():
                raise ValueError(f"Nonfinite source vectors in class {cls}")
            points[dst] = projected
            predictions[dst] = pred[src]
            indices[dst] = src
            means[cls] += block.sum(axis=0)
            mean3[cls] += projected.sum(axis=0)
            squared[cls] += np.square(block).sum()
            bounds[0] = np.minimum(bounds[0], projected.min(axis=0))
            bounds[1] = np.maximum(bounds[1], projected.max(axis=0))
        print(f"Selected {cls + 1}/10 classes", flush=True)
    for data in (points, predictions, indices):
        data.flush()
    means /= SELECTED_PER_CLASS
    mean3 /= SELECTED_PER_CLASS
    within = np.sqrt(np.maximum(0, squared / SELECTED_PER_CLASS -
                                np.square(means).sum(axis=1)))
    selection = {
        "method": "np.random.default_rng(seed).choice(1000000, 500000, replace=False); sorted per class",
        "seed": seed,
        "source_indices_sha256": hashlib.sha256(outputs[2].read_bytes()).hexdigest(),
    }
    metadata = dict(source)
    metadata.update({
        "n_jets": 5_000_000, "counts_per_class": [SELECTED_PER_CLASS] * 10,
        "source_n_jets": 10_000_000, "pca_fit_n_jets": 10_000_000,
        "selection": selection,
        "projection": "PCA fitted on all 10M train CLS vectors; selected 5M projected in that basis",
        "xyz_bounds": bounds.tolist(),
        "distance128": np.linalg.norm(means[:, None] - means[None, :], axis=2).tolist(),
        "distance3": np.linalg.norm(mean3[:, None] - mean3[None, :], axis=2).tolist(),
        "within_class_rms_128d": within.tolist(),
        "note": ("Balanced seeded 5M subset of 10M simulated training jets. "
                 "PCA fitted on full 10M; class distances use displayed 5M. "
                 "Screen overlap and projection distortion remain."),
    })
    outputs[3].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Selected 5,000,000 of 10,000,000 training jets; index SHA-256 "
          f"{selection['source_indices_sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    select(args.source_dir, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
