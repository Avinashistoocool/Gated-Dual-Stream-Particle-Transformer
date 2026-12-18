"""Verify the frozen 135-file JetClass manifest against the IITD split layout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hpc.verify_jetclass import CLASSES, SPLITS


FROZEN_MANIFEST_SHA256 = "2bb3498d97be8a673c4ed3ee7e6db6511a4a1cd823e542d67405594d1ead2e48"
FILES = {"feats.bin", "vectors.bin", "offsets.npy", "labels.npy", "meta.json"}
CACHE_NAMES = {
    "train": ("train_train_10M_all_128", "train_train_all_128"),
    "val": ("val_val_all_128", "val_val_all_128"),
    "test": ("test_test_all_128", "test_test_all_128"),
}


def verify(data_root, cache_root, manifest_path, expected_sha=FROZEN_MANIFEST_SHA256,
           train_val_only=False):
    data_root = data_root.resolve(strict=True)
    cache_root = cache_root.resolve(strict=True)
    if not cache_root.is_relative_to(data_root):
        raise ValueError("Cache directory escapes the verified JetClass root")
    content = manifest_path.read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    if fingerprint != expected_sha:
        raise ValueError(f"Frozen manifest SHA256 mismatch: {fingerprint}")
    frozen = json.loads(content)
    if set(frozen["splits"]) != {"train", "val", "test"}:
        raise ValueError("Frozen manifest lacks an exact train/val/test split")

    checked = 0
    for split, indices in SPLITS:
        if train_val_only and split == "test":
            continue
        info = frozen["splits"][split]
        source_dir = "train_10M" if split == "train" else split
        expected_names = {f"{name}_{index:03d}.root"
                          for name in CLASSES for index in indices}
        actual_names = {path.name for path in (data_root / split).glob("*.root")}
        source_rows = info["source"]
        rows_by_name = {Path(row["path"]).name: row for row in source_rows}
        if (len(source_rows) != len(expected_names)
                or set(rows_by_name) != expected_names
                or actual_names != expected_names):
            raise ValueError(f"{split} source filenames differ from frozen manifest")
        for name in sorted(expected_names):
            row = rows_by_name[name]
            if Path(row["path"]).parts != (source_dir, name):
                raise ValueError(f"Unexpected frozen source path: {row['path']}")
            _check_bytes(data_root / split / name, row, data_root)
            checked += 1

        frozen_cache_name, actual_cache_name = CACHE_NAMES[split]
        cache_dir = cache_root / actual_cache_name
        rows = info["cache"]
        cache_by_name = {Path(row["path"]).name: row for row in rows}
        if len(rows) != len(FILES) or set(cache_by_name) != FILES:
            raise ValueError(f"{split} cache files differ from frozen manifest")
        if not (cache_dir / "DONE").is_file():
            raise ValueError(f"{split} cache is incomplete")
        for name in sorted(FILES):
            row = cache_by_name[name]
            if Path(row["path"]).parts != ("cache", frozen_cache_name, name):
                raise ValueError(f"Unexpected frozen cache path: {row['path']}")
            _check_bytes(cache_dir / name, row, data_root)
            checked += 1
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        if meta != info["cache_meta"]:
            raise ValueError(f"{split} cache preprocessing metadata differs")
        labels = np.load(cache_dir / "labels.npy", mmap_mode="r")
        offsets = np.load(cache_dir / "offsets.npy", mmap_mode="r")
        if (labels.shape != (meta["n_jets"],)
                or offsets.shape != (meta["n_jets"] + 1,)
                or offsets[0] != 0 or int(offsets[-1]) != meta["n_particles"]
                or not np.array_equal(np.bincount(labels, minlength=len(CLASSES)),
                                       info["per_class_counts"])):
            raise ValueError(f"{split} cache labels or source-row offsets differ")
        print(f"{split}: frozen source and cache SHA256 verified", flush=True)

    expected_count = 120 if train_val_only else 135
    if checked != expected_count:
        raise ValueError(f"Expected {expected_count} frozen files, verified {checked}")
    return {"frozen_manifest_sha256": fingerprint, "verified_file_count": checked,
            "verified_splits": ["train", "val"] if train_val_only else ["train", "val", "test"]}


def _check_bytes(path, row, root):
    if (not path.is_file() or not path.resolve(strict=True).is_relative_to(root)
            or path.stat().st_size != row["bytes"]):
        raise ValueError(f"Frozen file missing or size differs: {path}")
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != row["sha256"]:
        raise ValueError(f"Frozen file SHA256 differs: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-val-only", action="store_true",
                        help="attest only training and validation sources/caches; never attest test")
    args = parser.parse_args()
    print(verify(args.data, args.cache, args.manifest,
                 train_val_only=args.train_val_only))


if __name__ == "__main__":
    main()
