"""Verify the frozen 10M/1M/1M JetClass split against source file hashes."""

import argparse
import hashlib
import json
from pathlib import Path


CLASSES = ("ZJetsToNuNu", "HToBB", "HToCC", "HToGG", "HToWW4Q",
           "HToWW2Q1L", "ZToQQ", "WToQQ", "TTBar", "TTBarLep")
SPLITS = (("train", range(10)), ("val", (120,)), ("test", (100,)))


def verify(data, manifest_path, train_val_only=False):
    hashes = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(hashes, dict):
        raise ValueError("Source SHA256 manifest must be a filename-to-hash object")
    expected_keys = {
        f"{split}/{name}_{index:03d}.root"
        for split, indices in SPLITS for name in CLASSES for index in indices
    }
    if set(hashes) != expected_keys:
        raise ValueError("Source SHA256 manifest has missing or unexpected split files")
    seen = set()
    for split, indices in SPLITS:
        if train_val_only and split == "test":
            continue
        expected = {f"{name}_{index:03d}.root" for name in CLASSES for index in indices}
        actual = {p.name for p in (data / split).glob("*.root")}
        if actual != expected:
            raise ValueError(f"{split} split: missing={sorted(expected - actual)}, "
                             f"extra={sorted(actual - expected)}")
        archive = ("JetClass_Pythia_train_100M_part0.tar" if split == "train" else
                   f"JetClass_Pythia_{split}_{'5M' if split == 'val' else '20M'}.tar")
        index = data / f"{archive}.index"
        expected_sizes = {}
        for line in index.read_text(encoding="utf-8").splitlines():
            path, _, size = line.split("\t")
            if path.endswith(".root"):
                expected_sizes[Path(path).name] = int(size)
        for name in sorted(expected):
            path = data / split / name
            if path.stat().st_size != expected_sizes.get(name):
                raise ValueError(f"Incomplete or unexpected ROOT file: {path}")
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            key = f"{split}/{name}"
            seen.add(key)
            if hashes.get(key) != sha:
                raise ValueError(f"Content SHA256 mismatch: {path}")
        print(split, len(expected), "archive-index SHA256",
              hashlib.sha256(index.read_bytes()).hexdigest(), flush=True)
    expected_checked = {key for key in expected_keys
                        if not train_val_only or not key.startswith("test/")}
    if seen != expected_checked:
        raise ValueError("Source SHA256 manifest has missing or unexpected split files")
    print("verified source content SHA256 for", len(seen), "split files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--data_hashes", type=Path, required=True)
    parser.add_argument("--train-val-only", action="store_true",
                        help="read only training and validation ROOT files")
    args = parser.parse_args()
    verify(args.data, args.data_hashes, train_val_only=args.train_val_only)


if __name__ == "__main__":
    main()
