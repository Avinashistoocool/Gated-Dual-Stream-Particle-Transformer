"""Attest or verify the frozen 10M train and 1M validation cache contents."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


FILES = ("feats.bin", "vectors.bin", "offsets.npy", "labels.npy", "meta.json", "DONE")
SPLITS = (("train_train_all_128", 10_000_000), ("val_val_all_128", 1_000_000))


def hashes_for(cache):
    hashes = {}
    for dirname, jets in SPLITS:
        split = cache / dirname
        meta = json.loads((split / "meta.json").read_text(encoding="utf-8"))
        if meta["n_jets"] != jets or meta["max_particles"] != 128:
            raise ValueError(f"Unexpected cache size or particle limit: {split}")
        offsets = np.load(split / "offsets.npy", mmap_mode="r")
        labels = np.load(split / "labels.npy", mmap_mode="r")
        particles = meta["n_particles"]
        if (offsets.shape != (jets + 1,) or labels.shape != (jets,) or
                offsets[0] != 0 or offsets[-1] != particles or
                (split / "feats.bin").stat().st_size != particles * 17 * 2 or
                (split / "vectors.bin").stat().st_size != particles * 4 * 4):
            raise ValueError(f"Cache shapes or byte lengths disagree with metadata: {split}")
        for name in FILES:
            path = split / name
            with path.open("rb") as stream:
                hashes[f"{dirname}/{name}"] = hashlib.file_digest(stream, "sha256").hexdigest()
        print(dirname, f"{jets:,} jets", "content hashes verified", flush=True)
    return hashes


def create(cache, manifest):
    hashes = hashes_for(cache)
    fd = os.open(manifest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(hashes, stream, indent=2, sort_keys=True)
        stream.write("\n")


def verify(cache, manifest):
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    if expected != hashes_for(cache):
        raise ValueError("Production cache SHA256 differs from frozen manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--create", action="store_true")
    operation.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.create:
        create(args.cache, args.manifest)
    else:
        verify(args.cache, args.manifest)


if __name__ == "__main__":
    main()
