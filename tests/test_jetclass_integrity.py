import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hpc import verify_cache, verify_jetclass, verify_matched_manifest


class JetClassIntegrityTest(unittest.TestCase):
    def test_full_split_requires_source_content_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hashes = {}
            for split, indices in verify_jetclass.SPLITS:
                target = root / split
                target.mkdir()
                lines = []
                for name in verify_jetclass.CLASSES:
                    for index in indices:
                        filename = f"{name}_{index:03d}.root"
                        contents = f"{split}/{filename}".encode()
                        (target / filename).write_bytes(contents)
                        hashes[f"{split}/{filename}"] = hashlib.sha256(contents).hexdigest()
                        lines.append(f"{filename}\tunused\t{len(contents)}")
                archive = ("JetClass_Pythia_train_100M_part0.tar" if split == "train" else
                           f"JetClass_Pythia_{split}_{'5M' if split == 'val' else '20M'}.tar")
                (root / f"{archive}.index").write_text("\n".join(lines), encoding="utf-8")
            manifest = root / "source_sha256.json"
            manifest.write_text(json.dumps(hashes), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                verify_jetclass.verify(root, manifest)
            (root / "test" / "HToBB_100.root").write_bytes(b"x" * len("test/HToBB_100.root"))
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                with contextlib.redirect_stdout(io.StringIO()):
                    verify_jetclass.verify(root, manifest)
            with contextlib.redirect_stdout(io.StringIO()):
                verify_jetclass.verify(root, manifest, train_val_only=True)
            (root / "val" / "HToBB_120.root").write_bytes(b"x" * len("val/HToBB_120.root"))
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                with contextlib.redirect_stdout(io.StringIO()):
                    verify_jetclass.verify(root, manifest, train_val_only=True)

    def test_prebuilt_cache_detects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train_train_all_128", "val_val_all_128"):
                path = root / split
                path.mkdir()
                (path / "meta.json").write_text(json.dumps({
                    "n_jets": 2, "n_particles": 3, "max_particles": 128
                }), encoding="utf-8")
                np.save(path / "offsets.npy", np.array([0, 1, 3], dtype=np.int64))
                np.save(path / "labels.npy", np.array([0, 1], dtype=np.int64))
                (path / "feats.bin").write_bytes(b"a" * (3 * 17 * 2))
                (path / "vectors.bin").write_bytes(b"b" * (3 * 4 * 4))
                (path / "DONE").touch()
            manifest = root / "cache_sha256.json"
            with patch.object(verify_cache, "SPLITS",
                              (("train_train_all_128", 2), ("val_val_all_128", 2))):
                with contextlib.redirect_stdout(io.StringIO()):
                    verify_cache.create(root, manifest)
                    verify_cache.verify(root, manifest)
                (root / "train_train_all_128" / "feats.bin").write_bytes(
                    b"z" * (3 * 17 * 2))
                with self.assertRaisesRegex(ValueError, "SHA256 differs"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        verify_cache.verify(root, manifest)

    def test_frozen_135_file_manifest_gates_test_cache_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            cache = data / "cache_wide_10M"
            data.mkdir()
            cache.mkdir()
            frozen = {"splits": {}}
            for split, indices in verify_jetclass.SPLITS:
                source_dir = data / split
                source_dir.mkdir()
                sources = []
                alias = "train_10M" if split == "train" else split
                for name in verify_jetclass.CLASSES:
                    for index in indices:
                        filename = f"{name}_{index:03d}.root"
                        contents = f"{split}/{filename}".encode()
                        (source_dir / filename).write_bytes(contents)
                        sources.append({
                            "path": f"{alias}/{filename}", "bytes": len(contents),
                            "sha256": hashlib.sha256(contents).hexdigest(),
                        })
                paper_name, hpc_name = verify_matched_manifest.CACHE_NAMES[split]
                target = cache / hpc_name
                target.mkdir()
                meta = {"n_jets": 2, "n_particles": 3, "max_particles": 128,
                        "classes": list(range(10))}
                (target / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                np.save(target / "offsets.npy", np.array([0, 1, 3], dtype=np.int64))
                np.save(target / "labels.npy", np.array([0, 1], dtype=np.int64))
                (target / "feats.bin").write_bytes(b"a" * (3 * 17 * 2))
                (target / "vectors.bin").write_bytes(b"b" * (3 * 4 * 4))
                (target / "DONE").touch()
                cache_rows = []
                for name in sorted(verify_matched_manifest.FILES):
                    contents = (target / name).read_bytes()
                    cache_rows.append({
                        "path": f"cache/{paper_name}/{name}", "bytes": len(contents),
                        "sha256": hashlib.sha256(contents).hexdigest(),
                    })
                frozen["splits"][split] = {
                    "source": sources, "cache": cache_rows, "cache_meta": meta,
                    "per_class_counts": [1, 1] + [0] * 8,
                }
            manifest = root / "frozen.json"
            manifest.write_bytes(json.dumps(frozen).encode())
            fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    verify_matched_manifest.verify(data, cache, manifest, fingerprint)[
                        "verified_file_count"
                    ], 135,
                )
            (cache / "test_test_all_128" / "feats.bin").write_bytes(
                b"z" * (3 * 17 * 2)
            )
            with self.assertRaisesRegex(ValueError, "Frozen file SHA256 differs"):
                with contextlib.redirect_stdout(io.StringIO()):
                    verify_matched_manifest.verify(data, cache, manifest, fingerprint)
            with contextlib.redirect_stdout(io.StringIO()):
                attestation = verify_matched_manifest.verify(
                    data, cache, manifest, fingerprint, train_val_only=True
                )
            self.assertEqual(attestation["verified_file_count"], 120)
            self.assertEqual(attestation["verified_splits"], ["train", "val"])
            (cache / "val_val_all_128" / "feats.bin").write_bytes(b"z" * (3 * 17 * 2))
            with self.assertRaisesRegex(ValueError, "Frozen file SHA256 differs"):
                with contextlib.redirect_stdout(io.StringIO()):
                    verify_matched_manifest.verify(
                        data, cache, manifest, fingerprint, train_val_only=True
                    )

    def test_frozen_source_path_cannot_escape_dataset_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            outside = root / "outside.root"
            outside.write_bytes(b"trusted bytes")
            source = data / "inside.root"
            try:
                source.symlink_to(outside)
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Creating symlinks requires elevated Windows privileges")
                raise
            row = {
                "bytes": outside.stat().st_size,
                "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
            }
            with self.assertRaisesRegex(ValueError, "Frozen file missing or size differs"):
                verify_matched_manifest._check_bytes(source, row, data)


if __name__ == "__main__":
    unittest.main()
