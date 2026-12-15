import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from build_full_latent_space import build


class FullLatentSpaceTests(unittest.TestCase):
    def test_self_contained_page_encodes_all_coordinates_and_predictions(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            sample = np.zeros((1_000_000, 3), dtype=np.float32)
            sample[123456] = (1.25, -2.5, 0.75)
            sample.tofile(path / "points_xyz.f32")
            predictions = np.zeros(1_000_000, dtype=np.uint8)
            predictions[123456] = 3
            predictions.tofile(path / "predictions.u8")
            (path / "full_provenance.json").write_text(json.dumps({
                "split": "test",
                "n_jets": 1_000_000, "counts_per_class": [100_000] * 10,
                "classes": [str(i) for i in range(10)],
                "distance128": np.eye(10).tolist(), "distance3": np.eye(10).tolist(),
                "explained_variance_ratio": [.2, .15, .1],
                "retained": .45, "xyz_bounds": [[-3] * 3, [3] * 3]}))
            output = path / "space.html"
            build(path, output)
            page = output.read_text()
            xyz = page.split('<script id="coords" type="application/octet-stream">', 1)[1]
            xyz = xyz.split("</script>", 1)[0]
            decoded = np.frombuffer(base64.b64decode(xyz), dtype=np.float32).reshape(-1, 3)
            self.assertEqual(len(decoded), 1_000_000)
            np.testing.assert_array_equal(decoded[123456], sample[123456])
            encoded_prediction = page.split(
                '<script id="predictions" type="application/octet-stream">', 1)[1]
            encoded_prediction = encoded_prediction.split("</script>", 1)[0]
            self.assertEqual(base64.b64decode(encoded_prediction)[123456], 3)
            self.assertIn("getContext(\"webgl2\"", page)
            self.assertIn("gl.drawArrays(gl.POINTS,preview?densityOffsets[cls]", page)
            self.assertNotIn("__DENSITY__", page)
            density = page.split('<script id="density" type="application/octet-stream">', 1)[1]
            density = density.split("</script>", 1)[0]
            cells = np.frombuffer(base64.b64decode(density), dtype=np.float32).reshape(-1, 4)
            self.assertEqual(int(cells[:, 3].sum()), 1_000_000)
            self.assertIn("test-cache index", page)
            self.assertIn('id="zoom-in"', page)
            self.assertIn('id="zoom-out"', page)
            self.assertIn("All 1,000,000 test jets", page)
            self.assertIn("enabled for drawing", page)
            self.assertIn("data:font/woff2;base64,", page)
            self.assertIn("SIL OPEN FONT LICENSE", page)
            self.assertNotIn("https://", page)

    def test_training_page_serves_every_point_in_class_chunks(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            sample = np.memmap(path / "points_xyz.f32", dtype=np.float32,
                               mode="w+", shape=(10_000_000, 3))
            sample[1_234_567] = (2.5, 1, -3)
            sample[9_999_999] = (-1, 0, 4)
            sample.flush()
            del sample
            predictions = np.memmap(path / "predictions.u8", dtype=np.uint8,
                                    mode="w+", shape=(10_000_000,))
            predictions[1_234_567] = 4
            predictions.flush()
            del predictions
            (path / "full_provenance.json").write_text(json.dumps({
                "split": "train", "n_jets": 10_000_000,
                "counts_per_class": [1_000_000] * 10,
                "classes": [str(i) for i in range(10)],
                "distance128": np.eye(10).tolist(), "distance3": np.eye(10).tolist(),
                "explained_variance_ratio": [.2, .15, .1],
                "retained": .45, "xyz_bounds": [[-3] * 3, [4] * 3],
                "checkpoint_epoch_zero_based": 9, "weights": "model_state",
                "representation": "CLS", "projection": "full PCA",
                "mean": [0] * 128, "components": [[0] * 128] * 3,
                "within_class_rms_128d": [0] * 10, "note": "in-sample",
                "fingerprint": {"checkpoint_sha256": "abc", "cache": "private/path"},
                "root_preprocessing_verification": [{
                    "class": "0", "selected_cache_index": 0, "root_entry": 0,
                    "particles": 2, "features_and_vectors_equal": True,
                    "root_file": "private/path.root"
                }]}))
            output = path / "train_space.html"
            build(path, output)
            page = output.read_text()
            self.assertLess(output.stat().st_size, 500_000)
            self.assertIn("10,000,000 training jets", page)
            self.assertIn("id/1000000", page)
            self.assertNotIn("__DENSITY__", page)
            self.assertIn("training-cache index", page)
            self.assertIn("click a jet for its training-cache index", page)
            self.assertIn('"predictions_file":"predictions.u8"', page)
            self.assertIn('"density_files":["density_00.f32"', page)
            self.assertNotIn("private/path", page)
            public = json.loads((path / "provenance.json").read_text())
            self.assertEqual(public["checkpoint_sha256"], "abc")
            self.assertEqual(public["motion_density_grid"], 64)
            self.assertEqual(public["motion_density_cells_per_class"][0], 1)
            self.assertEqual(public["root_preprocessing_verification"][0]["particles"], 2)
            self.assertNotIn("private/path", json.dumps(public))
            self.assertIn("`${m.split} jet", page)
            self.assertEqual(len(list(path.glob("points_??.f32"))), 10)
            self.assertEqual(len(list(path.glob("density_??.f32"))), 10)
            for name in path.glob("density_??.f32"):
                density = np.fromfile(name, dtype=np.float32).reshape(-1, 4)
                self.assertEqual(int(density[:, 3].sum()), 1_000_000)
            for name in path.glob("points_??.f32"):
                self.assertEqual(name.stat().st_size, 1_000_000 * 3 * 4)
            coords = np.memmap(path / "points_01.f32", dtype=np.float32, mode="r",
                               shape=(1_000_000, 3))
            np.testing.assert_array_equal(coords[234_567], (2.5, 1, -3))
            del coords
            self.assertEqual(np.fromfile(path / "predictions.u8", dtype=np.uint8)[1_234_567], 4)


if __name__ == "__main__":
    unittest.main()
