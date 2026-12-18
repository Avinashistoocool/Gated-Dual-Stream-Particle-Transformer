import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from gds_part_colab import GDSParT, GDSParTConfig, make_synthetic_batch


class EmbeddingTests(unittest.TestCase):
    def test_legacy_config_and_weights_remain_loadable(self):
        cfg = GDSParTConfig(embed_dim=32, n_heads=4, n_layers=1,
                            n_cls_layers=0, max_particles=8)
        old_config = {key: value for key, value in vars(cfg).items()
                      if key != "embedding_mode"}
        old_model = GDSParT(cfg)
        restored = GDSParT(GDSParTConfig(**old_config))
        restored.load_state_dict(old_model.state_dict(), strict=True)
        self.assertEqual(list(restored.particle_embed.net.state_dict()),
                         ["0.weight", "0.bias", "1.weight", "1.bias",
                          "3.weight", "3.bias"])

    def test_wide_embedding_width_and_gradient(self):
        cfg = GDSParTConfig(embedding_mode="wide", embed_dim=128, n_heads=8,
                            n_layers=1, n_cls_layers=0, max_particles=8)
        model = GDSParT(cfg)
        self.assertEqual(model.particle_embed.net[1].out_features, 128)
        self.assertEqual(model.particle_embed.net[3].out_features, 512)
        self.assertEqual(model.particle_embed.net[5].out_features, 128)
        feats, pairs, mask, labels = make_synthetic_batch(
            batch_size=2, max_particles=8, cfg=cfg)
        logits = model(feats, pairs, mask)
        self.assertEqual(tuple(logits.shape), (2, 10))
        F.cross_entropy(logits, labels).backward()
        self.assertIsNotNone(model.particle_embed.net[5].weight.grad)
        self.assertTrue(torch.isfinite(model.particle_embed.net[5].weight.grad).all())

    def test_trainer_checkpoint_round_trip_and_resume_guard(self):
        with tempfile.TemporaryDirectory() as root:
            options = ["--synthetic", "--synthetic_batches", "1", "--epochs", "1",
                       "--batch_size", "2", "--eval_batch_size", "2",
                       "--max_particles", "8", "--embed_dim", "32", "--n_heads", "4",
                       "--n_layers", "1", "--n_cls_layers", "0",
                       "--per_layer_gate", "0", "--pair_bias", "0",
                       "--gate_mode", "none", "--ema_decay", "0", "--amp", "0",
                       "--embedding_mode", "wide", "--checkpoint_dir", root]
            command = [sys.executable, "train_gds_part.py"]
            initial = subprocess.run(command + options, capture_output=True, text=True)
            self.assertEqual(initial.returncode, 0, initial.stdout + initial.stderr)
            checkpoint = torch.load(Path(root) / "last.pt", map_location="cpu",
                                    weights_only=False)
            self.assertEqual(checkpoint["config"]["embedding_mode"], "wide")
            self.assertEqual(checkpoint["args"]["embedding_mode"], "wide")
            model = GDSParT(GDSParTConfig(**checkpoint["config"]))
            model.load_state_dict(checkpoint["model_state"], strict=True)
            log_size = (Path(root) / "train.log").stat().st_size
            fresh = subprocess.run(command + options, capture_output=True, text=True)
            self.assertNotEqual(fresh.returncode, 0)
            self.assertIn("fresh checkpoint directory", fresh.stderr)
            mismatch = subprocess.run(command + options + [
                "--resume", "--embedding_mode", "legacy"
            ], capture_output=True, text=True)
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn("Checkpoint embedding mode", mismatch.stderr)
            self.assertEqual((Path(root) / "train.log").stat().st_size, log_size)
            missing = subprocess.run(command + options + [
                "--resume", "--checkpoint_dir", str(Path(root) / "missing")
            ], capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("No wide-run checkpoint to resume", missing.stderr)
            self.assertFalse((Path(root) / "missing").exists())


if __name__ == "__main__":
    unittest.main()
