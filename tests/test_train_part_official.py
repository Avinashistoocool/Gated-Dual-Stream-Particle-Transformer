import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train_part_official as official
from validate_pipeline import TO_OFFICIAL, build_official_part


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(17, 10)

    def forward(self, x, v=None, mask=None):
        return self.fc(x.mean(-1))


class OfficialTrainerTest(unittest.TestCase):
    def test_refuses_unmatched_weaver_version(self):
        with patch("importlib.metadata.version", return_value="0.5.0"):
            with self.assertRaisesRegex(RuntimeError, r"requires weaver-core==0\.4\.17"):
                official.build_model()

    def test_feature_reordering_and_mask(self):
        f = torch.arange(17, dtype=torch.float32).reshape(1, 1, 17)
        v = torch.ones(1, 1, 4)
        x, vectors, mask, labels = official.model_inputs(
            (f, v, torch.tensor([[False]]), torch.tensor([2])), "cpu")
        self.assertEqual(x.shape, (1, 17, 1))
        self.assertEqual(x[0, :, 0].tolist(), TO_OFFICIAL)
        self.assertEqual(vectors.shape, (1, 4, 1))
        self.assertFalse(mask[0, 0, 0])
        self.assertEqual(labels.tolist(), [2])

    def test_training_weights_load_strictly_into_official_inference_model(self):
        train_model = official.build_model()
        inference_model = build_official_part()
        inference_model.load_state_dict(train_model.state_dict(), strict=True)
        self.assertFalse(train_model.for_inference)
        self.assertTrue(inference_model.for_inference)
        train_model.eval()
        inference_model.eval()
        x = torch.randn(2, 17, 4)
        v = torch.zeros(2, 4, 4)
        v[:, 0] = torch.tensor([1.0, 0.5, 0.3, 0.1])
        v[:, 1] = torch.tensor([0.2, 0.3, 0.4, 0.1])
        v[:, 2] = torch.tensor([0.1, 0.2, 0.3, 0.1])
        v[:, 3] = 2.0
        mask = torch.tensor([[[True, True, True, False]],
                             [[True, True, True, True]]])
        with torch.no_grad():
            logits = train_model(x, v=v, mask=mask)
            probabilities = inference_model(x, v=v, mask=mask)
        torch.testing.assert_close(torch.softmax(logits, dim=1), probabilities,
                                   atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for AMP precision check")
    def test_pair_embedding_remains_float32_under_amp(self):
        model = official.build_model().cuda()
        vectors = torch.zeros(1, 4, 4, device="cuda")
        vectors[:, 3] = 2
        with torch.autocast("cuda", dtype=torch.float16):
            bias = model.pair_embed(vectors)
        self.assertEqual(bias.dtype, torch.float32)
        self.assertTrue(torch.isfinite(bias).all())

    def test_cli_rejects_test_and_nonmatched_real_recipe(self):
        parser = official.build_argparser()
        with patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--cache_dir", "cache", "--checkpoint_dir", "run",
                                   "--test", "test"])
        with tempfile.TemporaryDirectory(dir=".") as temp:
            args = parser.parse_args(["--train", "train", "--val", "val",
                                      "--cache_dir", "cache",
                                      "--checkpoint_dir", str(Path(temp) / "run"),
                                      "--ema_decay", "0"])
            with self.assertRaisesRegex(ValueError, "frozen AdamW"):
                official.train(args)
            self.assertFalse(Path(args.checkpoint_dir).exists())

    def test_synthetic_best_tie_and_safe_resume(self):
        parser = official.build_argparser()
        with tempfile.TemporaryDirectory(dir=".") as temp:
            run = Path(temp) / "official_seed11"
            args = parser.parse_args([
                "--synthetic", "--synthetic_batches", "1", "--epochs", "2",
                "--batch_size", "2", "--eval_batch_size", "2",
                "--cache_dir", "unused", "--checkpoint_dir", str(run)])
            scores = np.full((2, 10), 0.1, dtype=np.float32)
            labels = np.array([0, 1])
            metrics = {"accuracy": 0.5, "loss": 1.0, "auc_macro_ovo": float("nan"),
                       "n_jets": 2}
            with patch.object(official, "build_model", TinyModel), patch.object(
                    official, "validate", side_effect=[
                        (metrics, scores, labels), RuntimeError("interrupted")]):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    official.train(args)
            self.assertTrue((run / "last.pt").is_file())
            self.assertFalse((run / "results.json").exists())
            with self.assertRaises(FileExistsError):
                official.train(args)
            args.resume = True
            args.lr = 0.002
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                official.train(args)
            args.lr = 0.001
            orphan = run / "val_epoch_02.npz"
            orphan.touch()
            with self.assertRaisesRegex(ValueError, "incomplete epoch"):
                official.train(args)
            orphan.unlink()
            with patch.object(official, "build_model", TinyModel), patch.object(
                    official, "validate", return_value=(metrics, scores, labels)):
                official.train(args)
            last = torch.load(run / "last.pt", weights_only=False)
            best = torch.load(run / "best.pt", weights_only=False)
            self.assertEqual(last["global_step"], 2)
            self.assertEqual(last["amp_overflow_retries"], 0)
            self.assertEqual(
                {int(state["step"]) for state in last["optimizer_state"]["state"].values()},
                {2})
            self.assertEqual([x["epoch"] for x in last["history"]], [1, 2])
            self.assertEqual(best["epoch"], 1)
            with self.assertRaisesRegex(ValueError, "complete"):
                official.train(args)


if __name__ == "__main__":
    unittest.main()
