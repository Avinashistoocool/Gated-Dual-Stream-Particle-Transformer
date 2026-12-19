import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from hpc import pilot_iitd_exact as pilot
from train_gds_part import exact_optimizer_step


class PilotCheckpointTests(unittest.TestCase):
    def test_roundtrip_restores_optimizer_scheduler_ema_and_rng(self):
        torch.manual_seed(7)
        model = torch.nn.Linear(2, 1)
        ema, optimizer, scheduler, scaler = pilot._training_state(model)

        class Loader:
            rng = np.random.default_rng(7)

        loader = Loader()
        batch = torch.ones(2, 2)

        def backward():
            loss = model(batch).square().sum()
            scaler.scale(loss).backward()
            return loss.item()

        _, retries = exact_optimizer_step(optimizer, scaler, model.parameters(), 1, backward)
        self.assertEqual(retries, 0)
        scheduler.step()
        ema.update_parameters(model)
        with tempfile.TemporaryDirectory() as temp, patch.object(
                pilot, "_model", return_value=torch.nn.Linear(2, 1)):
            path = Path(temp) / "pilot.pt"
            size = pilot._roundtrip(
                path, "W-G", loader, model, ema, optimizer, scheduler, scaler, 1,
                device="cpu")
            self.assertGreater(size, 0)
            self.assertFalse(path.with_suffix(".pending").exists())
            ck = torch.load(path, weights_only=False)
            self.assertEqual(ck["global_step"], 1)
            self.assertEqual(ck["scheduler_state"]["last_epoch"], 1)
            self.assertEqual({int(s["step"]) for s in ck["optimizer_state"]["state"].values()}, {1})
            self.assertIn("train_loader_rng", ck["rng_state"])
            self.assertIn("cuda", ck["rng_state"])


if __name__ == "__main__":
    unittest.main()
