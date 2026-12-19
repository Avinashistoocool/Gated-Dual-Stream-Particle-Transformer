import json
import tempfile
import unittest
from pathlib import Path

import torch

from hpc.report_exact_matrix import (
    ARMS, PHASE_ONE, PHASE_TWO, STEPS_PER_EPOCH, audit_run, report,
)


class ExactReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_artifacts(self, arm, seed, *, wrong_step=False, peak=0.8):
        name, embedding, gate = ARMS[arm]
        run = self.root / f"{name}_s{seed}"
        run.mkdir()
        history = [
            {"epoch": epoch, "val_acc": peak if epoch == 2 else 0.7,
             "val_auc": 0.9 if epoch == 2 else 0.85, "val_loss": 1.0}
            for epoch in range(1, 11)
        ]
        args = {
            "seed": seed, "synthetic": False, "epochs": 10, "batch_size": 512,
            "amp": 1, "test": None, "embedding_mode": embedding, "gate_mode": gate,
            "per_layer_gate": 0, "pair_bias": 1,
        }
        contract = {
            "pair_embed_precision": "float32",
            "amp_retry_policy": "same_batch_until_update_v1",
        }

        def checkpoint(epoch, full_history):
            step = epoch * STEPS_PER_EPOCH
            return {
                "epoch": epoch if arm == "P-O" else epoch - 1,
                "global_step": step, "history": full_history,
                "best_val_acc": peak, "args": args,
                "exact_updates": True, "contract": contract,
                "scheduler_state": {"last_epoch": step},
                "optimizer_state": {
                    "state": {0: {"step": step - int(wrong_step and epoch == 10)}}
                },
                "ema_state": {"n_averaged": torch.tensor(step)},
                "scaler_state": {"scale": torch.tensor(1024.)},
                "amp_overflow_retries": 1,
                "train_loader_rng": {"state": 1},
                "rng_state": {"python": 1, "numpy": 2, "torch": 3, "cuda": 4},
                "rng": {"python": 1, "numpy": 2, "torch": 3, "cuda": 4},
            }

        torch.save(checkpoint(2, history[:2]), run / "best.pt")
        torch.save(checkpoint(10, history), run / "last.pt")
        (run / "results.json").write_text(json.dumps({
            "args": args, "history": history, "contract": contract,
            "best_epoch": 2, "global_step": 10 * STEPS_PER_EPOCH,
            "amp_overflow_retries": 1,
        }), encoding="utf-8")
        return run

    def ledger(self, seeds=PHASE_ONE):
        return {
            "observed_at": "2026-12-19T03:21:00+00:00",
            "source_commit": "a" * 40,
            "jobs": [
                {"arm": arm, "seed": seed, "job_id": None, "state": "missing"}
                for arm in ARMS for seed in seeds
            ],
        }

    def test_selects_first_accuracy_max_and_lists_missing_cells(self):
        self.run_artifacts("W-G", 11)
        self.run_artifacts("P-O", 23)
        ledger = self.ledger()
        for job in ledger["jobs"]:
            if (job["arm"], job["seed"]) in {("W-G", 11), ("P-O", 23)}:
                job.update(job_id=f"{1195800 + job['seed']}.pbshpc",
                           state="F", exit_code=0, cost_units=5.0)
        result = report(self.root, ledger, (11, 23, 37))
        validated = [cell for cell in result["cells"] if cell["outcome"] == "validated"]
        self.assertEqual(len(result["cells"]), 15)
        self.assertEqual(len(validated), 2)
        for cell in validated:
            self.assertEqual((cell["best_epoch"], cell["successful_adamw_updates"]),
                             (2, 195320))
            self.assertEqual((cell["validation_accuracy"],
                              cell["validation_macro_ovo_auc"]), (0.8, 0.9))
        self.assertNotIn("validation_accuracy", result["arms"]["W-G"])
        self.assertFalse(result["held_out_test_used"])
        self.assertIsNone(result["cost"]["independently_verified_inr_sum"])

    def test_complete_three_seed_arm_has_prespecified_uncertainty(self):
        ledger = self.ledger()
        for seed in (11, 23, 37):
            self.run_artifacts("L-G", seed)
            job = next(item for item in ledger["jobs"]
                       if item["arm"] == "L-G" and item["seed"] == seed)
            job.update(job_id=f"11958{seed}.pbshpc", state="F", exit_code=0)
        summary = report(self.root, ledger, (11, 23, 37))["arms"]["L-G"]
        self.assertEqual(summary["validated_seeds"], [11, 23, 37])
        self.assertEqual(summary["validation_accuracy"]["mean"], 0.8)
        self.assertEqual(summary["validation_accuracy"]["sample_sd"], 0)
        self.assertEqual(summary["validation_accuracy"]["sem"], 0)
        self.assertEqual(summary["validation_accuracy"]["ci95_t"], [0.8, 0.8])

    def test_paired_gds_contrasts_require_all_four_arms_at_each_seed(self):
        scores = {
            11: {"L-B": 0.80, "L-G": 0.81, "W-B": 0.82, "W-G": 0.84},
            23: {"L-B": 0.78, "L-G": 0.80, "W-B": 0.81, "W-G": 0.82},
            37: {"L-B": 0.76, "L-G": 0.77, "W-B": 0.80, "W-G": 0.82},
        }
        ledger = self.ledger()
        for seed, arms in scores.items():
            for arm, accuracy in arms.items():
                self.run_artifacts(arm, seed, peak=accuracy)
                job = next(item for item in ledger["jobs"]
                           if item["arm"] == arm and item["seed"] == seed)
                job.update(job_id=f"{1195800 + seed}{list(arms).index(arm)}.pbshpc",
                           state="F", exit_code=0)

        paired = report(self.root, ledger, PHASE_ONE)["paired_gds_validation_accuracy"]
        self.assertTrue(paired["complete"])
        self.assertEqual(paired["missing_cells"], [])
        self.assertAlmostEqual(paired["contrasts"]["legacy_gate"]["mean"], 0.0133333333)
        self.assertAlmostEqual(paired["contrasts"]["wide_gate"]["mean"], 0.0166666667)
        self.assertAlmostEqual(paired["contrasts"]["gated_width"]["mean"], 0.0333333333)
        self.assertAlmostEqual(paired["contrasts"]["bias_only_width"]["mean"], 0.03)
        interaction = paired["contrasts"]["gate_width_interaction"]
        self.assertEqual(list(interaction["per_seed"]), list(PHASE_ONE))
        self.assertAlmostEqual(interaction["per_seed"][23], -0.01)
        self.assertAlmostEqual(interaction["mean"], 1 / 300)
        self.assertAlmostEqual(interaction["sem"], interaction["sample_sd"] / 3**0.5)
        self.assertLess(interaction["ci95_t"][0], 0)
        self.assertGreater(interaction["ci95_t"][1], 0)

        missing = next(job for job in ledger["jobs"]
                       if job["arm"] == "W-G" and job["seed"] == 37)
        missing.update(job_id=None, state="missing")
        missing.pop("exit_code")
        paired = report(self.root, ledger, PHASE_ONE)["paired_gds_validation_accuracy"]
        self.assertFalse(paired["complete"])
        self.assertEqual(paired["missing_cells"], [{"arm": "W-G", "seed": 37}])
        self.assertEqual(paired["contrasts"], {})

    def test_six_seed_report_separates_phase_means_and_requires_all_cells(self):
        seeds = PHASE_ONE + PHASE_TWO
        ledger = self.ledger(seeds)
        for seed in seeds:
            self.run_artifacts("L-G", seed, peak=0.8 if seed in PHASE_ONE else 0.9)
            job = next(item for item in ledger["jobs"]
                       if item["arm"] == "L-G" and item["seed"] == seed)
            job.update(job_id=f"11958{seed}.pbshpc", state="F", exit_code=0)
        result = report(self.root, ledger, seeds)
        self.assertEqual(len(result["cells"]), 30)
        self.assertAlmostEqual(result["arms"]["L-G"]["validation_accuracy"]["mean"], 0.85)
        self.assertEqual(result["phases"]["phase_one"]["arms"]["L-G"]
                         ["validation_accuracy"]["mean"], 0.8)
        self.assertEqual(result["phases"]["phase_two"]["arms"]["L-G"]
                         ["validation_accuracy"]["mean"], 0.9)
        self.assertEqual(len(result["arms"]["L-G"]["validation_accuracy"]["ci95_t"]), 2)
        self.assertNotIn("validation_accuracy", result["arms"]["W-G"])
        self.assertFalse(result["paired_gds_validation_accuracy"]["complete"])
        self.assertFalse(result["phases"]["phase_one"]
                         ["paired_gds_validation_accuracy"]["complete"])
        self.assertFalse(result["phases"]["phase_two"]
                         ["paired_gds_validation_accuracy"]["complete"])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            report(self.root, self.ledger(), seeds)

    def test_rejects_skipped_update_and_held_out_artifact(self):
        run = self.run_artifacts("L-G", 11, wrong_step=True)
        with self.assertRaisesRegex(ValueError, "AdamW step"):
            audit_run(self.root, "L-G", 11)
        (run / "test_predictions.npz").touch()
        with self.assertRaisesRegex(ValueError, "Held-out test artifact"):
            audit_run(self.root, "L-G", 11)

    def test_rejects_unverified_inr_and_duplicate_job_ids(self):
        ledger = self.ledger()
        ledger["jobs"][0].update(state="F", exit_code=1, job_id="1195800.pbshpc")
        with self.assertRaisesRegex(ValueError, "failure category"):
            report(self.root, ledger, (11, 23, 37))
        ledger["jobs"][0].update(
            failure_category="verified_io_error", verified_inr=1.5)
        with self.assertRaisesRegex(ValueError, "billing evidence"):
            report(self.root, ledger, (11, 23, 37))
        ledger["jobs"][0]["inr_evidence"] = "invoice-1"
        ledger["jobs"][1].update(state="F", exit_code=1, job_id="1195800.pbshpc",
                                 failure_category="verified_io_error")
        with self.assertRaisesRegex(ValueError, "Duplicate PBS job ID"):
            report(self.root, ledger, (11, 23, 37))


if __name__ == "__main__":
    unittest.main()
