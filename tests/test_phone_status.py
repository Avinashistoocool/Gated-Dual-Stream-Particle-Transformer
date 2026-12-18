import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hpc.export_viewer_snapshot import build_snapshot
from hpc.phone_status import _pbs_status, render


class PhoneStatusTest(unittest.TestCase):
    def test_validation_is_not_mislabeled_as_held_out_test(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "events.jsonl").write_text("\n".join(json.dumps(event) for event in (
                {"kind": "epoch", "epoch": 2, "train_loss": 0.6, "train_acc": 0.8,
                 "val_acc": 0.75, "val_auc": 0.9},
                {"kind": "checkpoint", "file": "best.pt", "epoch": 2, "val_acc": 0.75},
            )) + "\n", encoding="utf-8")
            (run / "best.pt").touch()
            status = render(run)
            self.assertIn("Epoch 2:", status)
            self.assertIn("Best checkpoint: best.pt (epoch 2", status)
            self.assertNotIn("Held-out test", status)

            (run / "results.json").write_text(json.dumps({
                "test": {"n_jets": 1000, "accuracy": 0.84, "auc_macro_ovo": 0.97}
            }), encoding="utf-8")
            self.assertIn("Held-out test (1,000 jets, best checkpoint): accuracy 0.8400",
                          render(run))

    def test_private_snapshot_whitelists_history_and_holds_test_until_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "events.jsonl").write_text("\n".join(json.dumps(event) for event in (
                {"kind": "epoch", "epoch": 1, "train_loss": 0.5, "train_acc": 0.7,
                 "val_loss": 0.6, "val_acc": 0.72, "val_auc": 0.9,
                 "checkpoint_dir": "/private/checkpoint"},
                {"kind": "checkpoint", "file": "best.pt", "epoch": 1, "val_acc": 0.72},
            )) + "\n", encoding="utf-8")
            (run / "best.pt").touch()
            status = build_snapshot(run, "Running")
            self.assertEqual(status["cost"], {"verified": False})
            self.assertEqual(status["runs"][0]["best_validation"],
                             {"epoch": 1, "accuracy": 0.72})
            self.assertEqual(status["runs"][0]["metrics"]["test"], {})
            self.assertEqual(status["runs"][0]["history"][0]["val_auc"], 0.9)
            self.assertNotIn("/private/checkpoint", json.dumps(status))

            (run / "results.json").write_text(json.dumps({
                "args": {"token": "private-token"},
                "test": {"n_jets": 1_000_000, "accuracy": 0.8,
                         "auc_macro_ovo": 0.97, "path": "/private/data"},
            }), encoding="utf-8")
            status = build_snapshot(run, "Completed")
            self.assertEqual(status["runs"][0]["metrics"]["test"]["accuracy"], 0.8)
            self.assertNotIn("private-token", json.dumps(status))
            self.assertNotIn("/private/data", json.dumps(status))

    @patch("hpc.phone_status.shutil.which", return_value="/opt/pbs/bin/qstat")
    @patch("hpc.phone_status.subprocess.run")
    def test_finished_pbs_job_reports_exit_status(self, run, _which):
        run.side_effect = [
            type("Result", (), {"returncode": 35, "stderr": "Job has finished"})(),
            type("Result", (), {"returncode": 0, "stdout":
                 "    job_state = F\n    resources_used.walltime = 00:25:00\n"
                 "    Exit_status = 0\n"})(),
        ]
        self.assertEqual(_pbs_status("1194992.pbshpc"), "F (elapsed 00:25:00, exit 0)")
        self.assertEqual(run.call_args.args[0], ["qstat", "-xf", "1194992.pbshpc"])


if __name__ == "__main__":
    unittest.main()
