import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from hpc.evaluate_best import preflight, verify_test


class FinalEvaluationTest(unittest.TestCase):
    def test_only_completed_wide_test_blind_runs_may_evaluate(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "best.pt").touch()
            results = {
                "args": {"embedding_mode": "wide", "test": None, "epochs": 2},
                "history": [{"epoch": 1, "val_acc": 0.6}, {"epoch": 2, "val_acc": 0.7}],
            }

            def save():
                (run / "results.json").write_text(json.dumps(results), encoding="utf-8")

            save()
            self.assertEqual(preflight(run)[0], results)
            results["history"].pop()
            save()
            with self.assertRaisesRegex(ValueError, "finish all requested epochs"):
                preflight(run)
            results["history"].append({"epoch": 2, "val_acc": 0.7})
            results["args"]["test"] = "test"
            save()
            with self.assertRaisesRegex(ValueError, "never used the test split"):
                preflight(run)
            results["args"]["test"] = None
            save()
            (run / "test_eval_started").touch()
            with self.assertRaises(FileExistsError):
                preflight(run)

    def test_test_files_must_match_source_content_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test = root / "test"
            test.mkdir()
            (test / "HToBB_100.root").write_bytes(b"expected data")
            hashes = root / "hashes.json"
            hashes.write_text(json.dumps({
                "test/HToBB_100.root": hashlib.sha256(b"expected data").hexdigest()
            }), encoding="utf-8")
            verify_test(test, hashes)
            (test / "HToBB_100.root").write_bytes(b"altered data")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                verify_test(test, hashes)


if __name__ == "__main__":
    unittest.main()
