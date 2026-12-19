"""Audit trusted corrected run checkpoints for a validation-only matrix report.

The job ledger must come from independently verified PBS/account records.
This module never opens the test split or infers INR from allocation Cost units.
"""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import statistics

import torch


ARMS = {
    "L-G": ("lg", "legacy", "identity"),
    "L-B": ("lb", "legacy", "none"),
    "W-G": ("wg", "wide", "identity"),
    "W-B": ("wb", "wide", "none"),
    "P-O": ("po", None, None),
}
PHASE_ONE = (11, 23, 37)
PHASE_TWO = (41, 53, 67)
STEPS_PER_EPOCH = 19_532
GDS_CONTRASTS = {
    "legacy_gate": {"L-G": 1, "L-B": -1},
    "wide_gate": {"W-G": 1, "W-B": -1},
    "gated_width": {"W-G": 1, "L-G": -1},
    "bias_only_width": {"W-B": 1, "L-B": -1},
    "gate_width_interaction": {"W-G": 1, "W-B": -1, "L-G": -1, "L-B": 1},
}


def _checkpoint(path, step):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["global_step"] != step:
        raise ValueError(f"{path.name}: global_step differs from {step}")
    if checkpoint["scheduler_state"]["last_epoch"] != step:
        raise ValueError(f"{path.name}: scheduler differs from AdamW step")
    states = checkpoint["optimizer_state"]["state"].values()
    steps = [int(value["step"]) for value in states if value]
    if not steps or any(value != step for value in steps):
        raise ValueError(f"{path.name}: AdamW step differs from {step}")
    if int(checkpoint["ema_state"]["n_averaged"]) != step:
        raise ValueError(f"{path.name}: EMA step differs from {step}")
    if not checkpoint["scaler_state"] or checkpoint["amp_overflow_retries"] < 0:
        raise ValueError(f"{path.name}: missing AMP state")
    if checkpoint["train_loader_rng"] is None:
        raise ValueError(f"{path.name}: missing loader RNG")
    rng = checkpoint.get("rng_state", checkpoint.get("rng"))
    if not isinstance(rng, dict) or not all(
        name in rng and rng[name] is not None
        for name in ("python", "numpy", "torch", "cuda")
    ):
        raise ValueError(f"{path.name}: missing RNG state")
    return checkpoint


def _metrics(history):
    if len(history) != 10 or [row["epoch"] for row in history] != list(range(1, 11)):
        raise ValueError("Incomplete or nonsequential validation history")
    for row in history:
        for key in ("val_acc", "val_auc", "val_loss"):
            if not isinstance(row[key], (int, float)) or not math.isfinite(row[key]):
                raise ValueError(f"Nonfinite {key} in validation history")
    return max(history, key=lambda row: row["val_acc"])


def audit_run(root, arm, seed):
    """Audit owner-trusted artifacts; never read prediction files."""
    name, embedding, gate = ARMS[arm]
    run = root / f"{name}_s{seed}"
    if any(run.glob("*.pending")):
        raise ValueError("Interrupted checkpoint write")
    if (run / "test_predictions.npz").exists() or (run / "test_epoch.npz").exists():
        raise ValueError("Held-out test artifact found in a corrected run")
    with (run / "results.json").open(encoding="utf-8") as stream:
        results = json.load(stream)
    if "test" in results or results.get("args", {}).get("test"):
        raise ValueError("Corrected run unexpectedly used held-out test")
    last = _checkpoint(run / "last.pt", 10 * STEPS_PER_EPOCH)
    history = last["history"]
    chosen = _metrics(history)
    best_epoch = chosen["epoch"]
    best = _checkpoint(run / "best.pt", best_epoch * STEPS_PER_EPOCH)
    args = last["args"]
    if (args["seed"] != seed or args["synthetic"] or args["epochs"] != 10
            or args["batch_size"] != 512 or args["amp"] != 1
            or results["history"] != history or best["history"] != history[:best_epoch]
            or results["args"] != args
            or results["amp_overflow_retries"] != last["amp_overflow_retries"]):
        raise ValueError("Run recipe or validation history differs from corrected protocol")
    if arm == "P-O":
        if (last["contract"]["pair_embed_precision"] != "float32"
                or last["contract"]["amp_retry_policy"] != "same_batch_until_update_v1"
                or results["contract"] != last["contract"]
                or results["best_epoch"] != best_epoch
                or results["global_step"] != last["global_step"]
                or best["epoch"] != best_epoch):
            raise ValueError("Official ParT contract or selected epoch differs")
    elif (last["exact_updates"] is not True
          or args["embedding_mode"] != embedding or args["gate_mode"] != gate
          or args["per_layer_gate"] != 0 or args["pair_bias"] != 1
          or best["epoch"] + 1 != best_epoch):
        raise ValueError("GDS exact-update or architecture contract differs")
    if (best["history"][-1] != chosen
            or best["best_val_acc"] != chosen["val_acc"]
            or last["best_val_acc"] != chosen["val_acc"]):
        raise ValueError("Best checkpoint does not match prespecified accuracy selection")
    return {
        "best_epoch": best_epoch, "validation_accuracy": chosen["val_acc"],
        "validation_macro_ovo_auc": chosen["val_auc"],
        "successful_adamw_updates": last["global_step"],
        "amp_overflow_retries": last["amp_overflow_retries"],
    }


def _estimate(values, critical):
    mean = statistics.mean(values)
    sample_sd = statistics.stdev(values)
    sem = sample_sd / math.sqrt(len(values))
    return {
        "mean": mean, "sample_sd": sample_sd, "sem": sem,
        "ci95_t": [mean - critical * sem, mean + critical * sem],
    }


def _summaries(cells, seeds):
    critical = {3: 4.302653, 6: 2.570582}[len(seeds)]
    summaries = {}
    for arm in ARMS:
        rows = [cell for cell in cells if cell["arm"] == arm
                and cell["seed"] in seeds and cell["outcome"] == "validated"]
        summary = {"validated_seeds": [cell["seed"] for cell in rows]}
        if len(rows) == len(seeds):
            for key in ("validation_accuracy", "validation_macro_ovo_auc"):
                summary[key] = _estimate([cell[key] for cell in rows], critical)
        summaries[arm] = summary
    return summaries


def _paired_gds_accuracy(cells, seeds):
    by_arm_seed = {(cell["arm"], cell["seed"]): cell
                   for cell in cells if cell["outcome"] == "validated"}
    missing = [{"arm": arm, "seed": seed} for arm in ("L-G", "L-B", "W-G", "W-B")
               for seed in seeds if (arm, seed) not in by_arm_seed]
    if missing:
        return {"complete": False, "missing_cells": missing, "contrasts": {}}
    critical = {3: 4.302653, 6: 2.570582}[len(seeds)]
    contrasts = {}
    for name, coefficients in GDS_CONTRASTS.items():
        per_seed = {
            seed: sum(coefficient * by_arm_seed[arm, seed]["validation_accuracy"]
                      for arm, coefficient in coefficients.items())
            for seed in seeds
        }
        contrasts[name] = {
            "per_seed": per_seed,
            **_estimate(list(per_seed.values()), critical),
        }
    return {"complete": True, "missing_cells": [], "contrasts": contrasts}


def _cost(cells):
    return {
        "reconciled_cost_units_sum": sum(cell["cost_units"] for cell in cells)
        if all(cell["cost_units"] is not None for cell in cells) else None,
        "independently_verified_inr_sum": sum(cell["verified_inr"] for cell in cells)
        if all(cell["verified_inr"] is not None for cell in cells) else None,
    }


def report(root, ledger, seeds):
    if seeds not in (PHASE_ONE, PHASE_ONE + PHASE_TWO):
        raise ValueError("Only prespecified three- or six-seed designs are supported")
    if set(ledger) != {"observed_at", "source_commit", "jobs"}:
        raise ValueError("Unexpected job ledger fields")
    if not isinstance(ledger["source_commit"], str) or not re.fullmatch(
        r"[0-9a-f]{40}", ledger["source_commit"]
    ):
        raise ValueError("Source commit must be a full SHA-1")
    observed = datetime.fromisoformat(ledger["observed_at"])
    if observed.tzinfo is None:
        raise ValueError("PBS observation must include a timezone")
    expected = {(arm, seed) for arm in ARMS for seed in seeds}
    jobs = ledger["jobs"]
    if len(jobs) != len(expected) or {
        (job["arm"], job["seed"]) for job in jobs
    } != expected:
        raise ValueError("Job ledger must include each arm and seed exactly once")
    ids = [job["job_id"] for job in jobs if job["job_id"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate PBS job ID")
    cells = []
    for job in sorted(jobs, key=lambda row: (list(ARMS).index(row["arm"]), row["seed"])):
        arm, seed = job["arm"], job["seed"]
        if job["state"] not in ("F", "Q", "R", "H", "E", "missing"):
            raise ValueError("Unknown PBS job state")
        if (job["state"] == "F") != (job.get("exit_code") is not None):
            raise ValueError("Only completed PBS jobs may have an exit code")
        if job["state"] == "F" and (
            not isinstance(job["exit_code"], int) or isinstance(job["exit_code"], bool)
        ):
            raise ValueError("PBS exit code must be an integer")
        if job["state"] == "missing" and job["job_id"] is not None:
            raise ValueError("Missing job cannot have a PBS ID")
        if job["state"] != "missing" and not re.fullmatch(
            r"\d+\.pbshpc", str(job["job_id"])
        ):
            raise ValueError("Incorrect PBS job ID")
        for key in ("cost_units", "verified_inr"):
            amount = job.get(key)
            if amount is not None and (
                not isinstance(amount, (int, float)) or isinstance(amount, bool)
                or not math.isfinite(amount) or amount < 0
            ):
                raise ValueError(f"Invalid {key} in PBS ledger")
        if job.get("verified_inr") is not None and not job.get("inr_evidence"):
            raise ValueError("INR charge needs independent billing evidence")
        if job["state"] == "F" and job["exit_code"] != 0 and not job.get("failure_category"):
            raise ValueError("Failed job needs an explicit evidence-based failure category")
        if job["state"] == "F" and job["exit_code"] == 0:
            metrics = audit_run(root, arm, seed)
            outcome = "validated"
        else:
            metrics = {}
            outcome = "failed" if job["state"] == "F" else "incomplete"
        cells.append({
            "arm": arm, "seed": seed, "job_id": job["job_id"],
            "pbs_state": job["state"], "exit_code": job.get("exit_code"),
            "outcome": outcome, "cost_units": job.get("cost_units"),
            "verified_inr": job.get("verified_inr"),
            "inr_evidence": job.get("inr_evidence"),
            "failure_category": job.get("failure_category"), **metrics,
        })
    result = {
        "observed_at": ledger["observed_at"], "source_commit": ledger["source_commit"],
        "selection": "first epoch maximizing validation accuracy; AUC from that same epoch",
        "uncertainty": "sample SD, standard error and two-sided t 95% CI only for complete prespecified seed sets",
        "held_out_test_used": False, "cells": cells, "arms": _summaries(cells, seeds),
        "paired_gds_validation_accuracy": _paired_gds_accuracy(cells, seeds),
        "cost": _cost(cells),
    }
    if len(seeds) == 6:
        result["phases"] = {
            "phase_one": {
                "arms": _summaries(cells, PHASE_ONE),
                "paired_gds_validation_accuracy": _paired_gds_accuracy(cells, PHASE_ONE),
                "cost": _cost([cell for cell in cells if cell["seed"] in PHASE_ONE]),
            },
            "phase_two": {
                "arms": _summaries(cells, PHASE_TWO),
                "paired_gds_validation_accuracy": _paired_gds_accuracy(cells, PHASE_TWO),
                "cost": _cost([cell for cell in cells if cell["seed"] in PHASE_TWO]),
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--verified-jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--six-seeds", action="store_true",
                        help="Require all 30 cells and separate phase-one/phase-two summaries")
    args = parser.parse_args()
    with args.verified_jobs.open(encoding="utf-8") as stream:
        ledger = json.load(stream)
    result = report(args.run_root, ledger,
                    PHASE_ONE + PHASE_TWO if args.six_seeds else PHASE_ONE)
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
