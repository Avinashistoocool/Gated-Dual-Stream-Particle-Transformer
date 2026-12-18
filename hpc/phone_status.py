#!/usr/bin/env python3
"""Print a small, read-only status card for a private SSH terminal."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path


def _events(run):
    path = run / "events.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _latest(events, kind):
    return next((event for event in reversed(events) if event.get("kind") == kind), None)


def _pbs_status(job):
    if not re.fullmatch(r"\d+\.pbshpc", job):
        raise ValueError("Expected an IITD PBS job ID such as 123456.pbshpc")
    if not shutil.which("qstat"):
        raise RuntimeError("qstat unavailable; load /etc/profile.d/pbs.sh first")
    current = subprocess.run(["qstat", "-f", job], capture_output=True, text=True)
    if current.returncode:
        current = subprocess.run(["qstat", "-xf", job], capture_output=True, text=True)
    if current.returncode:
        raise RuntimeError(f"PBS could not find {job}: {current.stderr.strip()}")
    fields = dict(re.findall(r"^\s*(job_state|Exit_status|resources_used\.walltime)\s*=\s*(\S+)",
                             current.stdout, flags=re.MULTILINE))
    if "job_state" not in fields:
        raise RuntimeError(f"PBS returned no state for {job}")
    status = fields["job_state"]
    details = []
    if "resources_used.walltime" in fields:
        details.append(f"elapsed {fields['resources_used.walltime']}")
    if "Exit_status" in fields:
        details.append(f"exit {fields['Exit_status']}")
    return f"{status} ({', '.join(details)})" if details else status


def render(run, job=None):
    events = _events(run)
    epoch = _latest(events, "epoch")
    best = next((event for event in reversed(events)
                 if event.get("kind") == "checkpoint" and event.get("file") == "best.pt"), None)
    ended = _latest(events, "end")
    lines = ["# GDS-ParT wide run", f"Run: {run}"]
    if job:
        lines.append(f"PBS job {job}: {_pbs_status(job)}")
    if ended:
        lines.append(f"Training: {ended['status']}")
    if epoch:
        lines.append(
            f"Epoch {epoch['epoch']}: train loss {epoch['train_loss']:.4f}, "
            f"train accuracy {epoch['train_acc']:.4f}; "
            f"validation accuracy {epoch['val_acc']:.4f}, AUC {epoch['val_auc']:.4f}"
        )
    else:
        lines.append("Epoch: no completed epoch recorded")
    if best and (run / "best.pt").is_file():
        lines.append(f"Best checkpoint: best.pt (epoch {best['epoch']}, "
                     f"validation accuracy {best['val_acc']:.4f})")
    else:
        lines.append("Best checkpoint: not yet saved")

    results_path = run / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        test = results.get("test")
        if test:
            lines.append(f"Held-out test ({test['n_jets']:,} jets, best checkpoint): "
                         f"accuracy {test['accuracy']:.4f}, AUC {test['auc_macro_ovo']:.4f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--job", help="IITD PBS job ID (optional)")
    args = parser.parse_args()
    print(render(args.run, args.job))


if __name__ == "__main__":
    main()
