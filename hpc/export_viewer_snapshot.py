"""Export a sanitized, private status snapshot from one wide training run."""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time


HISTORY_FIELDS = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_auc")
METRIC_FIELDS = ("n_jets", "loss", "accuracy", "auc_macro_ovo")


def _metrics(source):
    if not isinstance(source, dict):
        return {}
    return {key: source[key] for key in METRIC_FIELDS if key in source}


def build_snapshot(run, state):
    events_path = run / "events.jsonl"
    events = []
    if events_path.is_file():
        with events_path.open(encoding="utf-8") as stream:
            events = [json.loads(line) for line in stream if line.strip()]
    history = [
        {key: event[key] for key in HISTORY_FIELDS if key in event}
        for event in events if event.get("kind") == "epoch"
    ]
    record = {"state": state, "history": history, "metrics": {
        "train": {}, "validation": {}, "test": {},
    }}
    if history:
        latest = history[-1]
        record["metrics"]["train"] = {
            "loss": latest["train_loss"], "accuracy": latest["train_acc"],
        }
        record["metrics"]["validation"] = {
            "n_jets": 1_000_000, "loss": latest["val_loss"],
            "accuracy": latest["val_acc"], "auc_macro_ovo": latest["val_auc"],
        }
    best = next((event for event in reversed(events)
                 if event.get("kind") == "checkpoint" and event.get("file") == "best.pt"),
                None)
    if best and (run / "best.pt").is_file():
        record["best_validation"] = {
            "epoch": best["epoch"], "accuracy": best["val_acc"],
        }
    results_path = run / "results.json"
    if results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        record["metrics"]["test"] = _metrics(results.get("test"))
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runs": [record],
        "cost": {"verified": False},
    }


def export(run, viewer, state):
    info = viewer.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or (
        stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise PermissionError(f"Viewer must be an owner-only 0700 directory: {viewer}")
    payload = build_snapshot(run, state)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=viewer, prefix=".snapshot.",
            suffix=".json", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, allow_nan=False)
            stream.write("\n")
        os.chmod(temporary, 0o600)
        os.replace(temporary, viewer / "snapshot.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--viewer", type=Path, required=True)
    parser.add_argument("--state", choices=("Running", "Completed", "Failed"), required=True)
    parser.add_argument("--watch", type=int, help="Refresh period in seconds, inside PBS only")
    args = parser.parse_args()
    if args.watch is not None and args.watch < 30:
        parser.error("--watch must be at least 30 seconds")
    while True:
        if args.watch is None:
            export(args.run, args.viewer, args.state)
            return
        try:
            export(args.run, args.viewer, args.state)
        except (OSError, ValueError, KeyError) as exc:
            print(f"Private viewer snapshot refresh failed: {exc}", file=sys.stderr,
                  flush=True)
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
