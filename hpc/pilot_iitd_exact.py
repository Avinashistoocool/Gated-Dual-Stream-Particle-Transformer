"""Bounded full-cache A100 pilot for the corrected matched trainers.

This tests real train-cache batches, not validation accuracy or a complete
epoch. A successful pilot does not establish ten-epoch numerical stability.
"""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from gds_part_colab import GDSParT, GDSParTConfig
from train_gds_part import (exact_optimizer_step, make_lr_lambda, prepare_batch,
                            verify_optimizer_steps)
from train_part_official import (STEPS_PER_EPOCH, build_model, cache_loader,
                                 microbatch_size, model_inputs)


CASES = (("L-G", 11), ("L-B", 11), ("W-G", 11), ("W-B", 11),
         ("P-O", 11), ("P-O", 23), ("P-O", 37))
TOTAL_STEPS = STEPS_PER_EPOCH * 10


def _rng_state(loader):
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
        "train_loader_rng": loader.rng.bit_generator.state,
    }


def _restore_rng(state, loader):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
    loader.rng.bit_generator.state = state["train_loader_rng"]


def _equal_rng(expected, actual):
    return (
        expected["python"] == actual["python"]
        and expected["numpy"][0] == actual["numpy"][0]
        and np.array_equal(expected["numpy"][1], actual["numpy"][1])
        and expected["numpy"][2:] == actual["numpy"][2:]
        and torch.equal(expected["torch"], actual["torch"])
        and len(expected["cuda"]) == len(actual["cuda"])
        and all(torch.equal(a, b) for a, b in zip(expected["cuda"], actual["cuda"]))
        and expected["train_loader_rng"] == actual["train_loader_rng"]
    )


def _model(arm):
    if arm == "P-O":
        model = build_model()
        model.use_amp = True
        return model
    wide = arm.startswith("W")
    gated = arm.endswith("G")
    return GDSParT(GDSParTConfig(
        embed_dim=128, n_heads=8, n_layers=8, ffn_dim=512,
        pairwise_embed_dim=64, dropout=0.1, max_particles=128,
        n_cls_layers=2, pair_bias=True, per_layer_gate=False,
        embedding_mode="wide" if wide else "legacy",
        gate_mode="identity" if gated else "none",
    ))


def _training_state(model):
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9999),
                        use_buffers=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(int(TOTAL_STEPS * 0.05), TOTAL_STEPS))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    return ema, optimizer, scheduler, scaler


def _roundtrip(path, arm, loader, model, ema, optimizer, scheduler, scaler, step,
               device="cuda"):
    verify_optimizer_steps(optimizer, step)
    if scheduler.state_dict()["last_epoch"] != step or int(ema.n_averaged) != step:
        raise ValueError("Scheduler or EMA is out of sync with AdamW")
    state = {
        "global_step": step, "model_state": model.state_dict(),
        "ema_state": ema.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
        "rng_state": _rng_state(loader),
        "trimmer_counter": model.trimmer._counter if hasattr(model, "trimmer") else None,
        "ema_trimmer_counter": ema.module.trimmer._counter if hasattr(ema.module, "trimmer") else None,
    }
    pending = path.with_suffix(".pending")
    torch.save(state, pending)
    os.replace(pending, path)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    restored = _model(arm).to(device)
    restored_ema, restored_optimizer, restored_scheduler, restored_scaler = _training_state(restored)
    restored.load_state_dict(saved["model_state"], strict=True)
    restored_ema.load_state_dict(saved["ema_state"])
    if saved["trimmer_counter"] is not None:
        restored.trimmer._counter = saved["trimmer_counter"]
    if saved["ema_trimmer_counter"] is not None:
        restored_ema.module.trimmer._counter = saved["ema_trimmer_counter"]
    restored_optimizer.load_state_dict(saved["optimizer_state"])
    restored_scheduler.load_state_dict(saved["scheduler_state"])
    restored_scaler.load_state_dict(saved["scaler_state"])
    _restore_rng(saved["rng_state"], loader)
    if not _equal_rng(saved["rng_state"], _rng_state(loader)):
        raise ValueError("Python, NumPy, Torch, CUDA or loader RNG round-trip failed")
    if restored_scaler.state_dict() != scaler.state_dict():
        raise ValueError("GradScaler round-trip failed")
    if restored_scheduler.state_dict()["last_epoch"] != step or int(restored_ema.n_averaged) != step:
        raise ValueError("Restored scheduler or EMA step mismatch")
    verify_optimizer_steps(restored_optimizer, step)
    if any(not torch.equal(p, q) for p, q in zip(model.parameters(), restored.parameters())):
        raise ValueError("Model parameters changed during checkpoint round-trip")
    return path.stat().st_size


def run_case(cache_dir, train, output, arm, seed, steps):
    if not torch.cuda.is_available():
        raise RuntimeError("Pilot requires a scheduled A100 GPU")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    loader, _ = cache_loader(cache_dir, "train", train, 512, seed)
    if len(loader) != STEPS_PER_EPOCH:
        raise ValueError("Pilot is not using the frozen 10M train cache")
    model = _model(arm).cuda()
    ema, optimizer, scheduler, scaler = _training_state(model)
    started = time.monotonic()
    retries = 0
    losses = []
    for step, batch in enumerate(loader, 1):
        if arm == "P-O":
            x, v, mask, labels = model_inputs(batch, "cuda")
            micro = microbatch_size((x,), 2_000_000)
            if step == 1:
                with torch.autocast("cuda", dtype=torch.float16):
                    pair_bias = model.pair_embed(v[:1])
                if pair_bias.dtype != torch.float32 or not torch.isfinite(pair_bias).all():
                    raise ValueError("Official pair embedding must remain finite float32")

            def backward():
                loss_sum = 0.0
                for start in range(0, len(labels), micro):
                    sl = slice(start, start + micro)
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(x[sl], v=v[sl], mask=mask[sl]).float()
                        loss = F.cross_entropy(
                            logits, labels[sl], reduction="sum", label_smoothing=0.1) / len(labels)
                    scaler.scale(loss).backward()
                    loss_sum += loss.detach().item()
                return loss_sum
        else:
            feats, pairs, mask, labels = prepare_batch(batch, "cuda")
            n = feats.shape[1]
            micro = max(1, min(len(labels), 2_000_000 // (n * n)))

            def backward():
                loss_sum = 0.0
                for start in range(0, len(labels), micro):
                    sl = slice(start, start + micro)
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(feats[sl], pairs[sl], mask=mask[sl]).float()
                        loss = F.cross_entropy(
                            logits, labels[sl], reduction="sum", label_smoothing=0.1) / len(labels)
                    scaler.scale(loss).backward()
                    loss_sum += loss.detach().item()
                return loss_sum

        loss, attempted_retries = exact_optimizer_step(
            optimizer, scaler, model.parameters(), 1.0, backward)
        if not math.isfinite(loss):
            raise ValueError("Nonfinite full-cache training loss")
        retries += attempted_retries
        losses.append(loss)
        scheduler.step()
        ema.update_parameters(model)
        verify_optimizer_steps(optimizer, step)
        if scheduler.state_dict()["last_epoch"] != step or int(ema.n_averaged) != step:
            raise ValueError("Protocol counters advanced without an optimizer update")
        if step >= steps:
            break
    if len(losses) != steps:
        raise ValueError("Pilot did not complete the required full-cache batches")
    checkpoint_bytes = _roundtrip(
        output / f"{arm.lower().replace('-', '')}_s{seed}.pt",
        arm, loader, model, ema, optimizer, scheduler, scaler, steps)
    return {
        "arm": arm, "seed": seed, "batches": steps, "successful_adamw_updates": steps,
        "scheduler_steps": scheduler.state_dict()["last_epoch"],
        "ema_updates": int(ema.n_averaged), "amp_overflow_retries": retries,
        "train_loss_each_batch": losses, "checkpoint_bytes": checkpoint_bytes,
        "scaler_rng_roundtrip": True, "elapsed_seconds": time.monotonic() - started,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Frozen train ROOT directory naming the cache")
    parser.add_argument("--val", required=True, help="Frozen val ROOT directory for manifest identity only")
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 2 or args.steps > 4:
        parser.error("--steps must be 2..4 to keep this pilot bounded")
    if not args.output.is_dir() or any(args.output.iterdir()):
        raise FileExistsError("Pilot output must be a new empty run directory")
    if not (Path(args.val).is_dir() and Path(args.train).is_dir()):
        raise FileNotFoundError("Frozen train and validation paths are required")
    results = []
    for arm, seed in CASES:
        result = run_case(args.cache_dir, args.train, args.output, arm, seed, args.steps)
        results.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    with (args.output / "pilot_results.json").open("w", encoding="utf-8") as stream:
        json.dump({"cases": results, "validation_or_test_used": False}, stream,
                  allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
