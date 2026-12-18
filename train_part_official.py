"""From-scratch JetClass trainer using weaver-core 0.4.17's official ParT model.

The matched run requires the frozen 10M/1M caches and a unique checkpoint
directory. This program never opens the test split. Its checkpoints contain
logits-model weights (not the softmax inference wrapper).
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.jetclass_cache import CLASS_LIST, CachedJetLoader
from train_gds_part import (compute_jet_tagging_metrics, exact_optimizer_step,
                            make_lr_lambda, verify_optimizer_steps)
from validate_pipeline import TO_OFFICIAL

WEAVER_VERSION = "0.4.17"
TRAIN_JETS = 10_000_000
VAL_JETS = 1_000_000
STEPS_PER_EPOCH = math.ceil(TRAIN_JETS / 512)


def build_model():
    import importlib.metadata

    version = importlib.metadata.version("weaver-core")
    if version != WEAVER_VERSION:
        raise RuntimeError(f"Official ParT requires weaver-core=={WEAVER_VERSION}, found {version}")
    from weaver.nn.model.ParticleTransformer import PairEmbed, ParticleTransformer

    class Float32PairEmbed(PairEmbed):
        def forward(self, x, uu=None):
            with torch.autocast("cuda", enabled=False):
                return super().forward(
                    x.float() if x is not None else None,
                    uu.float() if uu is not None else None)

    # Same official architecture as validate_pipeline, but with logits for training.
    model = ParticleTransformer(
        input_dim=17, num_classes=10, pair_input_dim=4,
        use_pre_activation_pair=False, embed_dims=[128, 512, 128],
        pair_embed_dims=[64, 64, 64], num_heads=8, num_layers=8,
        num_cls_layers=2, block_params=None,
        cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
        fc_params=[], activation="gelu", trim=True, for_inference=False)
    state = torch.get_rng_state()
    try:
        pair = Float32PairEmbed(4, 0, [64, 64, 64, 8],
                                use_pre_activation_pair=False)
        pair.load_state_dict(model.pair_embed.state_dict(), strict=True)
    finally:
        torch.set_rng_state(state)
    model.pair_embed = pair
    return model


def model_inputs(batch, device):
    feats, vectors, mask, labels = batch
    return (feats[..., TO_OFFICIAL].to(device).transpose(1, 2).contiguous(),
            vectors.to(device).transpose(1, 2).contiguous(),
            mask.to(device).unsqueeze(1).bool(),
            labels.to(device).long())


def microbatch_size(batch, max_pairs):
    n = batch[0].shape[-1]
    return max(1, min(batch[0].shape[0], max_pairs // (n * n)))


@torch.no_grad()
def validate(model, loader, device, amp, max_pairs):
    model.eval()
    scores, labels, loss_sum = [], [], 0.0
    for batch in loader:
        x, v, mask, y = model_inputs(batch, device)
        micro = microbatch_size((x,), max_pairs)
        for start in range(0, len(y), micro):
            sl = slice(start, start + micro)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x[sl], v=v[sl], mask=mask[sl]).float()
            loss_sum += F.cross_entropy(logits, y[sl], reduction="sum").item()
            scores.append(torch.softmax(logits, dim=-1).cpu().numpy())
            labels.append(y[sl].cpu().numpy())
    scores, labels = np.concatenate(scores), np.concatenate(labels)
    metrics = compute_jet_tagging_metrics(scores, labels, CLASS_LIST)
    metrics.update(loss=loss_sum / len(labels), n_jets=len(labels))
    return metrics, scores, labels


def cache_loader(root, split, source, batch_size, seed):
    name = f"{split}_{Path(source).name}_all_128"
    path = Path(root) / name
    if not (path / "DONE").is_file():
        raise FileNotFoundError(f"Frozen {split} cache missing: {path}")
    with (path / "meta.json").open() as fh:
        meta = json.load(fh)
    expected = TRAIN_JETS if split == "train" else VAL_JETS
    if (meta["n_jets"] != expected or meta["max_particles"] != 128
            or meta["classes"] != CLASS_LIST):
        raise ValueError(f"{split} cache is not the frozen {expected:,}-jet, 128-particle cache: {path}")
    loader = CachedJetLoader(str(path), batch_size, shuffle=split == "train", seed=seed)
    if len(loader.labels) != expected or len(loader.index) != expected:
        raise ValueError(f"{split} cache row count mismatch: {path}")
    return loader, str(path.resolve())


def _atomic_save(obj, path):
    pending = path.with_suffix(".pending")
    torch.save(obj, pending)
    os.replace(pending, path)


def _state_rng():
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _contract(args, paths):
    return {
        "train": paths[0], "val": paths[1], "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "warmup_frac": args.warmup_frac,
        "grad_clip": args.grad_clip, "max_pairs_per_step": args.max_pairs_per_step,
        "label_smoothing": args.label_smoothing, "ema_decay": args.ema_decay,
        "amp": args.amp, "max_particles": args.max_particles,
        "weaver_core": WEAVER_VERSION, "input_order": TO_OFFICIAL,
        "for_inference": False, "amp_retry_policy": "same_batch_until_update_v1",
        "pair_embed_precision": "float32",
    }


def train(args):
    if not args.synthetic and (not args.train or not args.val):
        raise ValueError("Both --train and --val are required")
    if not args.synthetic and (args.epochs != 10 or args.batch_size != 512):
        raise ValueError("Matched ParT requires 10 epochs and batch size 512")
    if not args.synthetic and (
        args.lr != 0.001 or args.weight_decay != 0.01
        or args.warmup_frac != 0.05 or args.grad_clip != 1
        or args.label_smoothing != 0.1 or args.ema_decay != 0.9999
        or args.amp != 1
    ):
        raise ValueError("Matched ParT requires the frozen AdamW/EMA/AMP training recipe")
    if args.max_particles != 128 or args.max_pairs_per_step < 128 * 128:
        raise ValueError("Requires 128 particles and at least one full pairwise sequence per microbatch")
    if args.epochs < 1 or args.batch_size < 1 or args.eval_batch_size < 1:
        raise ValueError("Epochs and batch sizes must be positive")
    if not (0 <= args.warmup_frac < 1 and 0 <= args.ema_decay < 1):
        raise ValueError("Invalid warmup or EMA decay")

    out = Path(args.checkpoint_dir)
    last, best = out / "last.pt", out / "best.pt"
    if args.resume:
        if not last.is_file():
            raise FileNotFoundError(f"No checkpoint to resume at {last}")
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Run directory must be new and empty: {out}")

    if args.synthetic:
        from gds_part_colab import GDSParTConfig, make_synthetic_batch

        def fake_loader(n):
            class Loader:
                rng = np.random.default_rng(args.seed)

                def __len__(self):
                    return n

                def __iter__(self):
                    for _ in range(n):
                        x, _, mask, y = make_synthetic_batch(
                            batch_size=args.batch_size, max_particles=8,
                            cfg=GDSParTConfig(), device="cpu")
                        v = torch.zeros(args.batch_size, 8, 4)
                        v[..., 3] = 1
                        yield x, v, mask, y
            return Loader()
        train_loader, val_loader = fake_loader(args.synthetic_batches), fake_loader(1)
        paths = ("synthetic-train", "synthetic-val")
    else:
        train_loader, train_path = cache_loader(
            args.cache_dir, "train", args.train, args.batch_size, args.seed)
        val_loader, val_path = cache_loader(
            args.cache_dir, "val", args.val, args.eval_batch_size, args.seed)
        paths = (train_path, val_path)
        if len(train_loader) != STEPS_PER_EPOCH or len(val_loader) != math.ceil(
                VAL_JETS / args.eval_batch_size):
            raise ValueError("Unexpected update count or validation count")

    contract = _contract(args, paths)
    ck = torch.load(last, map_location="cpu", weights_only=False) if args.resume else None
    if ck is not None:
        if ck["contract"] != contract:
            raise ValueError("Resume contract mismatch (cache, architecture or training settings)")
        if ck["epoch"] >= args.epochs or len(ck["history"]) != ck["epoch"]:
            raise ValueError("Checkpoint is complete or history is inconsistent")
        if not best.is_file() or "rng" not in ck or "train_loader_rng" not in ck:
            raise ValueError("Cannot safely resume incomplete checkpoint")
        previous_best = torch.load(best, map_location="cpu", weights_only=False)
        if (previous_best["epoch"] > ck["epoch"]
                or previous_best["best_val_acc"] != ck["best_val_acc"]
                or any(out.glob("*.pending"))
                or any((out / f"val_epoch_{n:02d}.npz").exists()
                       for n in range(ck["epoch"] + 1, args.epochs + 1))):
            raise ValueError("Run directory contains an incomplete epoch or inconsistent best checkpoint")
    out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and args.gpu_mem_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    amp = bool(args.amp and device == "cuda")
    model = build_model().to(device)
    # Weaver's forward owns an autocast context; an outer context alone is
    # overridden when model.use_amp is False.
    model.use_amp = amp
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay),
                        use_buffers=True) if args.ema_decay else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(int(total_steps * args.warmup_frac), total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best_acc, start_epoch, step = [], -1.0, 0, 0
    amp_retries = 0
    if ck:
        model.load_state_dict(ck["raw_model_state"])
        if ema is not None:
            ema.load_state_dict(ck["ema_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        scaler.load_state_dict(ck["scaler_state"])
        history, best_acc, start_epoch, step = (
            ck["history"], ck["best_val_acc"], ck["epoch"], ck["global_step"])
        amp_retries = ck["amp_overflow_retries"]
        if step != start_epoch * len(train_loader):
            raise ValueError("Checkpoint global step is inconsistent")
        verify_optimizer_steps(optimizer, step)
        if hasattr(model, "trimmer"):
            model.trimmer._counter = ck["trimmer_counter"]
            if ema:
                ema.module.trimmer._counter = ck["ema_trimmer_counter"]
        train_loader.rng.bit_generator.state = ck["train_loader_rng"]
        _restore_rng(ck["rng"])
    elapsed_before = ck.get("elapsed_seconds", 0.0) if ck else 0.0
    peak_before = ck.get("gpu_peak_allocated_bytes", 0) if ck else 0
    started = time.monotonic()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        correct = total = 0
        loss_sum = 0.0
        for batch in train_loader:
            x, v, mask, y = model_inputs(batch, device)
            micro = microbatch_size((x,), args.max_pairs_per_step)
            def backward():
                batch_loss = 0.0
                batch_correct = 0
                for start in range(0, len(y), micro):
                    sl = slice(start, start + micro)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        logits = model(x[sl], v=v[sl], mask=mask[sl]).float()
                        loss = F.cross_entropy(logits, y[sl], reduction="sum",
                                               label_smoothing=args.label_smoothing) / len(y)
                    scaler.scale(loss).backward()
                    batch_loss += loss.detach().item() * len(y)
                    batch_correct += (logits.detach().argmax(-1) == y[sl]).sum().item()
                return batch_loss, batch_correct

            (batch_loss, batch_correct), retries = exact_optimizer_step(
                optimizer, scaler, model.parameters(), args.grad_clip, backward)
            amp_retries += retries
            loss_sum += batch_loss
            correct += batch_correct
            total += len(y)
            scheduler.step()
            if ema:
                ema.update_parameters(model)
            step += 1
        if total != (args.batch_size * args.synthetic_batches if args.synthetic else TRAIN_JETS):
            raise ValueError(f"Training epoch covered {total} jets, expected frozen split")
        metrics, scores, labels = validate(
            ema.module if ema else model, val_loader, device, amp,
            args.max_pairs_per_step)
        if not args.synthetic and metrics["n_jets"] != VAL_JETS:
            raise ValueError("Validation did not cover the frozen 1M-jet split")
        np.savez_compressed(out / f"val_epoch_{epoch + 1:02d}.npz",
                            scores=scores, labels=labels)
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / total,
                        "train_acc": correct / total, "val_loss": metrics["loss"],
                        "val_acc": metrics["accuracy"], "val_auc": metrics["auc_macro_ovo"]})
        improved = metrics["accuracy"] > best_acc
        if improved:
            best_acc = metrics["accuracy"]
        verify_optimizer_steps(optimizer, step)
        state = {
            "epoch": epoch + 1, "global_step": step, "history": history,
            "best_val_acc": best_acc, "val_acc": metrics["accuracy"],
            "model_state": (ema.module if ema else model).state_dict(),
            "raw_model_state": model.state_dict(),
            "ema_state": ema.state_dict() if ema else None,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
            "amp_overflow_retries": amp_retries,
            "rng": _state_rng(), "train_loader_rng": train_loader.rng.bit_generator.state,
            "trimmer_counter": model.trimmer._counter if hasattr(model, "trimmer") else None,
            "ema_trimmer_counter": ema.module.trimmer._counter if ema and
            hasattr(ema.module, "trimmer") else None,
            "elapsed_seconds": elapsed_before + time.monotonic() - started,
            "gpu_peak_allocated_bytes": max(peak_before, torch.cuda.max_memory_allocated())
            if device == "cuda" else 0,
            "contract": contract, "args": vars(args),
        }
        if improved:
            _atomic_save(state, best)
        _atomic_save(state, last)
        print(f"epoch {epoch + 1}/{args.epochs}: val_acc={metrics['accuracy']:.6f}, "
              f"best={best_acc:.6f}, steps={step}", flush=True)

    best_state = torch.load(best, map_location="cpu", weights_only=False)
    if not args.synthetic and step != 195_320:
        raise ValueError(f"Matched update count is 195320, got {step}")
    verify_optimizer_steps(optimizer, step)
    with (out / "results.json").open("w") as fh:
        json.dump({"args": vars(args), "contract": contract, "history": history,
                   "best_epoch": best_state["epoch"], "best_val_acc": best_acc,
                   "global_step": step, "n_params": sum(p.numel() for p in model.parameters()),
                   "amp_overflow_retries": amp_retries,
                   "wall_seconds": elapsed_before + time.monotonic() - started,
                   "gpu_peak_allocated_bytes": max(peak_before, torch.cuda.max_memory_allocated())
                   if device == "cuda" else 0}, fh, indent=2)


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", help="Frozen train ROOT directory (identifies prebuilt cache)")
    ap.add_argument("--val", help="Frozen validation ROOT directory (identifies prebuilt cache)")
    ap.add_argument("--cache_dir", required=True, help="Prebuilt, verified JetClass cache root")
    ap.add_argument("--checkpoint_dir", required=True, help="New unique output directory")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--max_pairs_per_step", type=int, default=2_000_000)
    ap.add_argument("--amp", type=int, choices=[0, 1], default=1)
    ap.add_argument("--gpu_mem_fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--ema_decay", type=float, default=0.9999)
    ap.add_argument("--max_particles", type=int, default=128)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="Small local wiring test; never a matched run")
    ap.add_argument("--synthetic_batches", type=int, default=2)
    return ap


if __name__ == "__main__":
    train(build_argparser().parse_args())
