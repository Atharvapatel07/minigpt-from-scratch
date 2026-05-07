"""
MiniGPT Training Script
- Cosine LR schedule with linear warmup
- Gradient clipping
- Mixed precision (bfloat16 on supported hardware)
- Checkpoint saving/loading
- W&B experiment tracking
- Estimated time to completion
Author: Atharva Patel
"""

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.append(str(Path(__file__).parent.parent))
from model.transformer import MiniGPT, GPTConfig

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False
    print("wandb not found — logging to console only. Install with: pip install wandb")


# ──────────────────────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────────────────────

class TokenDataset(Dataset):
    """
    Memory-mapped token dataset.
    Uses np.memmap so the entire dataset doesn't need to fit in RAM.
    """
    def __init__(self, path: str, context_len: int):
        assert os.path.exists(path), f"Data file not found: {path}"
        self.data        = np.memmap(path, dtype=np.uint32, mode='r')
        self.context_len = context_len
        print(f"  Dataset: {len(self.data):,} tokens  ({len(self):,} samples)")

    def __len__(self) -> int:
        return len(self.data) - self.context_len

    def __getitem__(self, idx: int):
        chunk = torch.from_numpy(
            self.data[idx : idx + self.context_len + 1].astype(np.int64)
        )
        return chunk[:-1], chunk[1:]   # x, y (next-token targets)


# ──────────────────────────────────────────────────────────────
# LR SCHEDULE
# ──────────────────────────────────────────────────────────────

def get_lr(step: int, cfg: GPTConfig) -> float:
    """Cosine decay with linear warmup (GPT-3 style)."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * step / cfg.warmup_steps
    if step > cfg.max_steps:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
    coeff    = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


# ──────────────────────────────────────────────────────────────
# EVALUATION
# ──────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: MiniGPT, loader: DataLoader, device: str, max_batches: int = 50) -> float:
    model.eval()
    total_loss = 0.0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        _, loss = model(x.to(device), y.to(device))
        total_loss += loss.item()
    model.train()
    return total_loss / min(max_batches, len(loader))


# ──────────────────────────────────────────────────────────────
# CHECKPOINT
# ──────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, step, val_loss, cfg, name="ckpt"):
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    path = f"{cfg.checkpoint_dir}/{name}_{step}.pt"
    torch.save({
        "step":      step,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "val_loss":  val_loss,
        "config":    cfg.__dict__,
    }, path)
    # Also save "best" checkpoint separately
    if name == "best":
        torch.save({
            "step":      step,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss":  val_loss,
        }, f"{cfg.checkpoint_dir}/best.pt")
    print(f"  Saved checkpoint → {path}")
    return path


def load_checkpoint(model, optimizer, path, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["step"], ckpt.get("val_loss", float('inf'))


# ──────────────────────────────────────────────────────────────
# TRAINING LOOP
# ──────────────────────────────────────────────────────────────

def train(resume_from: str = None):
    cfg    = GPTConfig()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  MiniGPT Training")
    print(f"{'='*60}")
    print(f"  Device:  {device}")

    # Mixed precision — bfloat16 on Ampere+ GPUs, float16 on older
    dtype  = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.cuda.GradScaler(enabled=(device == "cuda"))
    ctx    = torch.autocast(device_type=device, dtype=dtype) if device == "cuda" else torch.no_grad().__class__()

    # Model
    model = MiniGPT(cfg).to(device)
    print(f"  Model:   {cfg.model_name}  ({model.count_parameters():,} params)")

    # Optimizer
    optimizer = model.configure_optimizers(cfg)

    # Resume from checkpoint
    start_step  = 0
    best_val    = float('inf')
    if resume_from:
        start_step, best_val = load_checkpoint(model, optimizer, resume_from, device)
        print(f"  Resumed from step {start_step}")

    # Data
    print(f"\n  Loading data...")
    train_ds = TokenDataset(cfg.train_data, cfg.context_len)
    val_ds   = TokenDataset(cfg.val_data,   cfg.context_len)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # W&B
    if HAS_WANDB:
        wandb.init(
            project=cfg.wandb_project,
            name=cfg.run_name,
            config=cfg.__dict__,
            resume="allow",
        )
        wandb.watch(model, log="gradients", log_freq=100)

    # Save config
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    cfg.save(f"{cfg.checkpoint_dir}/config.json")

    # Training loop
    model.train()
    train_iter = iter(train_dl)
    t0         = time.time()

    print(f"\n  Starting training: {cfg.max_steps:,} steps\n")
    print(f"  {'Step':>6}  {'Train Loss':>10}  {'Val Loss':>10}  {'PPL':>8}  {'LR':>10}  {'Tokens/s':>10}")
    print(f"  {'-'*70}")

    for step in range(start_step, cfg.max_steps):
        # LR update
        lr = get_lr(step, cfg)
        for g in optimizer.param_groups:
            g['lr'] = lr

        # Fetch batch
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dl)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        # Forward + backward
        with torch.autocast(device_type=device, dtype=dtype, enabled=(device=="cuda")):
            _, loss = model(x, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # Evaluation
        if step % cfg.eval_interval == 0 or step == cfg.max_steps - 1:
            val_loss   = evaluate(model, val_dl, device, cfg.eval_batches)
            perplexity = math.exp(val_loss)
            t1         = time.time()
            tokens_sec = cfg.batch_size * cfg.context_len * cfg.eval_interval / (t1 - t0)
            t0         = t1

            # ETA
            steps_left = cfg.max_steps - step
            eta_secs   = steps_left * (t1 - t0) / max(cfg.eval_interval, 1)
            eta_str    = f"{int(eta_secs//3600):02d}:{int((eta_secs%3600)//60):02d}"

            print(f"  {step:>6}  {loss.item():>10.4f}  {val_loss:>10.4f}  {perplexity:>8.1f}  {lr:>10.2e}  {tokens_sec:>8.0f}/s  ETA {eta_str}")

            if HAS_WANDB:
                wandb.log({
                    "train/loss":    loss.item(),
                    "val/loss":      val_loss,
                    "val/perplexity": perplexity,
                    "train/lr":      lr,
                    "train/grad_norm": grad_norm.item(),
                    "train/tokens_per_sec": tokens_sec,
                    "step": step,
                })

            # Save best
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(model, optimizer, step, val_loss, cfg, name="best")

        # Periodic checkpoint
        if step % cfg.save_interval == 0 and step > 0:
            save_checkpoint(model, optimizer, step, loss.item(), cfg, name="ckpt")

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best val loss: {best_val:.4f}  (PPL = {math.exp(best_val):.1f})")
    print(f"{'='*60}")

    if HAS_WANDB:
        wandb.finish()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()
    train(resume_from=args.resume)
