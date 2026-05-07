"""
Data Preparation — Tokenize CodeParrot Python dataset
Saves to binary .bin files for fast memory-mapped loading during training.
Author: Atharva Patel
"""

import os
import sys
import numpy as np
import tiktoken
from pathlib import Path
from tqdm import tqdm

try:
    from datasets import load_dataset
except ImportError:
    print("ERROR: Run  pip install datasets  first")
    sys.exit(1)


def prepare_codeparrot(
    save_dir:    str = "data/processed",
    max_samples: int = 100_000,
    val_split:   float = 0.05,
    min_chars:   int = 200,
):
    """
    Download and tokenize CodeParrot (Python code) dataset.

    Args:
        save_dir:    Where to save .bin files
        max_samples: Max documents to process (more = longer training)
        val_split:   Fraction for validation
        min_chars:   Skip documents shorter than this
    """
    os.makedirs(save_dir, exist_ok=True)
    enc = tiktoken.get_encoding("cl100k_base")
    eot = enc.eot_token   # end-of-text separator between documents

    print(f"Loading CodeParrot dataset ({max_samples:,} samples)...")
    ds = load_dataset(
        "codeparrot/codeparrot-clean",
        split=f"train[:{max_samples}]",
        trust_remote_code=True,
    )
    print(f"  Downloaded {len(ds):,} files")

    # Filter very short files
    ds = ds.filter(lambda x: len(x["content"]) >= min_chars)
    print(f"  After filtering: {len(ds):,} files")

    # Split
    split_idx  = int(len(ds) * (1 - val_split))
    train_data = ds.select(range(split_idx))
    val_data   = ds.select(range(split_idx, len(ds)))
    print(f"  Train: {len(train_data):,}  |  Val: {len(val_data):,}")

    def tokenize_and_save(dataset, path: str, name: str):
        print(f"\nTokenizing {name}...")
        all_tokens = []
        for row in tqdm(dataset, desc=name):
            tokens = enc.encode_ordinary(row["content"])
            tokens.append(eot)
            all_tokens.extend(tokens)

        arr = np.array(all_tokens, dtype=np.uint32)
        arr.tofile(path)
        size_mb = arr.nbytes / 1e6
        print(f"  Saved {len(arr):,} tokens → {path}  ({size_mb:.1f} MB)")
        return len(arr)

    n_train = tokenize_and_save(train_data, f"{save_dir}/train.bin", "train")
    n_val   = tokenize_and_save(val_data,   f"{save_dir}/val.bin",   "val")

    print(f"\n✅ Dataset ready!")
    print(f"   Total tokens: {n_train + n_val:,}")
    print(f"   Train: {n_train:,}  |  Val: {n_val:,}")
    print(f"\nNext step: python model/train.py")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--samples",   type=int,   default=100_000)
    p.add_argument("--save_dir",  type=str,   default="data/processed")
    p.add_argument("--val_split", type=float, default=0.05)
    args = p.parse_args()

    prepare_codeparrot(
        save_dir=args.save_dir,
        max_samples=args.samples,
        val_split=args.val_split,
    )
