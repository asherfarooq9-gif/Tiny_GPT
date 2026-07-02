"""Lightweight in-process sweep runner.

Overrides config globals and re-runs train.main() for each variant. Only sweeps
parameters that do NOT change the tokenizer/vocab (depth, width, lr) so the
existing tokenized shards in data/ are reused.

Vocab sweeps (1024 vs 4096) require re-tokenizing first, e.g.:
    # edit config.VOCAB_SIZE = 1024, then
    python -m src.prepare_data   # writes a fresh tokenizer + shards
Run a vocab variant as its own prepare_data + train pass; this script does not
orchestrate that (different data on disk per vocab).

Usage:
    python -m src.sweep            # runs the default DEPTH_WIDTH + LR variants
"""
import os

import config
from src import train

# Each variant is a dict of config overrides. Name drives the output dir.
DEPTH_WIDTH = [
    {"name": "d4_w128", "N_LAYER": 4, "D_MODEL": 128, "FFN_DIM": 512, "N_HEAD": 4},
    {"name": "d6_w96", "N_LAYER": 6, "D_MODEL": 96, "FFN_DIM": 384, "N_HEAD": 4},
    {"name": "d2_w192", "N_LAYER": 2, "D_MODEL": 192, "FFN_DIM": 768, "N_HEAD": 4},
]

LR_VARIANTS = [
    {"name": "lr3e-4", "LR": 3e-4},
    {"name": "lr1e-3", "LR": 1e-3},
    {"name": "lr1e-4", "LR": 1e-4},
]


def run_variant(overrides):
    name = overrides["name"]
    saved = {k: getattr(config, k) for k in overrides if k != "name"}
    saved["CKPT_PATH"] = config.CKPT_PATH
    saved["LOG_PATH"] = config.LOG_PATH

    out_dir = os.path.join(config.CKPT_DIR, f"sweep_{name}")
    os.makedirs(out_dir, exist_ok=True)
    config.CKPT_PATH = os.path.join(out_dir, "model.pt")
    config.LOG_PATH = os.path.join(out_dir, "loss_log.csv")
    for k, v in overrides.items():
        if k != "name":
            setattr(config, k, v)

    print(f"\n===== sweep variant: {name} =====")
    try:
        train.main()
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def main(variants=None):
    if variants is None:
        variants = DEPTH_WIDTH + LR_VARIANTS
    for v in variants:
        run_variant(v)


if __name__ == "__main__":
    main()
