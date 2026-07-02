import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import itertools
import numpy as np
from datasets import load_dataset

import config
from src.tokenizer_utils import train_tokenizer, load_tokenizer

# TinyStories train split has ~2.1M stories; validation ~22k
_SPLIT_SIZES = {"train": 2_119_719, "validation": 21_990}


def _stream_split(split, n):
    """Yield at most n stories from split via streaming (no full download)."""
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    return itertools.islice(ds, n)


def _n_stories(split):
    total = _SPLIT_SIZES.get(split, 100_000)
    if config.DATA_PCT is None:
        return None  # no limit
    return max(1, int(total * config.DATA_PCT / 100))


def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    pct = config.DATA_PCT
    print(f"data: {pct}% of each split (streaming — no full download)" if pct else "data: full dataset")

    if not os.path.exists(config.TOKENIZER_PATH):
        print("training tokenizer (20k stories)...")
        n_tok = min(20_000, _n_stories("train") or 20_000)
        train_tokenizer(
            (ex["text"] for ex in _stream_split("train", n_tok)),
            config.VOCAB_SIZE,
            config.TOKENIZER_PATH,
        )

    tok = load_tokenizer(config.TOKENIZER_PATH)
    eot_id = tok.token_to_id("<|endoftext|>")

    for split in ["train", "validation"]:
        out_path = os.path.join(config.DATA_DIR, f"{split}.bin")
        if os.path.exists(out_path):
            print(f"{out_path} exists, skipping")
            continue
        n = _n_stories(split)
        print(f"tokenizing {split} (up to {n} stories)..." if n else f"tokenizing {split} (all)...")
        ids = []
        source = _stream_split(split, n) if n else load_dataset("roneneldan/TinyStories", split=split)
        for ex in source:
            enc = tok.encode(ex["text"]).ids
            ids.extend(enc)
            ids.append(eot_id)
        arr = np.array(ids, dtype=np.uint16)
        arr.tofile(out_path)
        print(f"{split}: {len(arr):,} tokens")


if __name__ == "__main__":
    main()
