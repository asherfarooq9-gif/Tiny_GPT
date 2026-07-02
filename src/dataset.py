import os
import numpy as np
import torch

import config


_MEMMAP_CACHE = {}


def load_split(split):
    if split not in _MEMMAP_CACHE:
        path = os.path.join(config.DATA_DIR, f"{split}.bin")
        _MEMMAP_CACHE[split] = np.memmap(path, dtype=np.uint16, mode="r")
    return _MEMMAP_CACHE[split]


def get_batch(split, batch_size, context_len, device):
    data = load_split(split)
    ix = np.random.randint(0, len(data) - context_len - 1, size=batch_size)
    x = torch.stack([torch.from_numpy(data[i : i + context_len].astype(np.int64)) for i in ix])
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + context_len].astype(np.int64)) for i in ix]
    )
    return x.to(device), y.to(device)
