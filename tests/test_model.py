"""Smoke + shape tests. Run from the project root:  pytest tests/ -v"""
import math

import torch

import config
from src.model import GPT
from src.train import get_lr


def build_model():
    return GPT(
        config.VOCAB_SIZE,
        config.D_MODEL,
        config.N_LAYER,
        config.N_HEAD,
        config.FFN_DIM,
        config.CONTEXT_LEN,
        config.DROPOUT,
    )


def test_param_count():
    n = build_model().num_params()
    print(f"\nparam count: {n:,}")
    assert 900_000 < n < 1_200_000


def test_forward_shape():
    model = build_model()
    B, T = 2, 16
    idx = torch.randint(0, config.VOCAB_SIZE, (B, T))
    targets = torch.randint(0, config.VOCAB_SIZE, (B, T))
    logits, loss = model(idx, targets)
    assert logits.shape == (B, T, config.VOCAB_SIZE)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_generate_shape():
    model = build_model()
    idx = torch.randint(0, config.VOCAB_SIZE, (1, 4))
    out = model.generate(idx, max_new_tokens=10)
    assert out.shape == (1, 14)


def test_lr_schedule():
    assert get_lr(0) == 0.0
    peak = get_lr(config.WARMUP_STEPS)
    assert math.isclose(peak, config.LR, rel_tol=1e-6)
    # warmup ramps up, post-warmup cosine decays below peak
    assert get_lr(config.WARMUP_STEPS // 2) < peak
    assert get_lr(config.MAX_STEPS - 1) < peak


def test_smoke_train():
    torch.manual_seed(0)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # overfit one tiny fixed batch; loss must fall and stay finite
    B, T = 4, 32
    x = torch.randint(0, config.VOCAB_SIZE, (B, T))
    y = torch.randint(0, config.VOCAB_SIZE, (B, T))

    _, first = model(x, y)
    for _ in range(30):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    _, last = model(x, y)

    assert torch.isfinite(last)
    assert last.item() < first.item()
