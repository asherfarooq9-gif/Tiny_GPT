import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
import math
import torch

import config
from src.model import GPT
from src.dataset import get_batch
from src.tokenizer_utils import load_tokenizer


def get_lr(step):
    if step < config.WARMUP_STEPS:
        return config.LR * step / config.WARMUP_STEPS
    progress = (step - config.WARMUP_STEPS) / max(1, config.MAX_STEPS - config.WARMUP_STEPS)
    return 0.5 * config.LR * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def estimate_loss(model, device, amp_ctx):
    model.eval()
    out = {}
    for split in ["train", "validation"]:
        losses = []
        for _ in range(config.EVAL_ITERS):
            x, y = get_batch(split, config.BATCH_SIZE, config.CONTEXT_LEN, device)
            with amp_ctx:
                _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


@torch.no_grad()
def sample(model, tok, device, amp_ctx):
    model.eval()
    ids = tok.encode(config.SAMPLE_PROMPT).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    with amp_ctx:
        out = model.generate(idx, config.SAMPLE_TOKENS, temperature=0.8, top_k=50)
    model.train()
    return tok.decode(out[0].tolist())


def _init_log():
    new_file = not os.path.exists(config.LOG_PATH)
    f = open(config.LOG_PATH, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["step", "train_loss", "val_loss"])
        f.flush()
    return f, writer


RESUME_PATH = os.path.join(config.CKPT_DIR, "train_state.pt")


def main():
    device = config.DEVICE
    os.makedirs(config.CKPT_DIR, exist_ok=True)

    amp_ctx = torch.autocast(
        device_type="cuda" if config.AMP_ENABLED else "cpu",
        dtype=torch.bfloat16,
        enabled=config.AMP_ENABLED,
    )

    model = GPT(
        config.VOCAB_SIZE,
        config.D_MODEL,
        config.N_LAYER,
        config.N_HEAD,
        config.FFN_DIM,
        config.CONTEXT_LEN,
        config.DROPOUT,
    ).to(device)
    print("params:", model.num_params())
    print(f"device: {device}  bf16: {config.AMP_ENABLED}")

    tok = load_tokenizer(config.TOKENIZER_PATH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)

    start_step = 0
    if os.path.exists(RESUME_PATH):
        state = torch.load(RESUME_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"] + 1
        print(f"resumed from step {start_step}")
    elif os.path.exists(config.CKPT_PATH):
        model.load_state_dict(torch.load(config.CKPT_PATH, map_location=device, weights_only=True))
        if os.path.exists(config.LOG_PATH):
            with open(config.LOG_PATH, encoding="utf-8") as f:
                lines = f.read().strip().splitlines()
            for line in reversed(lines):
                parts = line.split(",")
                if parts[0].isdigit():
                    start_step = int(parts[0]) + 1
                    break
        print(f"loaded weights from model.pt, resuming from step {start_step}")

    log_file, log_writer = _init_log()

    try:
        for step in range(start_step, config.MAX_STEPS):
            lr = get_lr(step)
            for g in optimizer.param_groups:
                g["lr"] = lr

            x, y = get_batch("train", config.BATCH_SIZE, config.CONTEXT_LEN, device)
            with amp_ctx:
                _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            optimizer.step()

            if step % config.EVAL_INTERVAL == 0 or step == config.MAX_STEPS - 1:
                losses = estimate_loss(model, device, amp_ctx)
                print(f"step {step}: train {losses['train']:.4f} val {losses['validation']:.4f}")
                log_writer.writerow([step, losses["train"], losses["validation"]])
                log_file.flush()
                torch.save(model.state_dict(), config.CKPT_PATH)
                torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, RESUME_PATH)

            if config.SAMPLE_INTERVAL and step % config.SAMPLE_INTERVAL == 0:
                print(f"--- sample @ step {step} ---")
                text = sample(model, tok, device, amp_ctx)
                print(text.encode("utf-8", errors="replace").decode("utf-8"))
                print("---")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
