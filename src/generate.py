import sys
import torch

import config
from src.model import GPT
from src.tokenizer_utils import load_tokenizer


def main(prompt="Once upon a time"):
    device = config.DEVICE
    tok = load_tokenizer(config.TOKENIZER_PATH)

    model = GPT(
        config.VOCAB_SIZE,
        config.D_MODEL,
        config.N_LAYER,
        config.N_HEAD,
        config.FFN_DIM,
        config.CONTEXT_LEN,
        config.DROPOUT,
    ).to(device)
    model.load_state_dict(torch.load(config.CKPT_PATH, map_location=device))
    model.eval()

    ids = tok.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=200, temperature=0.8, top_k=50)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon a time"
    main(prompt)
