import os
from tokenizers import ByteLevelBPETokenizer, Tokenizer


def train_tokenizer(text_iter, vocab_size, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tmp_path = save_path + ".txt"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for line in text_iter:
            f.write(line.strip() + "\n")

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[tmp_path],
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
    )
    tokenizer.save(save_path)
    os.remove(tmp_path)
    return tokenizer


def load_tokenizer(path):
    return Tokenizer.from_file(path)
