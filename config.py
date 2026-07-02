import os
import torch

# Model — ~10M params
VOCAB_SIZE  = 4096
D_MODEL     = 256
N_LAYER     = 6
N_HEAD      = 8
FFN_DIM     = 1024
CONTEXT_LEN = 512
DROPOUT     = 0.1

# Training
BATCH_SIZE    = 32
LR            = 3e-4
WARMUP_STEPS  = 1000
MAX_STEPS     = 100_000
EVAL_INTERVAL = 2000
EVAL_ITERS    = 100
GRAD_CLIP     = 1.0

# Sampling during training
SAMPLE_INTERVAL = 2000
SAMPLE_PROMPT   = "Once upon a time"
SAMPLE_TOKENS   = 150

# Data prep — only download/tokenize this % of each split (int 1-100); None = full corpus
DATA_PCT = None

# Paths
DATA_DIR = "data"
TOKENIZER_PATH = "data/tokenizer.json"
CKPT_DIR = "checkpoints"
CKPT_PATH = os.path.join(CKPT_DIR, "model.pt")
LOG_PATH = os.path.join(CKPT_DIR, "loss_log.csv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Mixed precision: bf16 autocast on CUDA only
DTYPE = "bfloat16"
AMP_ENABLED = DEVICE == "cuda"
