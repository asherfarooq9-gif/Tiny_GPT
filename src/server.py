import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import config
from src.model import GPT
from src.tokenizer_utils import load_tokenizer

app = FastAPI(title="TinyStories GPT")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["POST"],
    allow_headers=["*"],
)

_tok = None
_model = None


def _load():
    global _tok, _model
    if _model is not None:
        return
    _tok = load_tokenizer(config.TOKENIZER_PATH)
    m = GPT(
        config.VOCAB_SIZE,
        config.D_MODEL,
        config.N_LAYER,
        config.N_HEAD,
        config.FFN_DIM,
        config.CONTEXT_LEN,
        config.DROPOUT,
    ).to(config.DEVICE)
    m.load_state_dict(
        torch.load(config.CKPT_PATH, map_location=config.DEVICE, weights_only=True)
    )
    m.eval()
    _model = m


@app.on_event("startup")
def startup():
    _load()


class GenerateRequest(BaseModel):
    prompt: str = Field(default="Once upon a time", min_length=1, max_length=500)
    max_tokens: int = Field(default=150, ge=10, le=500)
    temperature: float = Field(default=0.6, ge=0.1, le=2.0)
    top_k: int = Field(default=40, ge=1, le=200)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


class GenerateResponse(BaseModel):
    text: str


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    _load()
    ids = _tok.encode(req.prompt).ids
    if not ids:
        raise HTTPException(status_code=400, detail="Prompt tokenized to empty sequence")
    idx = torch.tensor([ids], dtype=torch.long, device=config.DEVICE)
    amp_ctx = torch.autocast(
        device_type="cuda" if config.AMP_ENABLED else "cpu",
        dtype=torch.bfloat16,
        enabled=config.AMP_ENABLED,
    )
    with torch.no_grad(), amp_ctx:
        out = _model.generate(
            idx,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
        )
    text = _tok.decode(out[0].tolist())
    return GenerateResponse(text=text)
