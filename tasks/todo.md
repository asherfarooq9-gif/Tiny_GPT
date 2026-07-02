# GPT 1M Params — TinyStories

## Target Config
- vocab_size 2048 (custom BPE)
- d_model 128
- n_layer 4
- n_head 4 (head_dim 32)
- ffn_dim 512 (4x)
- context_len 256
- tied embeddings
- total params ≈1.05M

## 1. Dataset
- [ ] Download TinyStories (HF: roneneldan/TinyStories)
- [ ] Train BPE tokenizer, vocab 2048
- [ ] Tokenize, save as binary shards
- [ ] Split train/val

## 2. Model
- [ ] nanoGPT-style decoder block
- [ ] Learned pos embed (or RoPE)
- [ ] Tied input/output embeddings
- [ ] Verify param count == target

## 3. Training
- [ ] AdamW, lr 3e-4, cosine decay
- [ ] Warmup 100 steps
- [ ] Batch size 64
- [ ] Mixed precision bf16
- [ ] Train 2-4 epochs
- [ ] Checkpoint every N steps

## 4. Eval
- [ ] Track val loss curve
- [ ] Sample generations every N steps
- [ ] Compare vs TinyStories-1M baseline (HF)
- [ ] Check grammar/coherence on prompts

## 5. Iterate
- [ ] Sweep vocab 1024 vs 4096
- [ ] Sweep depth vs width tradeoff
- [ ] Tune lr if loss stalls
