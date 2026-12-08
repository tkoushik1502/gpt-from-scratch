# GPT from Scratch

A small decoder-only transformer language model, built and trained from scratch in PyTorch. No `transformers` library, no pretrained tokenizer: every component is implemented by hand.

## Roadmap

- [x] Step 1: Dataset (TinyShakespeare)
- [x] Step 2: Byte-level BPE tokenizer
- [x] Step 3: Data loader (random context windows)
- [x] Step 4: Bigram baseline model
- [x] Step 5: Self-attention and the transformer block
- [x] Step 6: Training loop (AdamW, LR schedule, mixed precision)
- [x] Step 7: Sampling (temperature, top-k, top-p, KV-cache)
- [x] Step 8: Modern upgrades (RoPE, RMSNorm, SwiGLU, GQA) and ablations

## Project layout

```
data/              raw text + tokenized train/val .bin files (git-ignored)
tokenizer.py       byte-level BPE tokenizer (train / encode / decode / save / load)
prepare_data.py    downloads data, trains the tokenizer, writes train.bin / val.bin
data.py            batch loader: random (input, next-token target) windows via memmap
bigram.py          bigram language model (one V x V lookup table)
train_bigram.py    trains the bigram and compares it to uniform / counting baselines
model.py           GPT: causal self-attention, pre-norm residual blocks, KV-cache; switchable
                   GPT-2 / Llama-style parts (RoPE, RMSNorm, SwiGLU, grouped-query attention)
test_model.py      19 checks on both architectures: initial loss, causality, flash == manual
                   attention, overfit one batch, KV-cache == recompute, RoPE relative-position
                   property, SwiGLU param parity, GQA cache size
ablate.py          step 8 ablation runner (GPT-2 -> Llama one component at a time, 3-seed baseline)
train.py           training loop: warmup + cosine LR, bf16 autocast, grad clipping/accumulation,
                   decoupled weight decay, best-checkpoint saving, CSV loss log
sample.py          text generation (temperature / top-k / top-p), next-token probability
                   inspection, KV-cache speed benchmark
```

## Usage

```bash
pip install -r requirements.txt
python prepare_data.py
python test_model.py
python train.py                                   # 10.8M model, defaults in TrainConfig
python train.py --n_layer 4 --n_embd 128 --run_name small   # any setting can be overridden
python sample.py --prompt "ROMEO:\n" --temperature 1.0 --top_p 0.9
python sample.py --benchmark --num_tokens 1000
python ablate.py                                  # step 8 ablations, ~20 min
```

## Results

Tokenizer: byte-level BPE, vocab 512, 2.04 bytes/token on TinyShakespeare.

Validation loss (cross-entropy, nats/token, lower is better):

| Model | Params | Val loss |
|---|---|---|
| Uniform guess (ln 512) | 0 | 6.238 |
| Count bigram, add-0.1 smoothing (exact optimum) | 0 | 3.813 |
| Neural bigram, AdamW, 3000 steps | 262K | 3.831 |
| GPT 4L/4H/128d, ctx 128, plain loop (step 5) | 854K | 3.098 |
| same, full loop (step 6), dropout 0.2 | 854K | 3.368 |
| same, full loop (step 6), dropout 0.0 | 854K | 3.052 |
| GPT 6L/6H/384d, ctx 256, full loop, dropout 0.2 | 10.8M | **3.003** (step 1250) |

The neural bigram reaches within 0.02 of the closed-form counting solution, which confirms the training loop works before any attention is added.

Adding attention cuts val loss by 0.71 nats (perplexity ~46 -> ~22) in 21 s of training on an RTX 4050. Train loss (2.51) pulling away from val loss (3.12) after step 1750 shows the model has started to overfit; step 6 addresses this.

Step 6 findings:
- **Regularisation only helps models that overfit.** Dropout 0.2 cost the small, capacity-limited model 0.32 nats; with dropout off, the new loop (warmup + cosine decay, clipping, bf16) beats the plain loop by 0.05.
- **This setup is data-limited, not model-limited.** The 10.8M model reaches 3.003 by step 1250, then overfits hard (train 1.38 vs val 3.25 by step 3000, i.e. 50 epochs). 12.7x the parameters bought only 0.05 nats. The Chinchilla rule of thumb (~20 tokens per parameter) says a 10M model wants ~200M tokens; TinyShakespeare has 0.5M. Best-checkpoint saving keeps the step-1250 weights.
- Throughput: ~128K tokens/s steady state on an RTX 4050 Laptop (bf16), peak memory 0.98 GB.

### KV-cache (step 7)

Greedy decoding of 1000 tokens, fp32, cached output verified identical to full recompute:

| Model | Device | No cache | KV-cache | Speedup |
|---|---|---|---|---|
| 10.8M, ctx 256 | RTX 4050 | 435 tok/s | 298 tok/s | 0.7x |
| 10.8M, ctx 256 | CPU | 30 tok/s | 164 tok/s | 5.6x |
| 152M (untrained), ctx 1024 | RTX 4050 | 27 tok/s | 142 tok/s | 5.3x |

The cache saves FLOPs, so it only helps when FLOPs are the bottleneck. For the 10.8M model on GPU, a forward pass costs ~2.2 ms whether it covers 1 or 256 tokens: decoding is bound by kernel-launch and Python overhead, and the cache's extra concatenations make it slightly slower. On CPU, or at GPT-2 scale on GPU, compute dominates and the cache gives ~5x.

### Sampling (step 7)

Same prompt (`ROMEO:`), 10.8M checkpoint. Low temperature is fluent but loops (`If you would not be so.` three times at T=0); T=1.5 produces non-words (`perpeteitutiful`); top-k 20 and top-p 0.9 at T=1.0 keep variety while cutting the low-probability tail where the misspellings come from.

### GPT-2 -> Llama ablation (step 8)

6 layers, 6 heads, 384 dim, context 256, dropout 0.2, 1500 steps, identical settings and data order. Each row adds one change on top of the row above. The baseline was run with 3 seeds: **mean 2.9736, std 0.0052**, so differences under ~0.01 are noise.

| Model | Params | Best val loss | At step | vs. baseline mean |
|---|---|---|---|---|
| GPT-2 baseline (3 seeds) | 10.82M | 2.9771 / 2.9676 / 2.9762 | 1250-1500 | — |
| + RoPE | 10.82M | **2.8906** | 1000 | **-0.083** |
| + RMSNorm | 10.82M | 2.9032 | 1000 | -0.070 |
| + SwiGLU | 10.82M | 2.9382 | 750 | -0.036 |
| + GQA (2 kv heads) | 9.64M | 2.9477 | 750 | -0.026 |

Findings:
- **RoPE is the big win: -0.083, about 16 standard deviations of seed noise.** Shakespeare's patterns are relative ("a newline, then a name in capitals, then a colon"), and RoPE builds relative distance directly into the attention score instead of making the model learn 256 separate position vectors. It also lets the KV-cache slide past the context length instead of restarting.
- **RMSNorm: +0.013 vs. RoPE alone, borderline (~2.4 std).** It isn't meant to improve quality: it drops LayerNorm's mean subtraction and bias, making it cheaper and simpler at no real quality cost, which is what was observed.
- **SwiGLU learns faster but overfits sooner.** At step 250 it is 0.10 better (3.147 vs 3.246) and it peaks at step 750 instead of 1000, but the peak is 0.035 worse. With 0.5M tokens and 25 epochs, a more expressive MLP mostly memorises faster. In the data-rich regime Llama is trained in, the faster learning is what shows up.
- **GQA: 3x smaller KV-cache and 11% fewer parameters for +0.010 loss** (within ~2 std of noise). Its purpose is cheaper inference memory, not lower loss.
- Peak training memory rose from 0.98 to 1.35 GB because RoPE and RMSNorm compute in fp32 for numerical safety.
- A sliding RoPE cache matches a fresh recompute exactly only for 1-layer models. With more layers, cached keys in deeper layers carry information from tokens that have left the window (a 0.35 logit difference in a 4-layer model), the same effect that lets information propagate past the window in sliding-window-attention models such as Mistral.
