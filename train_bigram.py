"""
Step 3/4: train the bigram baseline and check it against two reference points:
  1. uniform guessing: loss = ln(vocab_size), the "knows nothing" score
  2. counting bigrams: the exact best answer a bigram model can reach,
     computed directly from frequency counts with no gradient descent
If gradient descent works, the neural bigram should land close to (2).
"""
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from bigram import BigramLM
from data import DATA_DIR, TokenLoader
from tokenizer import BPETokenizer

BATCH_SIZE = 32
BLOCK_SIZE = 64
STEPS = 3000
LR = 1e-2
EVAL_EVERY = 500
EVAL_BATCHES = 50
SEED = 1337


def count_bigram_val_loss(train, val, vocab_size, k):
    """Val loss of the frequency-count bigram with add-k smoothing."""
    counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    np.add.at(counts, (train[:-1], train[1:]), 1)
    counts += k  # smoothing: unseen pairs would otherwise get probability 0 -> infinite loss
    probs = counts / counts.sum(axis=1, keepdims=True)
    return -np.log(probs[val[:-1], val[1:]]).mean()


@torch.no_grad()
def estimate_loss(model, loaders):
    model.eval()
    out = {}
    for split, loader in loaders.items():
        losses = [model(*loader.get_batch())[1].item() for _ in range(EVAL_BATCHES)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


@torch.no_grad()
def exact_val_loss(model, val, device):
    """Bigram loss over every consecutive pair in val (no sampling noise)."""
    ids = torch.from_numpy(val.astype(np.int64)).to(device)
    logits, _ = model(ids[:-1].unsqueeze(0))
    return F.cross_entropy(logits[0], ids[1:]).item()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = BPETokenizer.load(os.path.join(DATA_DIR, "tokenizer.json"))
    V = tok.vocab_size
    loaders = {s: TokenLoader(s, BATCH_SIZE, BLOCK_SIZE, device) for s in ("train", "val")}
    train, val = np.asarray(loaders["train"].data), np.asarray(loaders["val"].data)

    print(f"uniform guessing:    val loss {math.log(V):.4f}")
    for k in (0.01, 0.1, 1.0):
        print(f"count bigram (k={k}): val loss {count_bigram_val_loss(train, val, V, k):.4f}")

    model = BigramLM(V).to(device)
    print(f"\nneural bigram: {sum(p.numel() for p in model.parameters()):,} parameters on {device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    t0 = time.time()
    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0:
            losses = estimate_loss(model, loaders)
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {time.time() - t0:.1f}s")
        if step == STEPS:
            break
        x, y = loaders["train"].get_batch()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(f"neural bigram exact val loss: {exact_val_loss(model, val, device):.4f}")

    start = torch.tensor([tok.encode("\n")], device=device)
    print("\n--- sample ---")
    print(tok.decode(model.generate(start, 200)[0].tolist()))


if __name__ == "__main__":
    main()
