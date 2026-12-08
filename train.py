"""
Train the GPT on TinyShakespeare.

Every setting in TrainConfig can be overridden from the command line, which
is how the ablations are run:

    python train.py
    python train.py --n_layer 4 --n_head 4 --n_embd 128 --block_size 128 --run_name small

Writes checkpoints/<run_name>.pt (best val loss) and checkpoints/<run_name>.csv (loss log).
"""
import argparse
import csv
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch

from data import DATA_DIR, TokenLoader
from model import GPT, GPTConfig
from tokenizer import BPETokenizer


@dataclass
class TrainConfig:
    # model
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 256
    dropout: float = 0.2
    pos_emb: str = "learned"  # learned | rope
    norm: str = "layernorm"  # layernorm | rmsnorm
    mlp: str = "gelu"  # gelu | swiglu
    n_kv_head: int = 0  # 0 = n_head (multi-head); fewer = grouped-query attention
    # optimisation
    batch_size: int = 32
    grad_accum: int = 1  # effective batch = batch_size * grad_accum
    max_steps: int = 3000
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta2: float = 0.95
    grad_clip: float = 1.0
    # eval / io
    eval_every: int = 250
    eval_batches: int = 50
    out_dir: str = "checkpoints"
    run_name: str = "gpt"
    seed: int = 1337


def parse_args():
    parser = argparse.ArgumentParser()
    for f in fields(TrainConfig):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return TrainConfig(**vars(parser.parse_args()))


def get_lr(step, tc):
    """Linear warmup, then cosine decay from lr down to min_lr."""
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    progress = min(1.0, (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps))
    return tc.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (tc.lr - tc.min_lr)


@torch.no_grad()
def estimate_loss(model, loaders, n_batches, ctx):
    model.eval()  # turns dropout off
    out = {}
    for split, loader in loaders.items():
        total = 0.0
        for _ in range(n_batches):
            with ctx:
                total += model(*loader.get_batch())[1].item()
        out[split] = total / n_batches
    model.train()
    return out


def main():
    tc = parse_args()
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # TF32 matmuls: ~free speedup on any fp32 ops left outside autocast.
    torch.backends.cuda.matmul.allow_tf32 = True
    # bf16 autocast: matmuls run in 16-bit (2x faster, half the memory), while
    # weights and the optimiser state stay in fp32. bf16 keeps fp32's exponent
    # range, so unlike fp16 it needs no loss scaling.
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

    tok = BPETokenizer.load(os.path.join(DATA_DIR, "tokenizer.json"))
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=tc.block_size, n_layer=tc.n_layer,
                    n_head=tc.n_head, n_embd=tc.n_embd, dropout=tc.dropout, pos_emb=tc.pos_emb,
                    norm=tc.norm, mlp=tc.mlp, n_kv_head=tc.n_kv_head)
    loaders = {s: TokenLoader(s, tc.batch_size, tc.block_size, device) for s in ("train", "val")}

    model = GPT(cfg).to(device)
    optimizer = model.configure_optimizer(tc.lr, tc.weight_decay, (0.9, tc.beta2), device)
    tokens_per_step = tc.batch_size * tc.grad_accum * tc.block_size
    print(f"{model.num_params():,} parameters | {tokens_per_step:,} tokens/step | "
          f"{tc.max_steps * tokens_per_step / len(loaders['train']):.1f} epochs")

    os.makedirs(tc.out_dir, exist_ok=True)
    ckpt_path = os.path.join(tc.out_dir, f"{tc.run_name}.pt")
    log_file = open(os.path.join(tc.out_dir, f"{tc.run_name}.csv"), "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "train_loss", "val_loss", "lr"])

    best_val = float("inf")
    t0 = time.time()
    for step in range(tc.max_steps + 1):
        lr = get_lr(step, tc)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % tc.eval_every == 0 or step == tc.max_steps:
            losses = estimate_loss(model, loaders, tc.eval_batches, ctx)
            log.writerow([step, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.2e}"])
            log_file.flush()
            mark = ""
            if losses["val"] < best_val:
                # Keep the best model, not the last one: if training overfits,
                # the final weights are worse than an earlier snapshot.
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "model_cfg": asdict(cfg),
                            "train_cfg": asdict(tc), "step": step, "val_loss": best_val}, ckpt_path)
                mark = " *saved"
            elapsed = time.time() - t0
            tok_s = step * tokens_per_step / elapsed if step else 0
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                  f"lr {lr:.2e} | {elapsed:6.1f}s | {tok_s:,.0f} tok/s{mark}")
        if step == tc.max_steps:
            break

        # Gradient accumulation: add up gradients from several small batches,
        # then take one step, to mimic a batch too big to fit in VRAM.
        for _ in range(tc.grad_accum):
            x, y = loaders["train"].get_batch()
            with ctx:
                _, loss = model(x, y)
            (loss / tc.grad_accum).backward()
        # Clipping caps the gradient norm, so one weird batch can't throw the
        # weights far off course with a huge update.
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    log_file.close()
    print(f"\nbest val loss {best_val:.4f} -> {ckpt_path}")
    if device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    model.eval()
    start = torch.tensor([tok.encode("\n")], device=device)
    with ctx:
        sample = model.generate(start, 300)
    print("\n--- sample (best checkpoint) ---")
    print(tok.decode(sample[0].tolist()))


if __name__ == "__main__":
    main()
