"""
Step 8 ablation: turn GPT-2 into a Llama-style model one change at a time,
training each variant with identical settings, and print a results table.

Each change is added on top of the previous one, so each row shows the effect
of one component. The baseline is repeated with extra seeds to measure the
run-to-run noise: a difference smaller than that noise isn't a real result.

    python ablate.py               # all runs (~20 min on an RTX 4050 Laptop)
    python ablate.py --table_only  # rebuild the table from saved checkpoints
"""
import argparse
import subprocess
import sys

import torch

from model import GPT, GPTConfig

MAX_STEPS = "1500"
COMMON = ["--max_steps", MAX_STEPS, "--eval_every", "250", "--eval_batches", "100"]

RUNS = [
    # (run name, label, extra args)
    ("abl_gpt2_s1", "GPT-2 baseline (seed 1)", ["--seed", "1"]),
    ("abl_gpt2_s2", "GPT-2 baseline (seed 2)", ["--seed", "2"]),
    ("abl_gpt2_s3", "GPT-2 baseline (seed 3)", ["--seed", "3"]),
    ("abl_rope", "+ RoPE", ["--seed", "1", "--pos_emb", "rope"]),
    ("abl_rms", "+ RMSNorm", ["--seed", "1", "--pos_emb", "rope", "--norm", "rmsnorm"]),
    ("abl_swiglu", "+ SwiGLU", ["--seed", "1", "--pos_emb", "rope", "--norm", "rmsnorm", "--mlp", "swiglu"]),
    ("abl_gqa", "+ GQA (2 kv heads)", ["--seed", "1", "--pos_emb", "rope", "--norm", "rmsnorm",
                                       "--mlp", "swiglu", "--n_kv_head", "2"]),
]


def summarize():
    rows = []
    for name, label, _ in RUNS:
        ckpt = torch.load(f"checkpoints/{name}.pt", map_location="cpu")
        params = GPT(GPTConfig(**ckpt["model_cfg"])).num_params()
        rows.append((label, params, ckpt["val_loss"], ckpt["step"]))

    base = [r[2] for r in rows[:3]]
    mean = sum(base) / len(base)
    std = (sum((b - mean) ** 2 for b in base) / (len(base) - 1)) ** 0.5
    print("| Model | Params | Best val loss | At step | vs. baseline mean |")
    print("|---|---|---|---|---|")
    for label, params, val, step in rows:
        print(f"| {label} | {params / 1e6:.2f}M | {val:.4f} | {step} | {val - mean:+.4f} |")
    print(f"\nbaseline: mean {mean:.4f}, std {std:.4f} over 3 seeds")


def finished(name):
    """A run is done when its loss log reached the final step. (The checkpoint
    alone isn't proof: a crashed run still leaves its best-so-far .pt behind.)"""
    try:
        with open(f"checkpoints/{name}.csv") as f:
            return f.read().strip().splitlines()[-1].split(",")[0] == MAX_STEPS
    except (FileNotFoundError, IndexError):
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table_only", action="store_true")
    args = p.parse_args()
    if not args.table_only:
        for name, label, extra in RUNS:
            if finished(name):
                print(f"=== {label}: already finished, skipping", flush=True)
                continue
            print(f"=== {label}", flush=True)
            subprocess.run([sys.executable, "train.py", "--run_name", name] + COMMON + extra, check=True)
    summarize()


if __name__ == "__main__":
    main()
