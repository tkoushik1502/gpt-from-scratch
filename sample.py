"""
Generate text from a trained checkpoint.

    python sample.py --prompt "ROMEO:" --temperature 0.8 --top_p 0.9
    python sample.py --show_probs --prompt "ROMEO:\nO my"   # next-token distribution at several temperatures
    python sample.py --benchmark                           # tokens/s with vs. without KV-cache
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from data import DATA_DIR
from model import GPT, GPTConfig
from tokenizer import BPETokenizer


def load(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = GPT(GPTConfig(**ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


def show_probs(model, tok, prompt, device):
    idx = torch.tensor([tok.encode(prompt)], device=device)
    with torch.no_grad():
        logits = model(idx)[0][0, -1].float()
    for temp in (0.5, 1.0, 1.5):
        probs = F.softmax(logits / temp, dim=-1)
        top = torch.topk(probs, 8)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum().item()
        row = "  ".join(f"{tok.decode([i])!r} {p:.0%}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"T={temp}: entropy {entropy:.2f} | {row}")


def benchmark(model, device, n_tokens):
    prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
    results = {}
    for use_cache in (False, True):
        model.generate(prompt, 20, temperature=0, use_cache=use_cache)  # warm-up
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        model.generate(prompt, n_tokens, temperature=0, use_cache=use_cache)
        if device == "cuda":
            torch.cuda.synchronize()  # GPU calls are async; wait before stopping the clock
        results[use_cache] = n_tokens / (time.time() - t0)
        print(f"{device} | cache={str(use_cache):5s} | {results[use_cache]:7.0f} tokens/s")
    print(f"{device} | speedup {results[True] / results[False]:.1f}x")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/gpt_10m.pt")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--num_tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--top_p", type=float, default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--show_probs", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    args.prompt = args.prompt.replace("\\n", "\n")  # allow "\n" on the command line

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(os.path.join(DATA_DIR, "tokenizer.json"))

    if args.benchmark:
        for dev in ([device, "cpu"] if device == "cuda" else ["cpu"]):
            benchmark(load(args.ckpt, dev), dev, args.num_tokens)
        return

    model = load(args.ckpt, device)
    if args.show_probs:
        show_probs(model, tok, args.prompt, device)
        return

    idx = torch.tensor([tok.encode(args.prompt)], device=device)
    out = model.generate(idx, args.num_tokens, temperature=args.temperature,
                         top_k=args.top_k, top_p=args.top_p, use_cache=not args.no_cache)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
