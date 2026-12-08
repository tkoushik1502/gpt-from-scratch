"""
Download TinyShakespeare, train the BPE tokenizer on it, and write the
tokenized train/val splits to data/ as flat uint16 arrays.
"""
import os
import time

import numpy as np
import requests

from tokenizer import BPETokenizer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
VOCAB_SIZE = 512
VAL_FRACTION = 0.1


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    raw_path = os.path.join(DATA_DIR, "input.txt")
    if not os.path.exists(raw_path):
        print(f"downloading {DATA_URL}")
        resp = requests.get(DATA_URL, timeout=30)
        resp.raise_for_status()
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(resp.text)
    with open(raw_path, encoding="utf-8") as f:
        text = f.read()
    print(f"dataset: {len(text):,} characters")

    # Split before training the tokenizer so it never sees validation text.
    split = int(len(text) * (1 - VAL_FRACTION))
    train_text, val_text = text[:split], text[split:]

    tok = BPETokenizer()
    t0 = time.time()
    tok.train(train_text, VOCAB_SIZE, verbose=True)
    print(f"trained tokenizer: vocab {tok.vocab_size} in {time.time() - t0:.1f}s")
    tok.save(os.path.join(DATA_DIR, "tokenizer.json"))

    for name, part in [("train", train_text), ("val", val_text)]:
        ids = tok.encode(part)
        assert tok.decode(ids) == part, f"{name}: round-trip failed"
        # uint16 holds ids up to 65535, half the size of int32 on disk.
        np.array(ids, dtype=np.uint16).tofile(os.path.join(DATA_DIR, f"{name}.bin"))
        print(f"{name}: {len(part):,} chars -> {len(ids):,} tokens "
              f"({len(part.encode('utf-8')) / len(ids):.2f} bytes/token)")


if __name__ == "__main__":
    main()
