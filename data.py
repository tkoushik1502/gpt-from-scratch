"""
Batch loader: cuts random fixed-length windows out of the token stream.

For a window starting at i, the input is tokens[i : i+T] and the target is
tokens[i+1 : i+T+1], so every position learns to predict the next token.
One window of length T gives T training examples at once.
"""
import os

import numpy as np
import torch

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


class TokenLoader:
    def __init__(self, split, batch_size, block_size, device):
        # memmap reads from disk on demand instead of loading the whole file,
        # so the same code works when the dataset is larger than RAM.
        self.data = np.memmap(os.path.join(DATA_DIR, f"{split}.bin"), dtype=np.uint16, mode="r")
        self.batch_size = batch_size
        self.block_size = block_size
        self.device = device

    def __len__(self):
        return len(self.data)

    def get_batch(self):
        starts = np.random.randint(0, len(self.data) - self.block_size - 1, size=self.batch_size)
        x = np.stack([self.data[s:s + self.block_size] for s in starts])
        y = np.stack([self.data[s + 1:s + 1 + self.block_size] for s in starts])
        # uint16 -> int64 because nn.Embedding and cross_entropy expect long ids.
        x = torch.from_numpy(x.astype(np.int64))
        y = torch.from_numpy(y.astype(np.int64))
        if self.device == "cuda":
            # Pinned memory lets the CPU->GPU copy run asynchronously.
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)
