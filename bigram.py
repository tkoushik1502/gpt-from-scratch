"""
Bigram language model: predicts the next token from the current token only.

The whole model is one V x V table: row i holds the logits (unnormalised
log-probabilities) for which token comes after token i. It has no memory of
anything earlier, which is exactly the weakness attention will fix.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # (B, T) -> (B, T, V)
        loss = None
        if targets is not None:
            # cross_entropy wants (N, V) logits and (N,) targets.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -1:])  # a bigram only needs the last token
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
