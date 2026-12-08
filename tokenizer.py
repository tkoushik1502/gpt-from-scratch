"""
Byte-level BPE tokenizer, written from scratch.

Idea: start with 256 tokens (one per byte), then repeatedly find the most
frequent adjacent pair of tokens in the training text and merge it into a
new token. Each merge is a learned "rule". Encoding new text = applying the
rules in the order they were learned.
"""
import json
from collections import Counter

import regex as re

# GPT-4 style pre-tokenization pattern. Text is first split into chunks
# (words, numbers, punctuation, whitespace) and merges never cross chunk
# boundaries, so "dog." and "dog!" share the token for "dog".
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.pattern = re.compile(SPLIT_PATTERN)
        self.merges = {}  # (id_a, id_b) -> new_id, in the order learned
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        # Count each unique chunk once. Shakespeare has ~1M characters but
        # only ~25k unique chunks, so we do the pair counting on the chunks
        # weighted by frequency instead of on the raw text.
        chunk_counts = Counter(self.pattern.findall(text))
        words = [(list(chunk.encode("utf-8")), count) for chunk, count in chunk_counts.items()]

        for i in range(vocab_size - 256):
            stats = Counter()
            for ids, count in words:
                for pair in zip(ids, ids[1:]):
                    stats[pair] += count
            if not stats:
                break
            pair = max(stats, key=stats.get)
            new_id = 256 + i
            words = [(merge(ids, pair, new_id), count) for ids, count in words]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (i % 32 == 0 or i == vocab_size - 257):
                print(f"merge {i + 1:4d}: {pair} -> {new_id} {self.vocab[new_id]!r} (count {stats[pair]})")
        self._cache = {}

    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge available. Order matters:
            # later merges were learned on top of earlier ones.
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text):
        ids = []
        for chunk in self.pattern.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        # A token may hold half of a multi-byte character, so join the bytes
        # first and decode once; "replace" guards against invalid sequences.
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": [[a, b, new] for (a, b), new in self.merges.items()]}, f)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path, encoding="utf-8") as f:
            for a, b, new in json.load(f)["merges"]:
                tok.merges[(a, b)] = new
                tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
        return tok
