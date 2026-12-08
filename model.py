"""
A GPT-style decoder-only transformer.

    tokens -> token embedding (+ learned position embedding)
           -> N x Block( x + Attention(Norm(x)),  x + MLP(Norm(x)) )
           -> final Norm -> linear head -> logits over the vocabulary

Attention lets each token gather information from earlier tokens.
The MLP then processes that gathered information at each position.

The defaults are the GPT-2 architecture. Four switches turn it into the
Llama-style architecture used by most current open models:
    pos_emb="rope", norm="rmsnorm", mlp="swiglu", n_kv_head < n_head (GQA)
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128  # max context length
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    use_flash: bool = True  # fused attention kernel vs. the explicit math below
    pos_emb: str = "learned"  # "learned" (GPT-2) or "rope" (Llama)
    norm: str = "layernorm"  # "layernorm" (GPT-2) or "rmsnorm" (Llama)
    mlp: str = "gelu"  # "gelu" (GPT-2) or "swiglu" (Llama)
    n_kv_head: int = 0  # key/value heads; 0 = same as n_head (standard multi-head)


def rope_cos_sin(positions, head_dim, base=10000.0):
    """Rotation angles for RoPE. Each pair of dimensions spins at its own
    frequency, from fast (local detail) to very slow (long-range)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    angles = positions.float()[:, None] * inv_freq[None, :]  # (T, head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate each (x1, x2) dimension pair of q or k by its position's angle.
    Then q_m . k_n depends only on m - n: attention sees relative distance."""
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).type_as(x)


class RMSNorm(nn.Module):
    """LayerNorm without the mean subtraction and bias: just rescale each
    vector to unit root-mean-square, then apply a learned per-dim gain."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def make_norm(cfg):
    return RMSNorm(cfg.n_embd) if cfg.norm == "rmsnorm" else nn.LayerNorm(cfg.n_embd)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head or cfg.n_head
        assert self.n_head % self.n_kv_head == 0
        self.head_dim = cfg.n_embd // cfg.n_head
        self.use_flash = cfg.use_flash
        self.dropout = cfg.dropout
        # One matmul produces queries for all heads plus keys and values for
        # the (possibly fewer) key/value heads.
        kv_dim = self.n_kv_head * self.head_dim
        self.qkv = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * kv_dim, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # Lower-triangular mask: position t may only attend to positions <= t.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x, kv=None, rope=None):
        B, T, C = x.shape
        kv_dim = self.n_kv_head * self.head_dim
        q, k, v = self.qkv(x).split([C, kv_dim, kv_dim], dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): each head attends independently.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if rope is not None:
            # Rotate before caching, so cached keys already carry their position.
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)

        if kv is not None:
            # KV-cache: keys/values of earlier tokens never change (causal mask),
            # so reuse the stored ones and only compute them for the new tokens.
            if kv.k is not None:
                k = torch.cat([kv.k, k], dim=2)
                v = torch.cat([kv.v, v], dim=2)
            kv.k, kv.v = k, v
        if self.n_kv_head != self.n_head:
            # GQA: each key/value head is shared by a group of query heads. The
            # cache stores only the n_kv_head copies; expand them for the matmul.
            groups = self.n_head // self.n_kv_head
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        Tk = k.size(2)
        # The T new queries sit at positions Tk-T .. Tk-1, so they take those
        # rows of the mask. Without a cache (Tk == T) this is the usual [:T, :T].
        mask = self.mask[:, :, Tk - T:Tk, :Tk]

        if self.use_flash:
            drop = self.dropout if self.training else 0.0
            if Tk == T:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
            elif T == 1:
                # One new token may see every cached token, so no mask at all;
                # passing one would force a slower attention kernel.
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop)
        else:
            # score[i, j] = how relevant token j is to token i
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, nh, T, Tk)
            att = att.masked_fill(~mask, float("-inf"))  # hide the future
            att = F.softmax(att, dim=-1)  # each row sums to 1
            att = self.attn_drop(att)
            y = att @ v  # weighted average of values

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-join the heads
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class SwiGLU(nn.Module):
    """Gated MLP: one branch decides how much of the other branch to let
    through. Three matrices instead of two, so the hidden size is cut to 2/3
    of 4*n_embd to keep the parameter count equal to the GELU MLP."""

    def __init__(self, cfg):
        super().__init__()
        hidden = int(2 * 4 * cfg.n_embd / 3)
        # Round to a GPU-friendly multiple. Coarser rounding (Llama uses 256)
        # would add ~8% params at n_embd=128 and spoil the comparison with GELU.
        hidden = 8 * ((hidden + 7) // 8)
        self.gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else MLP(cfg)

    def forward(self, x, kv=None, rope=None):
        # Pre-norm residual: normalise the input to each sublayer, then add its
        # output back. The residual path gives gradients a straight highway.
        x = x + self.attn(self.ln1(x), kv, rope)
        x = x + self.mlp(self.ln2(x))
        return x


class LayerKV:
    """Keys and values one attention layer has computed so far."""

    def __init__(self):
        self.k = self.v = None


class KVCache:
    def __init__(self, n_layer):
        self.layers = [LayerKV() for _ in range(n_layer)]
        self.pos = 0  # absolute position of the next token

    @property
    def length(self):
        k = self.layers[0].k
        return 0 if k is None else k.size(2)

    def drop_oldest(self, n):
        for layer in self.layers:
            layer.k, layer.v = layer.k[:, :, n:], layer.v[:, :, n:]


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # RoPE puts position into attention itself, so it needs no embedding.
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos_emb == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying: the input embedding and output head share one matrix.
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Each block adds 2 outputs onto the residual stream; scale them down so
        # the stream's variance doesn't grow with depth (GPT-2 trick).
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        # Position embeddings aren't counted in the usual "model size" figure.
        n = sum(p.numel() for p in self.parameters())
        return n - (self.pos_emb.weight.numel() if self.pos_emb is not None else 0)

    def configure_optimizer(self, lr, weight_decay, betas, device_type):
        # Weight decay pulls weights towards 0 to fight overfitting. Apply it to
        # matrices (embeddings, linear layers) only: shrinking LayerNorm gains
        # or biases just fights the normalisation without regularising anything.
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]
        # fused=True runs the whole update as one GPU kernel instead of one per tensor.
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=device_type == "cuda")

    def forward(self, idx, targets=None, cache=None):
        B, T = idx.shape
        start = cache.pos if cache is not None else 0
        pos = torch.arange(start, start + T, device=idx.device)
        x = self.tok_emb(idx)
        rope = None
        if self.pos_emb is not None:
            assert start + T <= self.cfg.block_size, f"position {start + T} > block_size {self.cfg.block_size}"
            x = x + self.pos_emb(pos)
        else:
            # Computed on the fly, so any position works, even past block_size.
            rope = rope_cos_sin(pos, self.cfg.n_embd // self.cfg.n_head)
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, cache.layers[i] if cache is not None else None, rope)
        if cache is not None:
            cache.pos += T
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, use_cache=True):
        """
        temperature: divides the logits. <1 sharpens the distribution (safer,
                     more repetitive), >1 flattens it (more varied, more errors),
                     0 means greedy: always take the most likely token.
        top_k:       sample only from the k most likely tokens.
        top_p:       sample only from the smallest set of tokens whose
                     probabilities add up to p ("nucleus" sampling).
        """
        bs = self.cfg.block_size
        rope = self.pos_emb is None
        cache = None
        for _ in range(max_new_tokens):
            if not use_cache:
                logits, _ = self(idx[:, -bs:])  # recompute the whole window every step
            elif cache is None or (cache.length == bs and not rope):
                # (Re)fill the cache from the prompt. Learned absolute positions
                # can't slide: a cached key computed at position 200 would be
                # wrong at position 199. So when the window is full, restart from
                # the last half-window and keep going.
                keep = bs if cache is None else bs // 2
                cache = KVCache(len(self.blocks))
                logits, _ = self(idx[:, -keep:], cache=cache)
            else:
                if cache.length == bs:
                    # RoPE only encodes relative distance, so the window can
                    # simply slide: forget the oldest token, keep everything else.
                    cache.drop_oldest(1)
                logits, _ = self(idx[:, -1:], cache=cache)  # only the newest token

            logits = logits[:, -1, :].float()
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p is not None:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    # Drop a token if the tokens ranked above it already reach p.
                    # The top token always survives.
                    drop = probs.cumsum(dim=-1) - probs >= top_p
                    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
                next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
