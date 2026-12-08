"""
Sanity checks for model.py. Each one catches a classic transformer bug
before it silently wastes a training run. The core checks run on both the
GPT-2 configuration and the Llama-style one.

    python test_model.py
"""
import math

import torch

from model import GPT, GPTConfig, KVCache, apply_rope, rope_cos_sin

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
GPT2 = GPTConfig()
LLAMA = GPTConfig(pos_emb="rope", norm="rmsnorm", mlp="swiglu", n_kv_head=2)
V, T = GPT2.vocab_size, GPT2.block_size


def test_initial_loss_is_uniform(cfg):
    # A freshly initialised model should be "maximally unsure": loss ~ ln(V).
    # Much higher means the init is overconfident.
    model = GPT(cfg).to(device)
    x = torch.randint(0, V, (8, T), device=device)
    # Targets must be independent of inputs: with weight tying an untrained
    # model already favours "repeat the input token", so targets=x scores low.
    y = torch.randint(0, V, (8, T), device=device)
    _, loss = model(x, y)
    assert abs(loss.item() - math.log(V)) < 0.1, loss.item()
    print(f"ok  initial loss {loss.item():.3f} ~ ln({V}) = {math.log(V):.3f}")


def test_causal_no_peeking_at_future(cfg):
    # Changing token t must not change any prediction at positions < t.
    # If it does, the model is cheating by reading the answer during training.
    model = GPT(cfg).to(device).eval()
    x = torch.randint(0, V, (1, T), device=device)
    x2 = x.clone()
    t = T // 2
    x2[0, t] = (x[0, t] + 1) % V
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    assert torch.allclose(a[:, :t], b[:, :t], atol=1e-5), "future token leaked into the past"
    assert not torch.allclose(a[:, t:], b[:, t:]), "changed token had no effect at all"
    print(f"ok  causal: editing token {t} leaves positions 0..{t - 1} unchanged")


def test_flash_matches_manual_attention(cfg):
    # The fused kernel and our explicit softmax(QK^T/sqrt(d))V must agree.
    manual = GPT(GPTConfig(**{**cfg.__dict__, "use_flash": False})).to(device).eval()
    flash = GPT(GPTConfig(**{**cfg.__dict__, "use_flash": True})).to(device).eval()
    flash.load_state_dict(manual.state_dict())
    x = torch.randint(0, V, (4, T), device=device)
    with torch.no_grad():
        diff = (manual(x)[0] - flash(x)[0]).abs().max().item()
    assert diff < 1e-4, diff
    print(f"ok  flash attention == manual attention (max diff {diff:.1e})")


def test_can_overfit_one_batch(cfg):
    # A model that can't memorise a single batch has a bug in the forward
    # pass, the loss or the optimiser. Loss should head towards 0.
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, V, (4, 32), device=device)
    y = torch.randint(0, V, (4, 32), device=device)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, loss.item()
    print(f"ok  overfit one batch: loss {loss.item():.4f} after 300 steps")


def test_kv_cache_matches_full_recompute(cfg):
    # Feeding tokens one at a time through the cache must give the same logits
    # as one full forward pass. Checked for both attention implementations.
    for use_flash in (False, True):
        model = GPT(GPTConfig(**{**cfg.__dict__, "use_flash": use_flash})).to(device).eval()
        x = torch.randint(0, V, (2, T), device=device)
        with torch.no_grad():
            full, _ = model(x)
            cache = KVCache(cfg.n_layer)
            prefill, _ = model(x[:, :16], cache=cache)
            steps = [model(x[:, t:t + 1], cache=cache)[0] for t in range(16, T)]
        incremental = torch.cat([prefill] + steps, dim=1)
        diff = (full - incremental).abs().max().item()
        assert diff < 1e-4, diff
        print(f"ok  KV-cache logits == full recompute (flash={use_flash}, max diff {diff:.1e})")


def test_cached_generation_is_identical(cfg):
    # Greedy decoding is deterministic, so with and without the cache must
    # produce exactly the same tokens (within one context window).
    model = GPT(cfg).to(device).eval()
    prompt = torch.randint(0, V, (1, 8), device=device)
    a = model.generate(prompt, T - 8, temperature=0, use_cache=False)
    b = model.generate(prompt, T - 8, temperature=0, use_cache=True)
    assert torch.equal(a, b)
    print(f"ok  greedy generation: {T - 8} tokens identical with and without cache")


def test_top_k_and_top_p_restrict_choices(cfg):
    # With top_k=1 or a tiny top_p, only the single most likely token survives,
    # so sampling must reduce to greedy decoding.
    model = GPT(cfg).to(device).eval()
    prompt = torch.randint(0, V, (1, 8), device=device)
    greedy = model.generate(prompt, 20, temperature=0)
    assert torch.equal(model.generate(prompt, 20, temperature=1.0, top_k=1), greedy)
    assert torch.equal(model.generate(prompt, 20, temperature=1.0, top_p=1e-6), greedy)
    print("ok  top_k=1 and top_p~0 both reduce to greedy decoding")


# --- checks specific to the Llama-style components ---

def test_rope_depends_only_on_relative_position():
    # Shifting both the query and key positions by the same amount must leave
    # their dot product unchanged. This is the whole point of RoPE.
    hd = 32
    q, k = torch.randn(hd), torch.randn(hd)

    def score(m, n):
        cos, sin = rope_cos_sin(torch.tensor([m, n]), hd)
        qr = apply_rope(q[None], cos[:1], sin[:1])
        kr = apply_rope(k[None], cos[1:], sin[1:])
        return (qr * kr).sum().item()

    base, shifted, other = score(10, 3), score(1010, 1003), score(10, 5)
    assert abs(base - shifted) < 1e-3, (base, shifted)
    assert abs(base - other) > 1e-3
    print(f"ok  RoPE: score(10,3) = score(1010,1003) = {base:.4f}, score(10,5) = {other:.4f}")


def sliding_cache_vs_recompute(cfg):
    """Max logit difference between a sliding RoPE cache and recomputing the
    last block_size tokens from scratch, over 2*block_size tokens."""
    model = GPT(cfg).to(device).eval()
    x = torch.randint(0, V, (1, 3 * T), device=device)
    with torch.no_grad():
        cache = KVCache(cfg.n_layer)
        model(x[:, :T], cache=cache)
        worst = 0.0
        for t in range(T, 3 * T):
            cache.drop_oldest(1)
            cached = model(x[:, t:t + 1], cache=cache)[0][:, -1]
            fresh = model(x[:, t - T + 1:t + 1])[0][:, -1]
            worst = max(worst, (cached - fresh).abs().max().item())
    return worst


def test_rope_cache_slides_past_block_size():
    # With learned positions the cache must restart when the window is full.
    # With RoPE it can slide one token at a time. In a 1-layer model a key
    # depends only on its own token and position, so sliding matches a fresh
    # recompute exactly. With more layers, a cached key in layer >= 1 was built
    # from a hidden state that saw tokens which have since left the window, so
    # sliding legitimately keeps information a fresh recompute has lost.
    one = sliding_cache_vs_recompute(GPTConfig(**{**LLAMA.__dict__, "n_layer": 1}))
    assert one < 1e-3, one
    deep = sliding_cache_vs_recompute(LLAMA)
    print(f"ok  RoPE sliding cache, 1 layer: == recompute 2x past block_size (max diff {one:.1e}); "
          f"{LLAMA.n_layer} layers: differs by {deep:.2f} (expected: deep keys remember dropped tokens)")


def test_swiglu_keeps_parameter_count():
    gelu = GPT(GPTConfig(mlp="gelu")).num_params()
    swiglu = GPT(GPTConfig(mlp="swiglu")).num_params()
    assert abs(gelu - swiglu) / gelu < 0.02, (gelu, swiglu)
    print(f"ok  SwiGLU params {swiglu:,} ~ GELU params {gelu:,}")


def test_gqa_shrinks_kv_cache():
    full = GPT(GPTConfig()).to(device).eval()
    gqa = GPT(GPTConfig(n_kv_head=1)).to(device).eval()
    x = torch.randint(0, V, (1, T), device=device)
    sizes = []
    for model in (full, gqa):
        cache = KVCache(model.cfg.n_layer)
        with torch.no_grad():
            model(x, cache=cache)
        sizes.append(sum(l.k.numel() + l.v.numel() for l in cache.layers))
    assert sizes[1] * GPT2.n_head == sizes[0], sizes
    print(f"ok  GQA (1 kv head): KV-cache {sizes[1]:,} values vs {sizes[0]:,} for {GPT2.n_head} heads")


if __name__ == "__main__":
    for name, cfg in [("GPT-2", GPT2), ("Llama-style", LLAMA)]:
        print(f"--- {name}: {GPT(cfg).num_params():,} parameters, device {device}")
        test_initial_loss_is_uniform(cfg)
        test_causal_no_peeking_at_future(cfg)
        test_flash_matches_manual_attention(cfg)
        test_can_overfit_one_batch(cfg)
        test_kv_cache_matches_full_recompute(cfg)
        test_cached_generation_is_identical(cfg)
        test_top_k_and_top_p_restrict_choices(cfg)
    print("--- Llama components")
    test_rope_depends_only_on_relative_position()
    test_rope_cache_slides_past_block_size()
    test_swiglu_keeps_parameter_count()
    test_gqa_shrinks_kv_cache()
    print("\nall checks passed")
