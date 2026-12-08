# How this project works, step by step

A study guide to the code in this repo. For each step: **what** we built, **how** it works, **why not** the obvious alternatives, and **why this** choice. Numbers come from [README.md](README.md).

**The big picture.** A language model does one thing: given some text, predict the next token. Generating text is just repeating that prediction, appending the token and predicting again. Everything below is either making that prediction better (the model), making training work (data, loop), or making generation good (sampling).

---

## Step 1: Dataset (TinyShakespeare)

**What.** About 1 MB of Shakespeare's plays: 0.5M tokens once tokenized. 90% for training, 10% held out for validation.

**How.** `prepare_data.py` downloads the text and writes the train and validation splits. Everything later is measured on the validation split, which the model never trains on.

**Why not something bigger (Wikipedia, OpenWebText)?** Those take days on one laptop GPU. The point here is to understand every part, so we need runs that finish in minutes.

**Why this.** It's small, uniform in style, and has clear structure (speaker names, line breaks), so you can *see* the model improve: from random characters, to word shapes, to play formatting.

## Step 2: Byte-level BPE tokenizer

**What.** A tokenizer that turns text into integers, from a vocabulary of 512 tokens. It averages 2.04 bytes per token.

**How.**
- Start from the 256 possible bytes, so any text can be encoded and nothing is ever "unknown".
- Repeatedly find the most frequent *adjacent pair* of tokens in the training text and merge it into a new token. Repeat until the vocabulary has 512 entries.
- Encoding replays the merges in the order they were learned; decoding maps tokens back to bytes.

**Why not characters?** Simplest, but each token carries little information, so the model needs longer contexts to see the same amount of text.

**Why not whole words?** The vocabulary explodes, and any unseen word can't be represented at all.

**Why not a pretrained tokenizer (GPT-2's 50K vocab)?** It's built for the whole internet. On 0.5M tokens of Shakespeare, a 50K-entry embedding table would be mostly untrained rows.

**Why this.** BPE sits between characters and words: common words become one token, rare words split into pieces, and bytes guarantee full coverage. GPT-2, GPT-4 and Llama all use byte-level BPE.

## Step 3: Data loader

**What.** Batches of random 256-token windows. The input is tokens [t..t+255] and the target is the same window shifted by one, tokens [t+1..t+256].

**How.** The token file is memory-mapped with `np.memmap`, so the OS loads only the pages it needs. Each window gives 256 training examples at once: at every position, predict the next token.

**Why not walk through the text in order?** Batches would be correlated (consecutive scenes), which makes the gradients biased.

**Why this.** Random windows are close to independent samples, and the shift-by-one trick makes every position a training example.

## Step 4: Bigram baseline

**What.** The simplest possible language model: predict the next token from only the current one, using a 512 × 512 lookup table.

**How.** It's trained with the same loop the transformer will use. Its validation loss (3.831) almost matches the exact best possible bigram, computed by counting pairs (3.813).

**Why bother?** Two reasons.
- **It's a floor:** the transformer must beat 3.81, or attention isn't doing anything.
- **It's a test of the training loop:** if gradient descent can't reach the known best answer for a lookup table, the bug is in the loop, not the model.

**Why this.** Always build the dumbest baseline first. It catches bugs and makes later numbers meaningful.

## Step 5: Self-attention and the transformer block

**What.** A GPT: token embeddings, then N blocks of (causal self-attention + MLP), each with a residual connection and LayerNorm, then a linear layer to vocabulary scores.

**How attention works.**
- Each token makes a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what do I pass on?").
- The score between two tokens is query · key / √d. The scores go through a softmax, and the output is the weighted average of the values.
- A **causal mask** sets the scores for future tokens to −∞, so position t can't peek at t+1. Without the mask, predicting the next token is trivial and the model learns nothing.
- **Multi-head** attention runs several smaller attentions in parallel, so different heads can track different relationships (the previous word, the current speaker, and so on).

**How a block works.**
- `x = x + attn(norm(x))`, then `x = x + mlp(norm(x))`.
- The residual "+" lets gradients flow straight through deep stacks.
- Normalising *before* each sub-layer ("pre-norm") keeps training stable.

**Why not an RNN or LSTM?** Those process tokens one at a time, so training can't be parallelised and long-range information fades. Attention connects every pair of positions directly, and all positions train in parallel.

**Why this.** It's the architecture behind every modern LLM. On this data: validation loss 3.098 vs. 3.831 for the bigram, perplexity ~46 → ~22, in 21 seconds of training.

`test_model.py` checks the properties that silently break transformers:
- The loss at initialisation is ln(512), meaning the untrained model is uniformly unsure.
- Changing a *future* token never changes an earlier output (causality).
- The fast fused attention gives the same result as the hand-written version.
- The model can overfit one batch, which shows it can learn at all.

## Step 6: Training loop

**What.** AdamW, learning-rate warm-up then cosine decay, gradient clipping, bf16 mixed precision, gradient accumulation, and saving the best checkpoint.

**How each piece works.**
- **AdamW** adapts the step size per parameter. Its "decoupled" weight decay shrinks weights directly instead of mixing the decay into the gradient.
- **Warm-up:** Adam's statistics are noisy for the first steps, so large early steps can wreck the model.
- **Cosine decay:** large steps explore early on; small steps settle into a minimum at the end.
- **Clipping** caps the gradient size, so one bad batch can't throw the model off.
- **bf16** computes in 16-bit with fp32's exponent range: about twice as fast, and no loss-scaling tricks needed (unlike fp16).
- **Best-checkpoint saving** keeps the weights from the step with the lowest *validation* loss.

**What we found.**
- **Dropout only helps models that overfit.** It hurt the small model (3.37 vs. 3.05).
- **The setup is data-limited.** The 10.8M model peaks at step 1250 (3.003), then memorises: by step 3000, train loss is 1.38 vs. validation 3.25. 12.7x the parameters bought only 0.05 nats. The Chinchilla rule of thumb (~20 tokens per parameter) says a 10M model wants ~200M tokens, and we have 0.5M.

**Why not a plain fixed learning rate?** It was measurably worse (3.098 vs. 3.052 at the same size).

**Why this.** It's the standard recipe used for GPT-style training, and each piece fixes a specific failure mode.

## Step 7: Sampling and KV-cache

**What.** Text generation with temperature, top-k and top-p (nucleus) sampling, plus a KV-cache.

**How sampling works.**
- **Temperature** divides the scores before the softmax: below 1 is sharper and safer, above 1 is flatter and more random.
- **Top-k** keeps only the k most likely tokens.
- **Top-p** keeps the smallest set of tokens whose probability adds up to p.
- Both remove the unlikely tail where misspellings come from. At T = 0 (always the top token) the text loops; at T = 1.5 it produces non-words like "perpeteitutiful".

**How the KV-cache works.** When generating token t+1, the keys and values of tokens 1..t haven't changed, so we store them instead of recomputing. Each new step then processes only one token.

**What we found.** The cache made the tiny model *slower* on GPU (0.7x) but 5.6x faster on CPU and 5.3x faster for a 152M model on GPU. A forward pass of the 10.8M model takes ~2.2 ms whether it covers 1 token or 256: the GPU is waiting on kernel launches and Python, not on arithmetic. The cache saves arithmetic, so it only helps when arithmetic is the bottleneck.

**Why this.** Sampling settings are how every chat model trades accuracy against variety, and the KV-cache is why LLM serving is practical.

## Step 8: Modern upgrades and ablations

**What.** We swapped GPT-2 parts for Llama parts one at a time and measured each change. The baseline was run with 3 seeds to measure noise: std 0.005.

| Change | What it does | Result |
|---|---|---|
| **RoPE** (rotary position embedding) | Rotates queries and keys by an angle proportional to position, so the attention score depends only on the *distance* between tokens | **−0.083**, about 16x the noise: the big win |
| **RMSNorm** | LayerNorm without the mean subtraction and bias: cheaper | −0.070 total, +0.013 vs. RoPE alone. It's meant to be cheaper, not better |
| **SwiGLU** | A gated MLP: `silu(xW1) * (xW3)`, then W2 | Learns faster, but peaks earlier and 0.035 worse here, because more capacity means faster memorising on tiny data |
| **GQA** (grouped-query attention) | Several query heads share one key/value head | KV-cache 3x smaller, 11% fewer parameters, +0.010 loss (about noise). It's an inference-memory saving |

**Why ablate one change at a time?** If all four changes are added at once, the gains can't be attributed. Measuring seed noise first tells you which differences are real (RoPE) and which are noise (GQA).

**Why RoPE wins here.** Shakespeare's patterns are *relative* ("newline, NAME, colon"). Learned absolute positions make the model learn the same pattern separately at each of 256 positions; RoPE builds relative distance into the attention score itself.

---

## What to remember

1. Build a baseline you can compute exactly (the count bigram) before building anything complicated.
2. Test the invariants (causality, initial loss, cache = recompute). Bugs in ML code usually train fine and just give worse numbers.
3. Measure noise before claiming a win.
4. Small data means overfitting dominates: more parameters don't help without more tokens.
