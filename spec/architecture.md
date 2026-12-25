# What to build

All five models are causal, decoder-only language models trained from scratch. The experiment changes the token mixer under a common parameter budget. The numbers below are calculations, not benchmarks. `experiment.json` is the machine-readable design. Run `python3 starter/budget.py --json` for exact expectations.

## The comparison

| Order | ID | One group, repeated 3 times | Trainable parameters | Question |
|---|---|---|---:|---|
| 0 | `dense` | A A A A | 10,098,944 | How well does an ordinary full-attention Transformer work? |
| 1 | `mqa` | Q Q Q Q | 10,098,944 | What if a single KV head serves four queries and we spend the saved parameters on the MLP? |
| 2 | `mamba2` | S S S S | 10,164,512 | Can an entirely recurrent mixer stack handle exact arguments? |
| 3 | `conv_mqa` | C C C Q | 10,108,160 | Are local operations plus three attention layers sufficient? |
| 4 | `hybrid` | C S C Q | 10,121,480 | Does replacing the middle convolution of each group with recurrence help? |

Each occurrence has independent weights and cache. Only the vocabulary embedding and output head share weights. A group is a description of layer order. Do not loop the same module instance. The two hybrids interleave layers. They differ from Falcon-H1's within-layer parallelism.

The shared scaffold makes S a **Mamba-2 mixer plus a common feed-forward sublayer**, an explicit adaptation of the original standalone Mamba stack. The C block is inspired by gated short convolutions. Neither variant claims checkpoint compatibility. Do not add a hidden attention path to S or C.

## One common block

Use 12 pre-normalised residual blocks, width D=256, RMSNorm with learned scale and epsilon 1e-5, no dropout, no learned positional table. Every mixer preserves [batch, time, D]. Compute norms in FP32. Pseudocode for a full sequence follows.

```python
x = embedding(ids)
for block in blocks:
    x = x + block.mixer(block.norm1(x))
    x = x + block.down(gelu(block.up(block.norm2(x))))
logits = linear(final_norm(x), embedding.weight)
```

Use ordinary GELU, no approximations in the reference. Linear layers are bias-free. Only S has a convolution bias and a learned step-size bias. Each block contains two D-length norm scales. The final norm adds D. The embedding has 4096 × D weights. Count tied tensors once, including reserved vocabulary rows. Initialise embeddings and projection weights with normal std 0.02, residual output projections and FFN down-projections with 0.02/sqrt(24), norm weights to one, biases to zero except where specified. Initialise depthwise filters with bounded fan-in scaling, recording the convention. Initialise the tied table once. No layer sharing, distillation, quantisation or sliding window in the primary screen.

### A and Q · dense attention

Use four query heads of width 64. A has four K and four V heads. Q has one K and one V head shared across queries. Apply RoPE to all 64 Q/K coordinates with base 10,000, position beginning at zero. Use scaled dot products, scale 1/sqrt(64), causal masking and a D-wide output projection. The FFN hidden width is 960 for A and 1,152 for Q. The two projections of the larger Q feed-forward layer exactly replace 98,304 saved KV parameters per layer. The main comparison measures how to spend a fixed budget. To isolate KV sharing, the later ablation keeps Q at 960.

Build a safe explicit reference. For incremental queries at offset p, key j is visible to query i iff j <= p+i. A naive top-left triangular mask on a single cached query is wrong. Store compact, already rotated keys and values with KV-head count only. Share them via broadcast or equivalent grouped operation. For benchmark decoding, preallocate a cache once and write by offset. Report both used and reserved bytes. Avoid concatenating or rotating all previous keys at each step. Test record boundaries and full vs cached positions.

### C · gated depthwise convolution

For normalised input u, split a bias-free projection D → 3D into a,b,v. Compute `r = silu(a) * v`. Apply one causal depthwise 1D convolution of width 4, groups D and no bias to r, left padding by three. Return `Wout(silu(b) * conv(r))`. Cache the last three r vectors for streaming. No future padding, batch mixing or prior request state. FFN width 960. Mixer has 4D² + 4D weights.

### S · portable Mamba-2 mixer

Use one group, inner width I=512, head dimension P=64, H=8 heads, state N=32. Use the following explicit convention, including the order of gating. FFN width 672.

1. One projection D → 1,096 gives z[512], x[512], B[32], C[32], raw_dt[8]. Apply causal depthwise width-4 convolution with bias to the concatenated raw x,B,C channels only, then SiLU and split. Keep the last three **pre-convolution** xBC vectors. z and raw_dt bypass this convolution.
2. Per head use `A = -exp(A_log)`, `dt = softplus(raw_dt + dt_bias)` and skip scale `Dskip`. Initialise exp(A_log) uniformly in [1,16], dt_bias via inverse softplus of a log-uniform value in [0.001,0.1], Dskip to one. Use separate learned vectors of length H for these three parameters and no weight decay on them. Keep recurrence and exponentials in FP32.
3. Maintain a zero-initialised state [batch,H,P,N] per layer. For each position and head, B and C are shared over the heads. Compute the update then read the **updated** state.

```python
# One head of one example. x is length P, B and C are length N.
state = exp(A * dt) * state + dt * outer(x, B)
y = state @ C + Dskip * x
```

4. Flatten heads. Multiply by SiLU(z), then apply one learned RMSNorm over all I channels and an I → D projection. For training return differentiable state. For independent prompts start fresh. Do not rely on CUDA, Triton or a vendor-specific fused kernel.

**Fast path.** Verify a sequential FP32 oracle first. For training and prompt prefill, vectorise chunks of 32 steps. Inside a chunk let `l[t] = dt[t] * A`. A write at j contributes to t ≥ j with decay `exp(sum(l[j+1:t+1]))` and the chunk's initial state with `exp(sum(l[0:t+1]))`. Multiply the causal decay matrix elementwise by the C–B dot products, apply to dt-scaled x, and add the initial-state read and skip term. Compute the outgoing state from decayed writes plus decayed incoming state. Use stable masked segment sums per chunk. Ensure diagonal decay one and future contribution zero. Carry gradients across chunks. Do not divide by tiny products, detach the carry, materialise global T² matrices, or exponentiate large masked positive entries. Handle a short final chunk without spurious state advancement. Single-token decode uses the direct recurrence.

## Counting memory

The reference assumes FP32 live caches, batch one and L consumed tokens. A uses 2DL values, Q uses 2×64L, C uses 3D, S uses I×N + 3×(I+2N). Multiply by four bytes. A runtime may reserve extra slots. Describe that difference and include logical and allocated bytes separately. Weights, temporary activations, the output tensor, gradients, optimiser buffers, framework and process memory are separate quantities.

Use `starter/budget.py` as an independent test oracle. If counts differ, print them by tensor and fix or document a versioned change before comparing. No dummy weights. Matching parameter counts does not equalise compute, optimiser sensitivity, wall time or operator maturity.
