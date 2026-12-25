# 02 · Build only the standard dense Transformer

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Implement the `dense` model in `spec/architecture.md` from scratch using PyTorch. Full attention has four query, four key and four value heads. Do not begin with MQA, a pre-trained checkpoint, a hybrid block or an external model wrapper. Provide a tiny debug configuration separately from the fixed 10M model. Keep the interfaces simple enough to reuse across mixers.

Expose three operations. Full training returns all position logits. Prefill consumes a prefix and returns final logits and populated per-layer state. Decode consumes one new token and returns the subsequent logits with updated state. Include an explicit reset, bounded allocation and cache-byte inspector. Keep state per request. A scalar absolute offset suffices for equal-length prefixes. Advance exactly once per token across all layers.

Test an explicit causal attention reference against the selected implementation. Check no future-token leakage, tied embedding identity and optimiser de-duplication, dynamic lengths including one, independent batch members, cache overflow and reset, prefix then step vs full forward, and different prefill split points. Compare real logits with dropout disabled. Aim for CPU FP32 atol=1e-5, rtol=1e-4. Report maximum error and investigate material mismatches. Use a separately declared MPS tolerance. Ensure the prefill path projects just the last position if loss is not required.

**Exit when** the canonical model has exactly 10,098,944 unique parameters, its 128-token logical FP32 KV cache is 3 MiB at batch one, gradients are finite and nonzero, and all CPU parity and causal tests pass. Save the device smoke result. No other mixer may be needed to import or run this model.
