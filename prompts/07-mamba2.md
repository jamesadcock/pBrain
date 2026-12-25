# 07 · Candidate 2 · portable Mamba-2

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Require the dense control report. Implement the S mixer and the twelve-S model in `spec/architecture.md`. Build a sequential PyTorch reference first and verify it on a tiny hand-computed case. Follow the specified [batch,heads,head_dim,state_dim] convention, update before reading, preserve the pre-convolution history and keep the common feed-forward block. Do not substitute a generic RNN, a different state-space layer or a CUDA-only dependency.

Implement the differentiable chunked path and direct single-token path. Validate output, final recurrent state, convolution history, input gradients and all trainable parameter gradients against the sequential oracle. Cover lengths 1, 3, 4, 31, 32, 33, 65 and 129, batch sizes 1 and 2, split prefill, reset and a loss depending on the last token that must backpropagate across chunk boundaries. Include a nonzero initial state and a late perturbation for causality. Exercise very small and large dt and check finite outputs. Use a small CPU float64 oracle if needed, then FP32 CPU and FP32 MPS. Record tolerances and maximum errors.

Verify 10,164,512 unique parameters and 869,376 bytes of logical FP32 live state at batch one at every tested context length. Ensure no prefix-sized K/V buffers are retained. Label the chunk length and backend. If blocked by an unsupported operation, replace it with equivalent native torch primitives and rerun parity. Avoid mixing sequential Python timing with optimised benchmark rows without an explicit caveat.

Run `python -m pBrain check --model mamba2`, then `python -m pBrain run --model mamba2 --profile screen --seed 17 --device mps --resume` using the dense cohort’s actual backend. Start from fresh, seeded weights on a new run. Verify all data, schedule and order hashes against the dense control. Complete 375 updates, validation, raw scoring and both CPU thread sweeps. Save the report and receipt. Preserve the dense results. Measure any change to its code path with a regression test.

**Exit when** the state sizes, causality, gradient and numerical checks pass and the report compares exact slot copying, sustained memory, prefill and step latency against both available attention controls. Report any gap between constant cache size and observed RSS.
