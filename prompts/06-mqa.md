# 06 · Candidate 1 · shared keys and values

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Require the dense control report. Generalise the attention implementation without changing existing dense behaviour. Select Q at every layer, with four query heads, a single 64-dimensional key/value head, shared RoPE conventions and a 1,152-wide GELU feed-forward layer. Keep an explicit small reference using repeated KV heads solely in tests. Compare against the compact path, including gradients, padded inputs, nonzero offsets, a new prompt after reset and variable-length prefixes.

Verify unique parameters match the dense control exactly. At length 128 use a logical FP32 KV cache of 0.75 MiB instead of 3 MiB. Assert the allocated KV tensor really has one head. Record if the selected attention operation creates a transient expanded tensor. Do not claim a fourfold reduction in total memory.

Run `python -m pBrain check --model mqa`, then `python -m pBrain run --model mqa --profile screen --seed 17 --device mps --resume` using the dense cohort’s actual backend. Start from fresh, seeded weights on a new run. Verify all data, schedule and order hashes against the dense control. Complete 375 updates, validation, raw scoring and both CPU thread sweeps. Save the report and receipt. Preserve the dense results. Measure any change to its code path with a regression test.

**Exit when** the report includes measured absolute and percentage deltas vs dense for exact accuracy, false calls, peak RSS and single-thread latency. State that the parameter-matched comparison also changes FFN width. Put the unchanged-width experiment in 12.
