# 09 · Candidate 4 · add recurrence to the convolution stack

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Require the dense report and validated Q, C and S mixers. Build `CSCQ` repeated three times. Starting from the third candidate's schedule, replace **only** layers 2, 6 and 10 with the S block and its budgeted FFN. Keep the three Q layers in place. Reuse implementations. Ensure the per-layer cache is typed, serialisable where required, independently initialised and reset. Check no convolution buffers or states alias another layer.

Verify 10,121,480 unique parameters. Compare full, split prefill and token-by-token logits with tests at 31/32/33 and 127/128/129. Compute and then measure the separate Q, S and C cache contributions. Confirm only the three Q histories grow with sequence length. Test mixed-state reset after a long prompt and a fresh short request.

Run `python -m pBrain check --model hybrid`, then `python -m pBrain run --model hybrid --profile screen --seed 17 --device mps --resume` using the dense cohort’s actual backend. Start from fresh, seeded weights on a new run. Verify all data, schedule and order hashes against the dense control. Complete 375 updates, validation, raw scoring and both CPU thread sweeps. Save the report and receipt. Preserve the dense results. Measure any change to its code path with a regression test.

**Exit when** the report contains a paired comparison with `conv_mqa`. Use identical validation IDs to show commands gained and lost, conditional argument errors, changes in first-token latency, measured cache bytes and end-to-end CPU time. State the FFN adjustment as a confound. Do not declare the hybrid the winner by design.
