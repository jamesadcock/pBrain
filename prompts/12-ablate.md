# 12 · Find out which design choices earn their cost

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Use validation only and a new versioned experiment directory. Keep all five primary runs unchanged. Choose the smallest experiment that answers the most consequential uncertainty in the comparison. List the remaining experiments by expected value. Begin with the first pair if MQA is a serious candidate.

1. Compare A against Q with identical FFN width 960. Reuse the compatible A row. Q is now smaller. Contrast with budget-matched Q to separate head sharing from extra feed-forward parameters.
2. Replace just the S mixers in the triple hybrid with C at the same FFN width. Also try state sizes 16 and 64 one at a time. Report cache size, exact arguments and real CPU latency.
3. For the best attention-bearing models, add a 256-token sliding window. Verify rotated positions advance after eviction and the ring has bounded storage at 8,192 tokens. Include matched full-history controls. Short commands alone cannot establish long-context quality. Create a separate deterministic retrieval task with distractors, varied distance, clean splits and its own learning budget before making a retention claim.
4. Try true cross-layer sharing, for example reusing one four-layer group three times. Share weights only, preserve separate states for each occurrence. Measure changes in unique weights, peak memory and latency. Keep this distinct from reducing executed depth.

Use the lowest-cost screen first, then repeat only promising changes on the same confirm seeds. Never mix budget-matched and changed-budget results without a clear label. Return a short table with one hypothesis per row, change made, measured gain, cost, uncertainty and keep/drop decision. Attribute effects only when the designed comparison supports it.
