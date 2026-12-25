# 03 · Implement training, checkpointing and recovery

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Build the training part of `run` using the protocol. Implement deterministic batches, response-only loss, accumulation by exact target-token denominator, AdamW parameter groups, clipping, LR schedule, fixed-seed initialisation, validation without gradient updates, structured logs and safe restore. Avoid materialising needless logits for masked positions if parity is tested. Keep the implementation portable across CPU and MPS.

Use a tiny fixture to compare one large batch with accumulated gradients from uneven response lengths. Check a known LR sequence and exact counter totals. Force interruption after update 3 of an 8-update CPU job, then compare the resumed final weights, optimiser state, losses, order and scheduler to an uninterrupted job at a stated tolerance. Demonstrate changed data or experiment fingerprints cannot accidentally resume. Do not load checkpoints from untrusted sources.

Build the minimal greedy decode loop and call the starter scorer now. Stage 04 will formalise the evaluation harness. Before spending the training budget, take 16 unambiguous train examples covering the eight outputs and overfit them with a debug run. Target a major fall in response loss and at least 15/16 exact free-generated responses within a bounded run, initially 300 updates. Use a short dedicated schedule. If memorisation fails, inspect shift, special IDs, masking, scaling and decoding first. Record retries or any justified threshold change. Never mix debug weights into the screen.

Use the canonical dense shape for a disposable 20-update pilot, time after warm-up and estimate the 375-update training time, storage and memory pressure. Report a separate allowance for evaluation. Start the real run fresh. Do not call this estimate a benchmark of the other four architectures.

**Exit when** recovery and accumulation tests pass, dense memorisation is demonstrated, a real-shape forward/backward/optimiser step works on the selected training device and a safe microbatch is recorded.
