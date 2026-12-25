# 11 · Repeat independently and evaluate the frozen models

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Enter this stage only for confirmation mode. Read the five-row validation report. Verify all comparison inputs and fix any defects, recording a new screen version if needed. Freeze the selection policy, exact configurations, evaluation code and training schedule before confirmation. Save a trial manifest with the 15 model/seed combinations, projected storage and estimated wall time based on actual pilot runs. Use serial jobs and rotate order between seeds.

Implement and exercise `python -m pBrain suite --profile confirm --device mps --resume` on the shared training backend. Start from scratch for 17, 29 and 43. Each run is three complete passes and 1,125 updates. Save stage-level receipts. Keep seed-level validation predictions, CPU latency and memory with actual failure traces. Verify the same ordered IDs across candidates for a given seed. Report mean, sample standard deviation and paired differences. If the validation choice is unstable across seeds, say so.

Choose the candidate from validation only. Write a frozen selection receipt with hashes of the final checkpoints, tokenisation, configuration, score rules and test data manifest. Implement a separate `final-eval` command that verifies the freeze, loads every completed confirmation checkpoint and scores the same 1,000 unseen requests once each. Keep per-ID outputs and timings so reports can be rebuilt without regenerating. Test duplicate-invocation protection with disposable fake splits before opening test. If a run is interrupted, continue unscored IDs with the same frozen settings. Record gaps instead of silently substituting checkpoints.

Produce `reports/confirmed.md` and a machine-readable table with validation and final test clearly separated. Inspect exact-match failures, numbers, unsupported requests and systematic overfitting. Never tune against the released test set. Later development uses validation and needs a fresh independent holdout for final claims.

**Exit when** the repeat evidence, frozen choice and final results are reproducible. State what can be inferred from the synthetic benchmark and what still needs independent human commands or target-device measurements.
