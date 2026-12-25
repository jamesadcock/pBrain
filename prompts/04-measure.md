# 04 · Build a benchmark that separates inference from training

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Implement frozen greedy evaluation, the benchmark subprocesses and report writer exactly as specified in `spec/protocol.md`. Complete the `run` pipeline. Pre-generate and hash the fixed token inputs and forced continuations once for all variants. Use a checksum or explicit logit comparison to ensure the measured path performs real work. Keep device and dtype explicit at every boundary. Measurements must be from local hardware.

Reuse `starter/score.py` or compare to it with contract tests. Feed a perfect predictor and verify 100% exact and zero false calls on the validation subset. Then introduce a wrong number, missing field, string instead of integer, extra key, duplicate key, premature termination, malformed JSON, refusal on a valid call and a valid call on an unsupported input. Confirm each metric responds correctly. Ensure a missing ID fails evaluation. This is a scorer test, never a model result.

Use known fake timings only in isolated unit tests for medians, p95, TTFT and the 32-step denominator. Test RSS unit conversion, cached byte counts at distinct prefix lengths, no state leakage between prompts and correct cold/warm separation. On the actual CPU smoke a short real timing job from a saved debug checkpoint and confirm decode never processes the entire prefix again. Keep long-context stress input separate from accuracy.

**Exit when** a small run writes raw machine-readable predictions, per-trial timings, parameter and memory figures, a human-readable report, run fingerprints and pass/fail status. No fixture result may enter the measured report. Use a stable schema for every candidate.
