# 08 · Candidate 3 · short convolutions with attention

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Require the dense report and the Q mixer. Implement C precisely per the specification. Hand-check the causal kernel orientation with a deterministic impulse and non-symmetric filter. Ensure only the previous three gated vectors enter the next step. Test reset, batch isolation, prefix length shorter than the kernel, boundaries at 3 and 4, and step vs full-forward parity. Use vectorised training convolution, and for each step avoid recomputing the whole prefix.

Build `CCCQ` repeated three times, using independent layers. Check that exactly layers 4, 8 and 12 use attention, no recurrent SSM state is present and the model has 10,108,160 parameters. At batch one the cache must have three compact KV histories and nine fixed local histories. Verify the context-dependent slope matches three Q mixers.

Run `python -m pBrain check --model conv_mqa`, then `python -m pBrain run --model conv_mqa --profile screen --seed 17 --device mps --resume` using the dense cohort’s actual backend. Start from fresh, seeded weights on a new run. Verify all data, schedule and order hashes against the dense control. Complete 375 updates, validation, raw scoring and both CPU thread sweeps. Save the report and receipt. Preserve the dense results. Measure any change to its code path with a regression test.

**Exit when** the training and CPU results include failures separated by tool and argument. Compare with MQA. Document whether reduced global attention changed measured latency and request success. Reserve causal claims about component value for controlled comparisons.
