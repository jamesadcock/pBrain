# 01 · Freeze the command task and tokenizer

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Read `starter/DATA.md`. Run the supplied generator from the project root. Keep it immutable and reuse its schema rather than designing an easier task.

```sh
python3 starter/make_data.py --out data/commands-v1
```

Implement `prepare`, a reusable loader, the shared tokenizer, canonical target formatting, label masking, deterministic sample order and validation ID selection per protocol. No external corpus is required. Retain the same tool and argument contract for every architecture. Derive the scoring references from exactly those IDs. Make `prepare` safe to repeat. It must detect a changed manifest, tokenizer or data split.

Write tests that reconstruct a complete target from supervised labels, check SEP predicts the first target token, verify EOS is scored once, alter ignored logits without changing the loss, and prove that inference receives no answer. Test numeric and punctuation round trips, Unicode fallback, row independence, held-out families, deterministic tokenisation, consistent ID ordering and the absence of silent truncation. Track PAD and reserved vocabulary behaviour. Report lengths and masked label counts for train and validation. Inspect at least one command, one clarification and one unsupported case by hand from train. Keep test sealed beyond integrity verification.

**Exit when** the dataset report contains the three hashes, 24,000/1,000/1,000 split sizes, tokenizer identity, usable vocabulary, examples, length and label statistics, and the exact validation cohort. The same seed must reproduce all training order hashes without relying on the model RNG.
