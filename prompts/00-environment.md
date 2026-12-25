# 00 · Prepare a reproducible Mac workspace

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Inspect the checkout and choose the least disruptive layout. Start the ledger with the experiment question, selected mode, five model IDs, planned stage order and the provisional validation selection rule in the protocol. Record the quality, latency and memory you want to measure. Use the 10M budget for research. Reserve the smaller deployment targets for a subsequent export and runtime experiment.

Create a minimal locked environment, local setup instructions, small test suite, output exclusions and `doctor`. Report MPS build and availability separately and test a tiny tensor forward, backward, optimiser update and synchronisation. Detect x86 translation. Never log device identifiers or credentials. Use the official PyTorch and Apple links in `spec/references.md` if compatibility is uncertain.

Run from the checkout root

```sh
python3 -B -m unittest discover -s starter
python3 starter/budget.py
```

Build a typed configuration reader. Reject duplicate IDs, unknown mixer symbols, wrong depths, invalid division into heads, bad global batch divisibility, overlapping output paths and non-finite or negative optimiser settings. Use a simple model registry that initially exposes only `dense` as pending implementation. Keep missing variants explicit. Do not implement their operators in this stage.

**Exit when** a clean shell can recreate the environment, the offline pack tests pass, the saved doctor JSON describes the actual machine and the config/budget tests agree. Record the exact activation and test commands.
