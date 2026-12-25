# 05 · Train and benchmark the dense control first

Work from the pBrain project root. Read `RUNBOOK.md`, the experiment configuration, both specifications and the current lab ledger if present. Verify the prerequisite evidence. Implement and run this stage. Record evidence and the next command in `LAB.md`.

Execute the complete control screen on the 32 GB Mac. Check the preflight, data, model and training gates. Run the equivalents of

```sh
python -m pBrain check --model dense
python -m pBrain run --model dense --profile screen --seed 17 --device mps --resume
```

Use a separately identified CPU training cohort only if necessary. Monitor progress and retain checkpoints. Verify exactly 375 completed optimiser updates, 24,000 unique training rows, a finite learning curve and a final checkpoint that reloads cleanly. Cross-check exported CPU logits against a small saved example from the training device. Run real free generation on the 200 frozen validation requests, full validation loss, CPU timings and memory at all requested settings. Use the same commands the next four models will use.

Create `reports/control.md`. Include data and order hashes, seed, actual wall time, LR and loss history, measured weights/cache/RSS, accuracy with denominators, latency and speed by input length, and examples of successful and failed predictions. Show whether responses copy numbers correctly. If quality is poor, diagnose without consulting test. Do not require a particular validation score to keep a valid control. Distinguish a weak model from a pipeline failure.

**Exit when** there is a verified baseline receipt and report, the actual checkpoint has been evaluated and the training/benchmark interface is frozen. Re-running with `--resume` must skip verified work. In `control` mode finish here. In `screen` mode continue to 06.
