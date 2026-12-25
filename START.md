# pBrain · Master prompt for Codex

Build pBrain, a local experiment for a useful, low-RAM, low-CPU language model on this 32 GB Apple Silicon MacBook. Work from the pBrain project root. The default mode is `screen` unless I specify another mode. Follow the operating loop in `RUNBOOK.md`. Read the project instructions, current `LAB.md` if present, `experiment.json` and the two specifications under `spec/`. Treat the supplied budget calculations as expectations to verify, never as measured results.

Begin by implementing, training from scratch and benchmarking a conventional dense Transformer with full multi-head attention. Complete numbered prompts 00 through 05 in order. Show that it learns, resumes and produces correct cached logits. Write the dense control report from the trained checkpoint before implementing experimental mixers.

In screen mode continue through 06, 07, 08, 09 and 10. Train and benchmark each of the four candidates against the control. Use the included offline command generator and strict scorer. Keep the frozen splits, tokenizer, initialisation policy, supervised token counts, ordering, backend and benchmark work comparable. Use MPS for training if verified, then fresh CPU processes for deployment measurements. Protect the held-out test set. No cloud training, published changes or real tool calls. Keep all experiments local.

Implement each stage, run its checks, save its evidence and update the ledger with a resume command. Use reasonable defaults and continue through the selected mode without waiting for routine reviews. Make changes to the project itself. A plan alone is insufficient. If interrupted, validate existing evidence and pick up at the first outstanding step. If a hardware capability is unavailable, distinguish unmeasured work from failed tests and finish what can be verified safely.

In screen mode finish with `reports/control.md`, `reports/screen.md` and `reports/screen.csv`. Explain which model is most useful at the measured memory and CPU cost, the evidence for it, and any unresolved gaps. Estimate confirmation time using real local timings. Leave confirmation, new experiments and native deployment for later modes.
