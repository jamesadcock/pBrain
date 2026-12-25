# pBrain · Instructions for Codex

Use **pBrain** as the project and model family name in documentation, reports and exports. Use `pBrain` for the Python package and CLI. Keep the experiment IDs stable.

Work from the pBrain root containing `experiment.json`, `pBrain/` and `prompts/`. Respect repository instructions, existing project structure and unrelated changes. If the repository is empty, prefer plain Python with an importable `pBrain` package, `tests/`, ignored `data/` and `runs/`, `reports/` and `LAB.md`. Adapt names to existing conventions and document equivalents. Use an isolated environment. Do not send data anywhere or publish, launch cloud jobs, change OS limits, execute generated commands from the model, or access a real calendar or device.

## Modes

| Mode | Scope |
|---|---|
| `control` | Complete prompts 00–05. Finish with measured validation and CPU results for the dense control. |
| `screen` | Complete prompts 00–10 in order. This includes `control`. Resume verified work. |
| `confirm` | After screen, run 11 for repeated training, frozen selection and one final test pass. |
| `optimise` | After a reliable comparison, use 12, 13 and 14 independently to investigate size, training and native deployment. |
| `smoke` | Development only. Implement 00–04 and exercise tiny shapes and a real-shape step. Report 05 as pending. |

## Operating loop

1. Read this file, `experiment.json`, `spec/architecture.md`, `spec/protocol.md` and the applicable numbered file. Use `starter/DATA.md` for the task definition. Work through one numbered file at a time. The master prompt authorises implementation, tests and local runs through the selected mode. Make routine implementation decisions without waiting between stages.
2. Inspect `LAB.md` and the actual artefacts first. Verify prior completion against hashes, tests and exit criteria. Reuse valid work, re-run only invalidated stages and isolate any changed protocol under a new experiment ID. Never discard other people's changes. Use clean subprocesses for measurement.
3. Implement working code, tests and commands. Run them. A plan, stub, copied analytical estimates or illustrative output cannot complete a measured stage. When creating a new CLI, keep commands below stable. If a repository already has equivalent commands, supply a bridge or list the equivalents.
4. Record stage ID, exact commands, hardware, paths, outcomes, elapsed time, unresolved issues, mode and the next executable command in `LAB.md`. Include run IDs and links to concise reports. Mark implementation status and measurement status separately. Save training checkpoints independently of chat history. On context reset, reread the ledger and continue the first unmet gate. Use version control only as permitted by project instructions.
5. If a failure occurs, diagnose, fix and rerun the smallest relevant test first. On interruption resume from the last completed optimiser update. A missing Apple GPU in a Linux session is not a failed architecture. Continue independent CPU checks and label missing Mac evidence explicitly. Do not advance to the four candidate training runs until the dense control is validated on the intended hardware. If commands must run on the Mac, leave a single local resume command with an estimate from available measurements.
6. In screen mode run the dense implementation and its benchmark **before implementing the variants**. Then train and measure each candidate as soon as its tests pass. If an individual variant remains blocked after reasonable repair, finish independent work and surface the gap. Never silently swap architectures. Screen stops with a validation comparison. Confirm and deployment work are separate modes with higher compute costs.
7. At the end return the measured outcomes, uncertainties and the location of the comparison or control report. Make clear what has and has not run. Do not claim long-context accuracy from speed benchmarks or edge memory from Python RSS.

## CLI to create

The full implementation lives in `pBrain/`. The standalone starter archive contains only the specifications, prompts and starter utilities. Run these commands from the project root inside the environment.

```sh
python -m pBrain doctor
python -m pBrain prepare
python -m pBrain check --model dense
python -m pBrain run --model dense --profile screen --seed 17 --device mps --resume
python -m pBrain compare --profile screen
```

`run` should train, validate, save, then evaluate the actual trained checkpoint in fresh CPU benchmark processes, writing each stage's status. `--resume` starts a new run if none exists, resumes a compatible incomplete run, or verifies and skips completed parts. An explicit `--device cpu` is a separate training cohort. Add `suite` to queue missing runs after the five implementations exist. Provide `--dry-run` to display order, expected steps, data and destination. Quality uses free decoding. A performance-only job must never substitute for scoring. Store per-stage machine-readable receipts and expose the first failed stage on a nonzero exit.

## Return format for a pause or handoff

- Completed stage and evidence
- Actual commands, measured results and principal uncertainty
- Checkpoint and resume instructions
- Remaining stages or specific blocker

The default target is a five-row **screen**. A separate ordinary dense control plus the four proposed architectures are intentional. Do not drop the MQA comparison.
