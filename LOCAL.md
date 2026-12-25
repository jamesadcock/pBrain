# pBrain local experiments

For the existing project, run `cd ~/src/pBrain` and `source .venv/bin/activate`. To verify the saved results, use the comparison commands below.

## Fresh setup

Run from the project root in native arm64 Python 3.12.16. Use a shell with Metal access. No model download, remote dataset or external tool is used.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -B -m unittest discover -s starter
python starter/budget.py
python -m pBrain doctor
python -m pBrain prepare
```

On a fresh copy continue with the checks and control run in the same shell. On the measured workspace skip directly to the suite commands below. Earlier debug checkpoints are kept with their original control source identity.

```sh
python -m pytest tests -q
python -m pBrain check --model dense
python -m pBrain memorise
python -m pBrain pilot --device mps
python -m pBrain smoke
python -m pBrain run --model dense --profile screen --seed 17 --device mps --dry-run
python -m pBrain run --model dense --profile screen --seed 17 --device mps --resume
```

The run command resumes a compatible local checkpoint or verifies completed stage digests. Keep the source, lock and frozen inputs together. Use only trusted local run files. For safe interruption use Ctrl-C once and allow the update and checkpoint to finish. If pressure rises, check the machine before resuming with `--microbatch 4` (or 2 or 1). The global batch remains 64. Keep the machine awake and free of other compute jobs. Keep MPS fallback disabled.

A separate CPU cohort would use `--device cpu` for pilot, run and compare in a separate project copy. The command data, tokenizer, fixed input IDs, order, batches and label counts live under `data/commands-v1`. During screening the test split stays sealed. Only integrity checks read its bytes.

For an independent check of the measured predictions use

```sh
python starter/score.py data/commands-v1/screen.jsonl runs/dense-screen-17-mps/predictions.jsonl
```

The final training checkpoint includes AdamW, RNG and scheduler state. The separate model-only file contains a state dictionary for `pBrain.model.Dense()`. The first 815 vocabulary entries are usable, including PAD, BOS, SEP and EOS at 0–3. The embedding has 4,096 rows. Loss and generation exclude reserved IDs. Load the tokenizer from the frozen directory. Never execute a generated command.

## Screen extension

From the project root, verify all receipts and resume missing stages in sequence.

```sh
source .venv/bin/activate
python -m pBrain suite --profile screen --device mps --resume --dry-run
python -m pBrain suite --profile screen --device mps --resume
python -m pBrain compare --profile screen
```

The suite includes a second fixed-work CPU pass rotating the model order at each setting. Compare uses the primary measurements and reports variation versus that pass. Running compare alone never launches training. Both commands check the stored evidence before reporting results. In the source-only archive the checkpoints, environment, generated data and reports are excluded. Recreate them from the top of this guide.

Use the same venv and working directory. The dense-only instructions above describe the original control stage. With the extension, compare requires the five complete runs. The source for the original control is preserved locally in `runs/control-source`. The mixed model uses `pBrain.stack.build(name)`, reading the exact layer order from `experiment.json`. A Q block broadcasts one KV head into four zero-stride views, S uses a differentiable 32-step chunk scan, and C and S share a vectorised four-tap depthwise filter. Every block owns separate weights and request state.

Each candidate follows the same commands, replacing `mqa` with its ID.

```sh
python -m pBrain check --model mqa
python -m pBrain run --model mqa --profile screen --seed 17 --device mps --resume
```

Model-only files in each run directory may be loaded locally with

```python
from pathlib import Path
import torch
from pBrain.stack import build

name = "mqa"
model = build(name).eval()
path = Path("runs") / f"{name}-screen-17-mps" / "model.pt"
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
```

## Three-seed confirmation

Use the measured workspace with the verified screen, data, reports and lock file intact. The source archive alone cannot verify existing trial receipts. On a fresh project reproduce the screen first. The commands below assume the environment is active.

```sh
python -m pBrain suite --profile screen --device mps --resume
python -m pytest tests/test_confirm.py -q
python -m pBrain suite --profile confirm --device mps --resume --dry-run
python -m pBrain suite --profile confirm --device mps --resume
```

The suite writes [the frozen plan](reports/confirm-manifest.json) before training. It rotates the five models at seeds 17, 29 and 43. Each trial starts with new weights and runs three epochs of 375 updates. Training uses MPS FP32 and a global batch of 64 accumulated in groups of eight. The screen's optional microbatch adjustment does not apply to this frozen plan. The suite runs one worker at a time. After training, it interleaves the fixed CPU measurements across models and seeds.

Look in `runs/<model>-confirm-<seed>-mps/` for stage logs, receipts, checkpoints and raw observations. Check `train.log` for progress and memory pressure. If interrupted, allow checkpointing to finish and repeat the suite command with `--resume`. A digest mismatch needs investigation. Keep completed runs and the original inputs together.

The next command is a separate operation. It first verifies [the selection receipt](reports/frozen-selection.json) and the checkpoints. It then evaluates every frozen model once on each test request. The per-run SQLite journal binds the request order, checkpoint, split and selection. An interrupted invocation can continue by repeating the same command. A completed invocation verifies and skips existing results. Keep the journals with the predictions and receipts.

```sh
python -m pBrain final-eval
```

To rebuild the [comparison](reports/confirmed.md) from existing measurements without training or generating responses, run

```sh
python -m pBrain compare --profile confirm
```

The report builder checks the frozen selection, raw timings, same-seed pairing, disjoint split IDs and individual stage receipts. Test examples in the comparison come from saved failure traces. Treat the test split as released after this pass. Future development uses validation and requires a fresh independent holdout for further final claims.

## Prompt 12 · MQA width comparison

Use this workspace with the original screen and frozen confirmation files present. The comparison is tied to the recorded selection digest. It checks the original artefacts and never launches final evaluation. The source-only ZIP omits those prerequisites.

```sh
source .venv/bin/activate
python -m pytest tests/test_ablate.py -q
python -m pBrain.ablate --dry-run
python -m pBrain.ablate --resume
```

The last command verifies the frozen primary evidence, then runs or verifies the Q960 screen. The plan and all new measurements are under `runs/mqa-ffn-v1/`. The child workers use a private configuration that changes only the Q feed-forward width to 960. The trained model keeps the same single KV head as Q1152. The train, loss, request and eight fixed-work stages are serial. Inspect the run's stage log and receipt if interrupted. Resume using the same command with the original sources and data in place.

The screen declined automatic promotion. We separately measured three longer schedules to investigate the observed trade-off. The following command verifies or resumes that exploratory follow-up without changing the selection. It uses the same checkpoint format with the private configuration. Its status and plan are separate from the screen decision.

```sh
python -m pBrain.ablate_repeat --resume
```

To rebuild the [ablation comparison](reports/mqa-ffn-v1/ablation.md) from existing measurements, use

```sh
python -m pBrain.ablation_report
```

The comparison verifies training orders, scored request IDs and latency samples. The per-run CSV distinguishes a 200-request screen from full 1,000-request validation. Use the separate fixed-work CSV for one- and two-thread results at each prefix. The JSON contains paired differences, changed request IDs and per-tool diagnostics. A new holdout would be required for new final accuracy claims.

## Relocated study

The package and CLI both use the exact spelling `pBrain`. The current root is `~/src/pBrain`. Frozen run IDs, data, prediction journals, checkpoints, source identities and selection receipts are preserved.

[The relocation record](pBrain/lineage.py) pairs the exact digests of renamed source files and report titles with their previous digests. This mapping applies only to a matching file path, matching bytes and the original selection receipt. Changes to those files fall back to their actual digest, so a changed implementation fails the original verification. Data and checkpoint digests are always checked directly. The [relocation test](tests/test_relocation.py) covers altered contents, paths and study identity.

## Comparing MQA accuracy

The [architecture overview](spec/mqa-overview.svg) and [expanded block diagram](spec/mqa-architecture.svg) describe the 12-layer MQA used for the original checkpoints and the accuracy experiments. All variants have the same layers and run the same greedy decoder. The experimental change is how the training prompts are worded.

From the measured checkout, preview a command using the v2 recipe and then the original weights. The default example seed is 17. You can also pass `--seed 29` or `--seed 43`. The CLI verifies the saved weights and prints the model response. It never dispatches a command.

```sh
python -m pBrain.predict --v2 "set the kitchen lights to 35%"
python -m pBrain.predict --control "set the kitchen lights to 35%"
```

To verify the saved comparisons and rebuild the [accuracy report](reports/mqa-accuracy/comparison.md), run

```sh
python -m pBrain.accuracy_select
python -m pBrain.accuracy_report
```

The first command verifies both training records, recomputes the paired validation scores and checks the frozen choice. The second reconstructs the independent scores from committed journals. Neither command trains a model or generates a response.

### Reproduce the local experiment

These commands require the original measured confirmation, its exact selection receipt and the frozen dataset in place. The lightweight source archive excludes those measurements. The two training commands use MPS and run the seeds in series. The independent check runs on one CPU thread after validation selects the recipe.

```sh
python -m pBrain.accuracy --resume
python -m pBrain.accuracy_review
python -m pBrain.refine --resume
python -m pBrain.accuracy_select
python -m pBrain.accuracy_check --resume
python -m pBrain.accuracy_report
```

The training recipes use separate folders under `runs/mqa-accuracy-v1` and `runs/mqa-accuracy-v2`. Each contains per-pass prompt maps, a plan and final checkpoints by seed. Completed stages verify their file digests on resume. The selection, independent commands and request journals live under `runs/mqa-accuracy-check-v1`. Run `python -m pBrain.accuracy_check --verify` for a standalone audit of those journals. Further tuning should reserve new evaluation data.

## Calendar-focused fine-tuning

The [calendar comparison](reports/mqa-calendar-v3/comparison.md) pairs each v3 checkpoint with the v2 weights it started from. To preview the same request with v3 and with that earlier control, run

```sh
python -m pBrain.predict --v3 "Schedule book club on Monday at 19:00."
python -m pBrain.predict --v2 "Schedule book club on Monday at 19:00."
```

Use `--v3` for the calendar reference. The `--v2` flag uses the optimised parent, and the older `--control` flag still loads the original confirmation checkpoint. Append `--seed 29` or `--seed 43` to change the default seed of 17. The CLI returns only a preview. Review it before acting.

### Verify saved runs

The commands below validate the model exports, reconstruct the three cohorts from the recorded predictions, check the selection and rebuild the report without training or generation.

```sh
python -m pBrain.event_train --verify
python -m pBrain.event_bench --verify
python -m pBrain.event_select --verify
python -m pBrain.event_report
```

### Train or resume

Use the native Apple GPU and the measured workspace with its original data, v2 weights, prompt maps, validation results and prior stress journals. The first command verifies the v2 selection. Completed stages and committed requests are reused. The training command uses one serial process for each seed. A compatible interrupted run resumes from its latest saved optimizer step.

```sh
python -m pBrain.accuracy_select
python -m pBrain.event_train --resume
python -m pBrain.event_select --reserve
python -m pBrain.event_bench --resume
python -m pBrain.event_select --select
python -m pBrain.event_bench --challenge
python -m pBrain.event_report
```

The reservation checks that the 240 challenge prompts have valid targets and no normalised text overlap with training, validation or the earlier 160-request check. The two known cohorts determine the choice. The fresh challenge is scored after that decision. Each timing worker starts a new process, performs three warm-ups, then measures one raw-text request at a time on a single CPU thread. Benchmarks do not run during training. The 1,000-row validation set also receives a separate loss pass. No request is executed.

The [training plan](runs/mqa-calendar-v3/plan.json), [choice](runs/mqa-calendar-v3/selection.json), [challenge manifest](runs/mqa-calendar-v3/challenge-manifest.json) and [benchmarks](runs/mqa-calendar-v3/bench/) preserve the evidence for this follow-up. Avoid tuning on these challenge scores. Any further experiment should reserve new evaluation data.

## Calendar intent follow-up

The [final report](reports/mqa-calendar/comparison.md) compares all three seeds against the same v2 control. That study selected v3 for overall validation accuracy. V4 better distinguished creation from cancellation on the 216-request challenge. All three seeds still make some false calls, and the preview command never executes an action. Verify any output before using it.

```sh
python -m pBrain.predict --v2 "Cancel book club on Monday at 19:00."
python -m pBrain.predict --v3 "Cancel book club on Monday at 19:00."
python -m pBrain.predict --v4 "Cancel book club on Monday at 19:00."
```

Use the [earlier calendar experiment](#calendar-focused-fine-tuning) first. These commands also require the saved three-prompt manual checks from that experiment. From the measured checkout you can run the following to verify the trained models and scores or resume interrupted work. The final selection must be sealed before the new challenge is scored.

```sh
python -m pBrain.intent_train --resume
python -m pBrain.intent_select --reserve
python -m pBrain.intent_bench --resume
python -m pBrain.intent_select --select
python -m pBrain.intent_average --resume
python -m pBrain.intent_bench --challenge
python -m pBrain.intent_average --challenge
```

For verification and report reconstruction only, run

```sh
python -m pBrain.intent_train --verify
python -m pBrain.intent_select --verify
python -m pBrain.intent_bench --verify
python -m pBrain.intent_average --verify
python -m pBrain.event_report
python -m pBrain.intent_report
python -m pBrain.calendar_report
```

The new [216-request challenge](runs/mqa-intent-v4/challenge-manifest.json) was reserved before benchmarking. Three duplicate prompts were rewritten before freezing. The 240-request v3 challenge was excluded from tuning, selection and rescoring with new weights. The new challenge scored v2, the full v4 update and the preselected model once each. The equally weighted midpoint was evaluated on the known sets only. The v2 request journals were reused without modifying their bindings or timing samples.

## V5 calendar operations

The [v5 comparison](reports/mqa-operations-v5/comparison.md) uses each matching v4 export as the starting point and primary control. V3 is the calendar accuracy reference. V5 is the selected default. Use `--v3`, `--v4`, `--v5` or `--v5-1` to select an exact measured export. The v5.1 follow-up failed the validation false-call check. The historical `--control` option still means the original MQA confirmation checkpoint. Seeds 17, 29 and 43 are available. The default seed is 17.

```sh
python -m pBrain.predict --v3 "Schedule book club on Monday at 19:00."
python -m pBrain.predict --v4 "Schedule book club on Monday at 19:00."
python -m pBrain.predict --v5 "Schedule book club on Monday at 19:00."
python -m pBrain.predict --v5 "Cancel book club on Monday at 19:00."
python -m pBrain.predict --v5 --seed 29 "Schedule book club on Monday."
python -m pBrain.predict --v5-1 --seed 43 "put team meeting in the diary at 00:00"
python -m pBrain.predict --seed 43 "put team meeting in the diary at 00:00"
```

These are previews. The model supports creating events. A cancellation, lookup or edit should return `unsupported`, and an incomplete creation should return `clarify`. A model can still generate a plausible action in error. No action is dispatched.

### Verify and rebuild

Run from the measured project with its virtual environment active. Verification reads the saved dependencies, checkpoints and journals. These commands do not train the models or generate new predictions.

```sh
python -B -m pBrain.operation_train --verify
python -B -m pBrain.operation_bench --verify
python -B -m pBrain.operation_select --verify
python -B -m pBrain.recovery_train --verify
python -B -m pBrain.recovery_select --verify
python -B -m pBrain.operation_report
```

### Resume the experiment

The exact v3 and v4 files and earlier benchmark receipts must be present. The source archive excludes them. The following steps resume missing work and check completed stages. Training runs serially on MPS. Let training finish before starting timed CPU measurements.

```sh
python -B -m pBrain.operation_train --resume
python -B -m pBrain.operation_select --reserve
python -B -m pBrain.operation_bench --resume
python -B -m pBrain.operation_select --select
python -B -m pBrain.recovery_train --resume
python -B -m pBrain.recovery_bench --resume
python -B -m pBrain.recovery_select --select
python -B -m pBrain.operation_bench --challenge
python -B -m pBrain.operation_report
```

The [training plan](runs/mqa-operations-v5/plan.json) fixes each seed’s v4 parent and the decision criteria. The [challenge manifest](runs/mqa-operations-v5/challenge-manifest.json) records overlap checks for 360 separate requests. The validation, wording and earlier intent sets are development data. The runner reuses their verified v3 and v4 predictions with their original timing samples, then measures v5 on the same inputs. The [initial decision](runs/mqa-operations-v5/selection.json) selected v5. The [follow-up decision](runs/mqa-recovery-v5-1/selection.json) retained it over v5.1. The recovery selection verifier reconstructs all three development comparisons for v5.1. Only v3, v4 and v5 were measured on the fresh requests, using the operation benchmark runner. Use new evaluation data for any subsequent tuning.

## MQA pretraining

The separate [MacBook pilot](reports/mqa-pretrain-v1/pilot.md) used the [seed-17 profile](pretrain-v1.json). The public corpora, tokenizer and packed streams live under `data/pretrain-v1/`. Both `data/` and `runs/` are excluded from Git. The native arm64 Python 3.12 environment in this checkout already has the required packages. For a fresh environment in a copy of the project, use the [pretraining lock](requirements-pretrain.lock) with `python -m pip install -r requirements-pretrain.lock` in the project venv. Never replace the frozen instruction tokenizer.

### Prepare, verify and benchmark

Run from the project root. Preparation downloads the pinned text files and the required FineWeb-Edu text ranges if absent. Repeating it on this Mac checks the retained shards. The validation command verifies all document indexes and token hashes. The pilot reuses a matching verified result. It cannot launch the 200M run.

```sh
cd ~/src/pBrain
.venv/bin/python -B -m pBrain pretrain prepare
.venv/bin/python -B -m pBrain pretrain verify
.venv/bin/python -B -m pytest -q tests/test_pretrain_*.py
.venv/bin/python -B -m pBrain pretrain pilot
.venv/bin/python -B -m pBrain pretrain evaluate --pilot
.venv/bin/python -B -m pBrain pretrain generate --pilot "Once upon a time" --count 24
.venv/bin/python -I -B runs/mqa-pretrain-v1-pilot/export/generate.py --verify
```

The separate verification probe compares a real second MPS update before and after recovery. The pilot starts from seed 17 with new weights, a fresh AdamW optimiser and stream position zero. Its 60 updates never count toward the full budget. The model can emit arbitrary text, including invalid commands. Nothing is executed.

### Start 200M

Only run this command when ready. Use AC power and keep the Mac awake. No system sleep setting is changed.

```sh
cd ~/src/pBrain && .venv/bin/python -B -m pBrain pretrain start
```

The default launcher verifies the complete data cache, pilot receipt and model identity. It checks for another worker and starts a detached local process. It resumes a compatible full checkpoint if one exists. A new run starts from random weights at update zero. Append `--foreground` to keep the process attached. The run directory is `runs/mqa-pretrain-v1/`, separate from `runs/mqa-pretrain-v1-pilot/`. A power interruption can lose work after the last durable checkpoint.

### Monitor and recover

Use these commands individually as needed. Status shows the last reported step and the durable recovery step for each run. The log command follows the detached process. Interrupting the log viewer leaves training active.

```sh
.venv/bin/python -B -m pBrain pretrain status
tail -f runs/mqa-pretrain-v1/console.log
```

Request a stop after the current update, wait for status to report an inactive worker, then resume when ready.

```sh
.venv/bin/python -B -m pBrain pretrain stop
.venv/bin/python -B -m pBrain pretrain status
.venv/bin/python -B -m pBrain pretrain resume
```

On memory pressure, inspect `status.json`, `events.jsonl` and the console log first. Once memory pressure is normal, `resume --microbatch 5` halves the microbatch while retaining exactly 50 blocks per update. Sizes 2 and 1 are also supported. If a file digest or run identity is wrong, restore the original verified files first. A backend failure during an update leaves the last committed checkpoint available. No fallback to CPU or automatic restart is used.

The main progress log records total and per-source tokens, loss, learning rate, pre-clip gradient norm, throughput, ETA and memory every 25 updates. The latest pointer alternates between two checkpoint files. It advances every 250 updates, at evaluations and on safe stops. The run also keeps `best.pt`, `final.pt` and immutable snapshots at 50,009,600, 100,006,400 and 200,000,000 targets. Each restart restores model, optimiser, RNGs, schedule position, source cursors and deterministic row order, then checks compatibility. Validation and fixed continuations run at initialisation, every 500 updates and all milestones.

### Evaluate and generate

Evaluate a saved checkpoint while the worker is stopped. Pass `latest`, `best` or `final`. The last two commands require the completed 200M export. The export includes its own source files, model-only FP32 weights, tokenizer, config, verification prompts, logits and checksums.

```sh
.venv/bin/python -B -m pBrain pretrain evaluate --checkpoint best
.venv/bin/python -B -m pBrain pretrain generate "Once upon a time" --count 32
.venv/bin/python -I -B runs/mqa-pretrain-v1/export/generate.py --verify
```

## Instruction tuning after 200M tokens

The [200M run](runs/mqa-pretrain-v1/summary.json) completed all 15,625 updates. The final checkpoint also had the lowest weighted validation loss, 2.08509 nats. The [portable base](runs/mqa-pretrain-v1/export/) passed its independent CPU replay. The instruction experiment uses its model weights and frozen 4,096-entry tokenizer. Each of the three fits starts a new optimizer and shuffles the same supervised mixture independently. MQA v5 remains the default for `pBrain.predict`. Every preview prints raw text and has no connection to a live calendar.

### Preview the models

From the project root, compare two models on identical prompts. The default seed is 17. Select 29 or 43 with `--seed`.

```sh
.venv/bin/python -B -m pBrain.instruction_predict --seed 17 \
  "Schedule book club on Monday at 19:00." \
  "Cancel book club on Monday at 19:00." \
  "Schedule book club on Monday."
.venv/bin/python -B -m pBrain.instruction_predict --seed 17 --v5 \
  "Schedule book club on Monday at 19:00." \
  "Cancel book club on Monday at 19:00." \
  "Schedule book club on Monday."
```

The expected tools are `add_event`, `unsupported` and `clarify`. The six supported actions are creating events, adding shopping items, setting timers, setting alarms, adjusting lighting and adjusting heating. Changing, cancelling and looking up existing calendar events are unsupported. Inspect every response before acting on it.

### Verify the local measurements

```sh
.venv/bin/python -B -m pBrain.instruction_train --verify
.venv/bin/python -B -m pBrain.instruction_select --verify
.venv/bin/python -B -m pBrain.instruction_bench --verify
.venv/bin/python -B -m pBrain.instruction_report
.venv/bin/python -B -m pytest -q tests/test_instruction*.py
```

The verification commands check saved receipts, weights, tokenizers, prompt identities, timing journals and selection. The report command rebuilds the [comparison](reports/mqa-instruct-v1/comparison.md), [chart](reports/mqa-instruct-v1/comparison.svg) and [full results](reports/mqa-instruct-v1/summary.json). Run commands one at a time to keep CPU timing separate from training. The 400-request evaluation was reserved before the first update. A subsequent tuning study needs fresh evaluation prompts.

### Train or resume on this Mac

Use this sequence with the completed 200M export and the retained command training experiments, including v5. It resumes the saved experiment and reuses completed stages after verification.

```sh
.venv/bin/python -B -m pBrain.instruction_train --prepare
.venv/bin/python -B -m pBrain.instruction_train --resume
.venv/bin/python -B -m pBrain.instruction_bench --resume
.venv/bin/python -B -m pBrain.instruction_select --select
.venv/bin/python -B -m pBrain.instruction_bench --challenge
.venv/bin/python -B -m pBrain.instruction_report
```

The [plan](runs/mqa-instruct-v1/plan.json) records the parent, controls, mixtures and per-seed schedules. The [selection](runs/mqa-instruct-v1/selection.json) locks the development decision before scoring the 400 new requests. On the earlier sets the v5 control reuses verified raw outputs and timings. Both arms ran afresh for the 400-request evaluation. The original test split stayed sealed.

Under `runs/mqa-instruct-v1/seed-{17,29,43}/`, `latest.pt` holds the resumable state and `model.pt` holds the model-only export. Pair these exports with `runs/mqa-pretrain-v1/export/tokenizer.json`. The legacy trainer field `training.json.control` identifies the initialization checkpoint. The comparator hashes are in `plan.json` under `controls` and in each `identity.json` under `v5`. Older MQA v5 checkpoints require the original command tokenizer.

The comparison changes initialization, tokenizer and training mixture together. To isolate the contribution of pretraining, use a randomly initialized MQA with the same 4,096-entry tokenizer, examples and schedule in a separate experiment.

## Calendar and clarification follow-up

[Instruction v2](reports/mqa-intent-repair-v2/comparison.md) continues the three seed-matched instruction v1 exports from the 200M model. The existing `pBrain.predict` default stays on MQA v5. This separate preview only prints text. It never accesses an actual calendar or dispatches an action.

Run the preview with the project interpreter to use its installed packages, even in a new Terminal window.

```sh
cd /Users/jamesadcock/src/pBrain
.venv/bin/python -B -m pBrain.intent_repair_predict --seed 17 --ask \
  "Schedule book club on Monday at 19:00." \
  "Cancel book club on Monday at 19:00." \
  "Schedule book club on Monday." \
  "Use 51% brightness."
```

The model supports creation only. Cancelling an existing event should produce `unsupported`. Incomplete supported requests should produce `clarify`. With `--ask`, a display helper checks for a complete schema-valid `clarify` reply and writes a follow-up question to standard error. It uses the command vocabulary to look for a missing field and can fall back to a general question. The raw JSON on standard output is unchanged. The benchmark scores only model responses. No question text is appended to the prompt and the CLI has no multi-turn state.

Choose seeds 17, 29 or 43. To compare the previous models, use the same prompt with `--compare v1` or `--compare v5`.

```sh
.venv/bin/python -B -m pBrain.intent_repair_predict --compare v1 --seed 29 "Use 51% brightness."
.venv/bin/python -B -m pBrain.intent_repair_predict --compare v5 --seed 29 "Use 51% brightness."
.venv/bin/python -B -m pBrain.intent_repair_predict --seed 29 --ask "Use 51% brightness."
```

### Verify or reproduce

Use the measured checkout containing the existing v1 and v5 controls and their prior data and journals. These verification commands check the paired training receipts and raw predictions, then rebuild the [report](reports/mqa-intent-repair-v2/comparison.md), [chart](reports/mqa-intent-repair-v2/comparison.svg) and [per-seed data](reports/mqa-intent-repair-v2/summary.json).

```sh
.venv/bin/python -B -m pBrain.intent_repair_train --verify
.venv/bin/python -B -m pBrain.intent_repair_select --verify
.venv/bin/python -B -m pBrain.intent_repair_bench --verify
.venv/bin/python -B -m pBrain.intent_repair_report
.venv/bin/python -B -m pytest -q tests/test_intent_repair*.py
```

To prepare and train or resume, run these stages in order. Completed stages verify and reuse their files. Each continuation uses its matching instruction v1 weights and a fresh optimizer.

```sh
.venv/bin/python -B -m pBrain.intent_repair_train --prepare
.venv/bin/python -B -m pBrain.intent_repair_train --resume
.venv/bin/python -B -m pBrain.intent_repair_bench --resume
.venv/bin/python -B -m pBrain.intent_repair_select --select
.venv/bin/python -B -m pBrain.intent_repair_bench --challenge
.venv/bin/python -B -m pBrain.intent_repair_report
```

The [plan](runs/mqa-intent-repair-v2/plan.json) pins the corpus, batch orders, initial checkpoints and comparison criteria. The [decision](runs/mqa-intent-repair-v2/selection.json) uses development results before scoring the [480 fresh prompts](runs/mqa-intent-repair-v2/challenge.jsonl). Later tuning needs a new holdout. The [exports](runs/mqa-intent-repair-v2/) use the [200M tokenizer](runs/mqa-pretrain-v1/export/tokenizer.json). Each seed folder contains `model.pt` for inference and `latest.pt` for training recovery.

## Instruction v3 bookings and edits

The [v3b comparison](reports/mqa-instruction-v3b/comparison.md) uses the matched Instruction v2 weights as the control and initialization for seeds 17, 29 and 43. Two independent continuations started from each v2 checkpoint. The first pass (v3a) lost correct bookings in development and was excluded from fresh evaluation. The shorter continuation (v3b) uses extra examples of indirect bookings. Each model uses the same 4,096-entry tokenizer and raw greedy decoding. The original preview default stays unchanged.

### Try the models

Use the project interpreter in Terminal. The commands below compare the same booking and guest-list request at seed 17.

```sh
cd /Users/jamesadcock/src/pBrain
.venv/bin/python -B -m pBrain.booking_predict --seed 17 --ask \
  "Add training on Saturday at 10:30 to my calendar." \
  "Add Sam to the guest list for training at 10:30 on Saturday." \
  "Move training on Saturday at 10:30 to 11:00." \
  "Schedule training on Saturday."
.venv/bin/python -B -m pBrain.booking_predict --compare v2 --seed 17 \
  "Add training on Saturday at 10:30 to my calendar." \
  "Add Sam to the guest list for training at 10:30 on Saturday."
```

The expected tools for the four prompts are `add_event`, `unsupported`, `unsupported` and `clarify`. The schema supports creating a new event. Edits, cancellations and lookups are unsupported. No action is executed. The optional `--ask` flag prints a follow-up question for a valid `clarify` reply. This display helper is excluded from scoring. Change the seed to 29 or 43 to inspect the other checkpoints.

### Verify and rebuild

```sh
.venv/bin/python -B -m pBrain.edit_train --verify
.venv/bin/python -B -m pBrain.edit_select --verify
.venv/bin/python -B -m pBrain.booking_train --verify
.venv/bin/python -B -m pBrain.booking_select --verify
.venv/bin/python -B -m pBrain.booking_bench --verify
.venv/bin/python -B -m pBrain.edit_report
.venv/bin/python -B -m pytest -q tests/test_edit*.py tests/test_booking*.py
```

The [results](reports/mqa-instruction-v3b/summary.json) contain individual errors, seed-level data, per-edit counts and paired changes. The [chart](reports/mqa-instruction-v3b/comparison.svg) highlights exact bookings, unwanted actions and risks on edits. The [training plan](runs/mqa-instruction-v3b/plan.json) and [decision](runs/mqa-instruction-v3b/selection.json) record data, weights and metrics. All six v2 and v3b models ran afresh on the independent comparison. Earlier v2 results were verified from their original prediction journals.

### Prepare, train or resume

Use the measured checkout with the 200M export, v2 runs and frozen command data present. Use a single process for each stage. Finished stages verify and reuse the existing results.

```sh
.venv/bin/python -B -m pBrain.edit_train --prepare
.venv/bin/python -B -m pBrain.edit_train --resume
.venv/bin/python -B -m pBrain.edit_bench --resume
.venv/bin/python -B -m pBrain.edit_select --select
.venv/bin/python -B -m pBrain.booking_train --prepare
.venv/bin/python -B -m pBrain.booking_train --resume
.venv/bin/python -B -m pBrain.booking_bench --resume
.venv/bin/python -B -m pBrain.booking_select --select
.venv/bin/python -B -m pBrain.booking_bench --challenge
.venv/bin/python -B -m pBrain.edit_report
```

The first pass used development sets only. Its selection verifier reconstructs all six earlier comparisons. Only the shorter pass and v2 went on to the new prompts. Use `model.pt` in a [seed folder](runs/mqa-instruction-v3b/) for inference and `latest.pt` for recovery. All three exports require the [200M tokenizer](runs/mqa-pretrain-v1/export/tokenizer.json). The original command test split remains closed. The 600-request challenge should be treated as development data for any subsequent study.
