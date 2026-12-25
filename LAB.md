# pBrain laboratory • commands-v1

Control mode, 25 December 2026. Can a roughly 10M parameter dense Transformer map unseen phrasing to exact structured actions with low single-thread latency and RAM? Measure validation exact, negative false calls, correct requests/s, p50/p95, weight and KV bytes and peak process RSS. Smaller deployment budgets are separate work.

Order 00 environment → 01 corpus → 02 dense → 03 recovery, memorisation and pilot → 04 measurement → 05 trained control. Stop before mqa, mamba2, conv_mqa and hybrid. No test scoring or tool execution.

Selection rule registered before training. For a later comparison retain models within two percentage points of the highest mean validation exact rate and at most one point above that leader's false-call rate. Minimise median single-thread request latency, breaking ties on peak request RSS.

The project root is `~/src/pBrain`. Paths and command names in this ledger reflect the current layout. Commands below use the workspace root with `source .venv/bin/activate`.

## 00 • implemented and measured

Created a venv with native CPython 3.12.16, installed torch tokenizers numpy pytest and ran `python -m pip freeze > requirements.lock`. See LOCAL.md for setup. `python3 -B -m unittest discover -s starter` passed 6 tests (1.15 s), `python3 starter/budget.py` and `python -m pytest tests -q` passed (8 checks, 0.01 s). Initial sandboxed torch import aborted in Xbyak. Native `python -m pBrain doctor` passed CPU and MPS AdamW (1.88 s). [Hardware](reports/doctor.json) shows Apple M6, 32 GiB, native arm64, macOS 27.2.1, battery, normal pressure despite existing swap. Monitor during pilot. Next run `python3 starter/make_data.py --out data/commands-v1`.

## 01 • implemented and measured

`python3 starter/make_data.py --out data/commands-v1` then `python -m pBrain prepare` twice (1.51 and 1.09 s). Pinned tokenizers 0.22.2 for the trainer API and refreshed lock and doctor. [Dataset receipt](reports/dataset.json) includes all hashes, cohort, examples and counts. Python Random seeded with commands-v1/seed/zero-based-epoch shuffles sorted IDs. Train has 411,343 labels and validation has 17,121. IDs 815–4095 reserved. Manually checked the Thursday alarm at 01:45, 14% light request lacking a room, and unsupported Wednesday taxi. `python -m pytest tests -q` passed 11 checks in 0.88 s. Test integrity only. Next run `python -m pBrain check --model dense`.

## 02 • implemented and measured

`python -m pytest tests/test_model.py -q` passed 5 tests (0.50 s). Corrected a canonical head_dim field lookup found by the first smoke. `python -m pBrain check --model dense` passed (1.14 s). [Device checks](reports/check.json) measured 10,098,944 parameters, 3,145,728 live bytes and maximum errors of 1.32e-6 CPU and 1.45e-6 MPS or less. Next run `python -m pytest tests/test_train.py -q`.

## 03 • implemented and measured

`python -m pytest tests/test_train.py -q` passed 3 tests in 0.81 s after fixing the test's NumPy RNG string comparison. Recovery after 3/8 CPU updates matched exactly, including RNG, optimiser, schedule, order and losses. Uneven accumulation matched at atol 1e-6, rtol 1e-4. `python -m pBrain memorise` used a dedicated 3-layer CPU schedule (300 steps, peak 0.003) and [scored 16/16](reports/memorise.json) in 2.93 s. Loss fell from 6.7145 to 0.000129. `python -m pBrain pilot --device mps` completed [20 disposable canonical updates](reports/pilot.json) in 3.25 s. Microbatch 8 × 8 is safe. Normal pressure, stable swap, sampled peak RSS 581 MiB. Mean after five warmups 0.09297 s suggests 34.86 s for 375 steps plus setup/checkpoints and a separate 180 s evaluation allowance. Budget 0.5 GiB for two 121 MB checkpoints, temporary save, export and logs. No debug or pilot weights enter the control. MPS interrupt equivalence unmeasured, use atol 2e-4, rtol 1e-3 for device logits. Next run `python -m pytest tests/test_bench.py -q`.

## 04 • implemented and measured

`python -m pytest tests/test_bench.py -q` passed 3 checks in 0.40 s (strict scorer, timing, RSS and per-token execution). `python -m pBrain smoke` ran fresh CPU workers from saved debug weights and wrote [smoke evidence](reports/smoke.md) and runs/bench-smoke/status.json in 1.36 s. Frozen fixed inputs use the first 2,048 training input IDs and next 32 forced IDs. No fixture outputs count towards the dense result. Next run `python -m pBrain run --model dense --profile screen --seed 17 --device mps --resume`.

## 05 • implementation and measurement complete

After formatting and adding source checks, preserved pre-freeze debug evidence under runs/development and repeated gates on the final implementation. All runs used the same native Mac recorded in [doctor](reports/doctor.json). `python -m pBrain doctor` took 0.92 s. `python -m pytest tests -q` passed 22 preflight tests in 1.48 s. `python -m pBrain check --model dense` passed in 0.44 s. `python -m pBrain memorise` scored 16/16 in 2.94 s. `python -m pBrain pilot --device mps` took 2.37 s, with a steady 0.08918 s per step and 33.44 s projection. `python -m pBrain smoke` passed in 1.34 s.

```sh
python -m pBrain run --model dense --profile screen --seed 17 --device mps --dry-run
python -m pBrain run --model dense --profile screen --seed 17 --device mps --resume
python starter/score.py data/commands-v1/screen.jsonl runs/dense-screen-17-mps/predictions.jsonl
python -m pBrain compare --profile screen
```

Run [dense-screen-17-mps](runs/dense-screen-17-mps/status.json) completed all 11 measured stages in 53.56 s. [Control report](reports/control.md) • [Final optimiser checkpoint](runs/dense-screen-17-mps/final.pt) • [FP32 model](runs/dense-screen-17-mps/model.pt) • [Raw predictions](runs/dense-screen-17-mps/predictions.jsonl). Training took 35.11 s. Seed 17, 375 updates, 24,000 rows, no pressure or swap growth observed. Training loss fell from 6.688 to 0.00421. Validation loss was 0.17651 nats across all 1,000 rows. Strict free decoding scored 96/200 exact, 81/150 actionable requests correct and 31/50 false calls on negatives. Single-thread request p50/p95 was 14.80/21.35 ms with 330.0 MiB peak process RSS. No real actions. No test scoring.

### Diagnosis

[Validation error counts](reports/errors.json) show that the model often generates plausible JSON for the wrong task. Of 25 alarms, 11 were treated as clarifications and nine as events. For 25 event requests, it selected the event tool 21 times but produced only three exact events. The 27 schema-valid wrong arguments with correct tool names were 18 event titles, five item names and four timer values. Performance depends on wording. For example, one timer family scored 14/14 while the other scored 6/11. This baseline learned the response format, but its false calls rule out unattended use. Single seed, synthetic phrasing, battery operation and ten fixed-work trials per setting limit generalisation.

### Verification and resume

Re-running the same resume command verified and skipped train, loss, requests and all eight fixed-work jobs. The independent starter scorer and compare command matched the report. Added an audit for the final checkpoint, cached logits over ten validation prefixes, timing arithmetic and exact IDs. The additional MPS debug recovery check initially failed a bitwise comparison. Rerunning with the declared MPS tolerances (atol 2e-4, rtol 1e-3) gave maximum weight differences 1.27e-7 and 7.45e-9 in two trials. CPU recovery matched exactly. `python -m pytest tests/test_train.py -q -s` passed 4 tests in 1.21 s and `python -m pytest tests -q -s` passed 25 in 2.19 s. The original six pack tests also passed. No checkpoint or measurement changes were needed.

Control mode stops here. To verify or resume from the workspace root, use

```sh
.venv/bin/python -m pBrain run --model dense --profile screen --seed 17 --device mps --resume
```

# Screen mode • 25 December 2026

Continuing with prompts 06–10 in order, keeping the registered rule above. Native Apple M6, 32 GiB, battery, pressure normal, 7,458 MiB existing swap. Same activated Python environment. Re-ran `python -m pBrain compare --profile screen`, `python -m pytest tests -q` (25 passed in 2.48 s) and the 05 resume command. All 11 control receipts and input, checkpoint, report and prediction hashes verified. Preserved the original source in runs/control-source. Next run `python -m pBrain check --model mqa`.

## 06 • implemented and measured

`python -m pytest tests/test_query.py tests/test_control.py tests/test_train.py -q -s` passed 10 tests in 2.94 s including unchanged dense export error, compact vs repeated KV gradients, reset and padding. `python -m pBrain check --model mqa` passed (1.35 s). `python -m pBrain run --model mqa --profile screen --seed 17 --device mps --resume` completed [mqa-screen-17-mps](runs/mqa-screen-17-mps/status.json) in 57.95 s, training 38.88 s. [Comparison](reports/mqa.md) shows 76/200 exact, 23/50 false calls, 16.47 ms median and 329.58 MiB peak RSS. 786,432 bytes at 128 tokens saves little request RSS. FFN width also changed. Next run `python -m pytest tests/test_ssm.py -q -s`.

## 07 • implemented and measured

`python -m pytest tests/test_ssm.py -q` first passed the two-step hand example. `python -m pytest tests/test_ssm.py tests/test_control.py -q -s` passed 5 checks in 1.55 s. Maximum absolute output error vs sequential FP32 was 1.04e-7 CPU and 1.49e-7 MPS. Maximum parameter gradient errors were 3.73e-9 and 7.45e-9. Full tolerances, carry and other errors in [CPU](reports/oracle-cpu.json) and [MPS](reports/oracle-mps.json) receipts. `python -m pBrain check --model mamba2` passed in 1.09 s. `python -m pBrain run --model mamba2 --profile screen --seed 17 --device mps --resume` completed [mamba2-screen-17-mps](runs/mamba2-screen-17-mps/status.json) in 93.41 s, training 71.62 s. [Report](reports/mamba2.md) shows 28/200 exact, 32/50 false calls and 22.04 ms median. Fixed 869,376-byte state did not translate into lower peak request RSS (331.63 MiB). Next run `python -m pytest tests/test_conv.py -q`.

## 08 • implemented and measured

`python -m pytest tests/test_conv.py tests/test_control.py -q -s` passed 6 tests (two pending checkpoints skipped) in 1.86 s. Verified 8, 4, 2, 1 impulse response, short sequences, position, reset, batch independence and three Q histories. `python -m pBrain check --model conv_mqa` passed in 0.87 s. `python -m pBrain run --model conv_mqa --profile screen --seed 17 --device mps --resume` completed [conv_mqa-screen-17-mps](runs/conv_mqa-screen-17-mps/status.json) in 54.72 s including 38.72 s training. [Report](reports/conv_mqa.md) shows 62/200 exact, 22/50 false calls, 15.48 ms median and 330.14 MiB RSS. Against MQA, 0.99 ms faster but 14 fewer successes. Room names were wrong on 26 correctly routed requests. Next run `python -m pytest tests/test_hybrid.py -q`.

## 09 • implemented and measured

`python -m pytest tests/test_hybrid.py tests/test_control.py -q -s` passed 6 tests (hybrid checkpoint pending) in 2.73 s. [135 parity checks](reports/hybrid-parity.json) had maximum error 2.73e-6. The 15 independent tensors include 18,432 C bytes and 217,344 S bytes, plus 1,536 Q bytes per token. `python -m pBrain check --model hybrid` passed in 0.80 s. `python -m pBrain run --model hybrid --profile screen --seed 17 --device mps --resume` completed [hybrid-screen-17-mps](runs/hybrid-screen-17-mps/status.json) in 64.52 s including 47.13 s training. [Paired report](reports/hybrid.md) shows 87/200 exact, 33/50 false calls, 17.04 ms median and 331.06 MiB RSS. Gained 36, lost 11 versus conv_mqa. This also changes three FFN widths. Next run `python -m pBrain suite --profile screen --device mps --resume --dry-run`.

## 10 • implemented and measured

`python -m pBrain suite --profile screen --device mps --resume --dry-run` identified five complete runs in the intended order. `python -c 'from pBrain.suite import repeat;repeat("mps")'` ran 40 fresh CPU jobs in 50.97 s with a rotated starting model. `python -m pBrain suite --profile screen --device mps --resume` verified and reused all five runs and 40 repeat jobs (3.1 s). `python -m pBrain compare --profile screen` reconstructed the report in about 1.6 s. `python -m pytest tests -q` passed 42 tests in 6.00 s including reloading all final checkpoints, recovery, simulated stage interruption, skip, corruption, metadata and raw timing checks. `python -B -m unittest discover -s starter` passed 6 in 1.05 s.

[Five-model report](reports/screen.md) · [CSV](reports/screen.csv) · [JSON and paired IDs](reports/screen.json) · [Repeat manifest](reports/repeat-mps.json). All five schedules, orders, tokenizer and source identities, 411,343 training and 17,121 validation labels, fixed continuations, 200 prediction IDs, trial counts and measured cache sizes verified. Source identities cover common computation and the mixers used by each run. The original dense source digest is checked against its preserved snapshot and the shared runtime against the regression receipt.

Dense was the only eligible model at 48% exact, 32.14 correct requests/s and 329.97 MiB peak request RSS. Its 31 false calls out of 50 negatives preclude unattended use. No one-seed result establishes general reliability. The rotating pass shifted median decode speed by +6.9% across settings. Fifteen fresh confirmation runs are projected at 45 minutes and 3.96 GiB retained plus scratch space, excluding test scoring and a second timing sweep. No confirmation, test evaluation, real commands or further experiments ran.

**Screen complete.** From this workspace, resume or verify with

```sh
.venv/bin/python -m pBrain suite --profile screen --device mps --resume
```

Use the `pBrain/` package for code. archives/pBrain-source.zip packages the implementation, starter scripts, specifications and tests separately from the original download. The measured outputs and checkpoints remain in this workspace.

# 11 • Confirmation mode, 25 December 2026

The five model runs and 40 interleaved measurements verified with `python -m pBrain suite --profile screen --device mps --resume`. The 42 project and six starter checks passed in 7.00 and 1.16 s respectively. Apple M6, 32 GiB, native Python 3.12.16, MPS FP32, 277 GiB free, normal pressure on battery with 7,050 MiB existing swap. Same local environment and frozen commands-v1 inputs.

Implemented a separate confirmation path. Selection uses the previously registered thresholds on mean exact and false-call rates, then median over all 3,000 timed validation requests and mean peak RSS. Remaining ties use experiment order. Each model starts from scratch for each seed. Rotate the first model across seed groups and interleave the 30-trial CPU sweeps. The screen projected 45 minutes plus approximately 4 minutes for test generation and 3.96 GiB retained checkpoints and model files. The test split remains sealed until validation selection is frozen.

Preflight commands were `python -m pytest tests/test_confirm.py -q` and `python -m pBrain suite --profile confirm --device mps --resume --dry-run`. Trial manifest, training schedule, selection, evaluation and model sources are pinned before the first update. Resume with `.venv/bin/python -m pBrain suite --profile confirm --device mps --resume`.

### 11a • Safeguards and independent repeats

The disposable five-ID test stopped after two commits, resumed the remaining three, skipped all five on a repeated invocation and rejected changed bindings, order and duplicated IDs. All three preflight tests passed before training. Four further report tests passed for pairing, descriptive statistics, error categories and the validation quality/latency/RSS frontier. Reproduce with `python -m pytest tests/test_confirm.py tests/test_confirm_report.py -q`.

Started `python -m pBrain suite --profile confirm --device mps --resume` with [the trial manifest](reports/confirm-manifest.json) and [preflight environment](reports/confirm-environment.json). Run IDs use `<model>-confirm-<seed>-mps`. Every seed trains the same five architectures in a rotated order, one worker at a time. Per run, the three epoch checkpoints cover updates 375, 750 and 1,125. The latest and final full checkpoints, model-only export, epoch hashes, raw history, predictions, timings and failure examples are retained.

Seed 17 training and full validation took 721.38 s summed across worker receipts. All five ordered validation-ID digests and same-seed training schedules agreed. In experiment order (dense, mqa, mamba2, conv_mqa, hybrid) the exact counts were 521, 649, 311, 593 and 521 out of 1,000. False calls were 137, 112, 167, 100 and 116 out of 250. Pressure was normal and swap was unchanged. The fixed-work sweep follows all 15 runs. Continue with the same suite command until selection is frozen.

Seed 29 training and full validation took 725.44 s across the five workers for each stage. The exact counts in experiment order were 578, 659, 220, 468 and 415. False calls were 126, 128, 189, 174 and 74. Training schedules matched within the seed and the validation order matched seed 17. Swap declined by 8 MiB and pressure stayed normal.

Seed 43 training and full validation took 728.38 s summed across worker receipts. The exact counts in experiment order were 547, 631, 312, 473 and 386. False calls were 109, 176, 192, 196 and 150. The training schedules matched within seed 43. All 15 validation jobs used the same ordered ID digest, `35b77812edf5ddc4420b134eee3d17baeda7f50552c4d2310946ee27bab297d4`. The first 45 stages totalled 2,175.20 s including setup, checkpoints, export, loss and timed validation. The 120 interleaved fixed-work jobs started after the last validation stage.

### 11b • Validation selection frozen

All 15 trials completed on MPS with 16,875 total updates and 1,080,000 training presentations. The suite took 2,476.02 s from the trial manifest to the [selection receipt](reports/frozen-selection.json). This includes 120 interleaved one- and two-thread CPU workers with three warmups and 30 measured trials each, 3,600 timed trials in all. The command exited successfully. An independent call to `verify_selection(verify_plan())` rechecked 165 passed stage receipts, 15 distinct final checkpoint hashes, schedule and data pairing, frozen scoring rules and policy. Recomputing the fixed-work summaries verified all 120 workloads. No test journal existed before the freeze.

MQA was the only eligible architecture with 1,939/3,000 validation successes, 416/750 false calls and a pooled warm median of 15.295 ms. The per-seed policy selected MQA at all three seeds. The receipt SHA-256 is `8fdbb841857173951ee9248aa4ea2b34e4d90fb793dcb00a67f4b48b2cb9d427`. Next command, now started after verification, is `.venv/bin/python -m pBrain final-eval`.

### 11c • Implementation and measurements complete

`python -m pBrain final-eval` exited successfully. The 15 local, one-thread CPU workers took 253.18 s from first worker start through the [last receipt](reports/final-eval.json), excluding initial selection verification. Each verified the frozen full checkpoint against the model-only export. All 15,000 predictions and timing records matched the committed journal rows exactly. Each checkpoint saw the same 1,000 unique IDs once in the same order, with digest `641ca47ecab92f1ea23e53143f685a1755e9c2f5a1b990ab42b6ac3ef36091aa`. Validation and test IDs were disjoint. The 15 trial directories occupy about 4.0 GiB. No skipped, substituted or failed model runs. No external calls were executed.

[Three-seed comparison](reports/confirmed.md) · [Chart](reports/confirmed.svg) · [Per-run validation and test](reports/confirmed.csv) · [Paired results and failure details](reports/confirmed.json) · [Training](reports/confirmed-training.csv) · [Fixed CPU work](reports/confirmed-fixed.csv).

| Model | Validation exact % | Test exact % | Test false calls /750 |
|---|---:|---:|---:|
| dense | 54.87 ± 2.85 | 57.97 ± 4.05 | 519 |
| mqa | 64.63 ± 1.42 | 66.77 ± 6.73 | 413 |
| mamba2 | 28.10 ± 5.28 | 26.17 ± 2.97 | 535 |
| conv_mqa | 51.13 ± 7.08 | 58.10 ± 10.40 | 478 |
| hybrid | 44.07 ± 7.11 | 38.17 ± 14.78 | 423 |

Values show mean ± sample standard deviation across three seeds. The validation choice was stable. The paired MQA advantage over dense on test was 8.80 ± 5.77 percentage points. Test exact matches for MQA were 744, 642 and 617 out of 1,000. MQA averaged 41.54 correct validation requests/s at one CPU thread and 330.69 MiB peak process RSS. On the held-out set, 238/375 unsupported and 175/375 incomplete requests received schema-valid action proposals. One cab request became a calendar event. Seven missing or incorrect quantities or times occurred even when the tool was correct. All three MQA models failed the same 221 prompts. In all 15 runs the final validation loss exceeded third-epoch training loss, consistent with overfitting to synthetic wording.

The test split is released. No changes were made to training, selection or scoring after the freeze. Development should use validation and reserve a fresh independent holdout for future claims. The measured false-call rates rule out unattended use. Independent human requests and measurements on target hardware remain necessary. Long prefixes only tested speed and memory. Python RSS includes runtime overhead, with additional checkpoint verification memory in the test workers.

`python -m pytest tests -q` passed 49 in 6.43 s and `python -B -m unittest discover -s starter` passed six in 1.08 s. Two successive report builds took 3.54 and 3.31 s and produced byte-identical copies of all six outputs. Checked the 75 local report links, 60 plotted seed observations, CSV row counts, paired gains and losses and all error totals. The implementation is in [pBrain](pBrain/) and [tests](tests/). The [source archive](archives/pBrain-source.zip) excludes measurements, generated data and checkpoints.

**Prompt 11 complete.** Rebuild and verify the comparison without training or generating any more predictions with

```sh
.venv/bin/python -m pBrain compare --profile confirm
```

# 12 • Optimise mode, 25 December 2026

## 12a • Design registered before the new screen

The prerequisite check re-ran `verify_selection(verify_plan())`, verified the saved selection SHA-256 against section 11b, checked all 15 final receipt hashes and the five screen rows with `collect("mps")` (5.2 s). MQA won at each seed. Only integrity digests were checked for test artefacts. `python -m pytest tests -q` passed 49 in 6.87 s. Apple M6, 32 GiB, native Python 3.12.16, MPS FP32, battery, normal pressure, 7,034 MiB existing swap, 273 GiB free.

Use `runs/mqa-ffn-v1/` for the new evidence. Compare the stored dense A960 and budget-matched Q1152 rows against a new smaller Q960. Reuse the same 12 blocks and change only the Q feed-forward width in a private worker configuration. This saves 1,179,648 parameters (4.5 MiB FP32) and leaves Q cache capacity unchanged. Use only validation. Screen seed 17 first with 375 updates. Repeat from scratch at 17, 29 and 43 for 1,125 updates each only if Q960 finishes within 5 exact percentage points and 10 false-call points of Q1152 or meets or beats dense on both rates. These exploratory tolerances allow 10 exact responses and five negatives on the small screen. The screen gate admits a smaller design for further study without changing the original selector. For confirmation use the original 2-point exact, 1-point false-call and pooled latency/RSS rule with the previously selected Q1152 as incumbent. Reuse the frozen controls for both training budgets separately.

The original MQA timings suggest about one minute for the new screen, plus about seven minutes for three full repeats if promoted. Allow 1.1 GiB for retained files. Next run `python -m pBrain.ablate --dry-run`, then `python -m pBrain.ablate --resume`.

## 12b • Screen measured, automatic promotion declined

`python -m pBrain.ablate --dry-run` passed. `python -m pytest tests/test_ablate.py -q` passed four checks in 1.45 s including CPU and Metal gradients, exact parameter count and streaming parity. `python -m pBrain.ablate --resume` trained `q960-screen-17-mps` in 32.46 s and completed all 11 stages. The stored [screen decision](runs/mqa-ffn-v1/screen-gate.json) is **do not promote**. At 121/200 exact and 33/50 false calls, Q960 beat both controls on exact yet exceeded both false-call allowances.

### Exploratory follow-up registered after the screen, before repeats

The original promotion rule was my implementation choice. Its false-call cutoff excludes a useful prompt 12 question. Q960 gained 45 exact responses over Q1152, cut weight bytes by 11.68% and raised exact throughput from 22.57 to 39.96/s. It also made ten more false calls. With only 50 negatives, these opposing differences warrant an independent check. The previous one-epoch screen also ranked the two controls differently from confirmation. Keep the failed gate, the selected MQA and all primary receipts intact. Separately measure whether the exact gain and false-call cost persist over the same three longer schedules. Treat this post-screen addition as exploratory only. Do not use the new results for promotion or test scoring. The next command is `python -m pBrain.ablate_repeat --resume`.

## 12c • Implementation and measurement complete

The initial screen took 50.53 s from environment receipt to decision. `python -m pBrain.ablate_repeat --resume` completed the separately registered exploratory repeats in 412.53 s from the repeat start to the [verified trial receipts](runs/mqa-ffn-v1/exploratory-receipts.json). The three independently initialised trials were `q960-confirm-17-mps`, `q960-confirm-29-mps` and `q960-confirm-43-mps`, with training times of 96.51, 96.54 and 96.65 s. Every trial used the frozen per-seed batch order and scheduler. All four new training runs completed, with normal pressure, 3,750 total updates, 3,200 validation predictions, 800 timed fixed-work trials and 44 passed receipts. New run storage totals 961 MiB. All five primary architectures' screen and confirmation evidence verified again. No new test predictions were generated.

[Hypotheses and decisions](reports/mqa-ffn-v1/ablation.md) · [Validation metrics](reports/mqa-ffn-v1/validation.csv) · [Fixed CPU jobs](reports/mqa-ffn-v1/fixed.csv) · [Paired IDs and statistics](reports/mqa-ffn-v1/ablation.json) · [Implementation](pBrain/ablate.py) · [Follow-up](pBrain/ablate_repeat.py).

Across the exploratory three-seed validation runs, changing from A960 to Q960 gained 6.47 ± 0.97 percentage points exact with 4.50 MiB fewer FP32 weights and one quarter of the KV cache. Widening Q960 to Q1152 added 3.30 ± 2.55 points exact and 0.77 ± 0.30 ms to the mean single-thread median latency. Both effects on exact were positive at all three seeds. The Q960 exact rate was 61.33 ± 2.27%, versus 64.63 ± 1.42% for Q1152. The difference exceeds the original two-point accuracy window. Q960 had 367 false calls on 750 negatives versus 416 for Q1152, but it got zero of 375 clarification cases exactly right. False-call differences varied across seeds. Neither candidate is fit for unattended use. Retain Q1152 as selected. The controls were measured earlier, and the separate exploratory repeats do not constitute new independent holdout evidence.

The report ranks the remaining experiments by expected value. Weight sharing, the sliding window with a separate retrieval task, and the hybrid recurrence changes were deferred as prompt 12 asks for the smallest informative comparison. Prompts 13 and 14 are separate.

`python -m pytest tests -q` passed 54 in 6.85 s. `python -B -m unittest discover -s starter` passed six in 1.09 s. Two consecutive report rebuilds took 5.46 and 5.44 s, produced four byte-identical outputs and verified the original selection and model evidence. Checked all 18 report links and the 12 validation and 96 fixed-work rows including reused controls.

**Prompt 12 complete.** The next command verifies and rebuilds the comparison from saved measurements.

```sh
.venv/bin/python -m pBrain.ablation_report
```

# Project relocation · 25 December 2026

The measured project now lives in `~/src/pBrain` with a single Python package named `pBrain`. The original starter copy matched the downloaded pack. The starter and implementation archives are under `archives/`. Existing run IDs and checkpoint contents are unchanged. [Relocation details](LOCAL.md#relocated-study) describe the source digest checks.

The moved environment passed `python -m pip check`, 55 project tests and six starter tests. The dry run for the screen selected reuse for every model. `python -m pBrain compare --profile screen`, `python -m pBrain compare --profile confirm` and `python -m pBrain.ablation_report` all rebuilt successfully from the saved measurements. No training or test generation ran during relocation.

# Accuracy optimisation · mqa-accuracy-v1

The selected 12-layer MQA with FFN 1,152 is the unchanged control. The original validation measurements for seeds 17, 29 and 43 verified against the frozen selection. They show 1,939/3,000 exact responses and 416/750 false calls, including only 11/375 correct clarifications. The hypothesis is that the narrow training wording lets the model predict actions from phrasing without checking all required details.

Before the candidate runs, fix deterministic variations of the training prompts only. Re-express complete, missing-detail and unsupported commands with different word order, action synonyms and wrappers. Retain the targets, tokeniser, input ID order by original training row, response supervision, architecture, optimiser schedule and greedy CPU scoring. Input token counts can change. Start from scratch with the same three seeds. Require higher mean exact, an improvement for every seed and no pooled increase in false calls. No evaluation on the released test set. Use a separately authored set of synthetic requests only as a supplemental check after freezing the candidates. No tuning on it.

Estimated from prior MQA runs, allow seven minutes and 1 GiB for the three candidates. The original study remains frozen. Run `.venv/bin/python -m pBrain.accuracy --resume` to materialise and check the three training views, train on MPS and score the full validation set.

### Supplemental evaluation plan

Before seeing candidate validation results, reserve seed 17 as the default example checkpoint if the improvement criterion passes. Report all three final checkpoints. The separate [fixture](tests/independent_commands.py) was authored by another model instance without access to the prompt datasets, predictions or candidate implementation. Its SHA-256 is `fd3a13355b1ca734d12ce1ce21bf9bb31f4190fc0cc0488bfa0893859aee0a0e`. The 160 unique prompts have 20 valid targets for each tool. Their normalised text has zero overlap with training, the three augmented passes and validation. Use this as a synthetic robustness check after selection. Human generalisation remains unmeasured.

### First result and refinement plan

The [first validation decision](runs/mqa-accuracy-v1/validation-decision.json) passed the primary rule. Exact matches rose from 1,939 to 2,182 across 3,000 predictions, with zero false calls. Correct actionable requests fell from 1,778 to 1,579 across 2,250 predictions. Keep this result and run one follow-up to reduce over-rejection. This second recipe is informed by the first validation results.

For mqa-accuracy-v2, insert short random letter sequences and neutral filler words into a deterministic subset of the original and rephrased training prompts. Vary distractors independently of intent and preserve argument text. The hypothesis is that unfamiliar fragments will become less useful evidence for refusing an action. Keep the same three seeds, model, batches, optimiser, step count, labels and evaluation. Run the same primary rule and compare the two eligible recipes by mean validation exact match, breaking a tie by total correct actions. Report actionable accuracy separately and flag any regression. Use seed 17 as the example. Freeze the selection before the independent check. No tuning on that check or the released test set.

Run `.venv/bin/python -m pBrain.refine --resume` followed by `.venv/bin/python -m pBrain.refine --review`. Allow about eight minutes and 1 GiB of disk.

### Selected accuracy recipe and independent check

The [frozen selection](runs/mqa-accuracy-check-v1/selection.json) chose v2. The original control and both training recipes use the [same MQA architecture](spec/mqa-overview.svg). The confirmation data, evaluation rules and original weights remain intact. The second recipe used 2,778,045 input tokens per seed against 2,155,056 for the control. Mean training time rose from 102.2 to 129.7 seconds per seed. Each training pass kept the same labels and batch order. Every expected argument was present across all 72,000 training prompts per recipe. Normalised prompt overlap with validation and the independent fixture was zero.

| Measure | Original MQA | Selected v2 |
|---|---:|---:|
| Validation exact, seed 17 | 649/1,000 | 896/1,000 |
| Validation exact, seed 29 | 659/1,000 | 885/1,000 |
| Validation exact, seed 43 | 631/1,000 | 902/1,000 |
| All validation actions correct | 1,778/2,250 | 2,016/2,250 |
| Validation false calls | 416/750 | 0/750 |
| Independent synthetic exact | 156/480 | 272/480 |
| Independent synthetic false calls | 50/120 | 31/120 |

The mean paired gain was 24.80 points on validation and 24.17 points on independent commands. The independent set has 160 distinct requests scored at each seed. Calendar actions regressed from 236 to 187 correct on validation and from two to zero on the independent set. Treat the selected weights as an experimental preview only. No human evaluation or further released-test evaluation ran.

The initial control journal recorded all 160 commands before a read-only SQLite URI error interrupted reconstruction. The [correction receipt](runs/mqa-accuracy-check-v1/reader-fix.json) binds the original plan, original and corrected readers, and the original committed journal. Resume reused those answers and generated only the other five sets. Replaying the six journals reproduced the results. All 61 project tests and six starter tests passed. The original and selected seed-17 preview commands both generated the expected kitchen lighting response.

See the [full comparison and per-seed weights](reports/mqa-accuracy/comparison.md), [independent evidence](runs/mqa-accuracy-check-v1/results.json) and [reproduction instructions](LOCAL.md#comparing-mqa-accuracy).

# Calendar accuracy and false calls · mqa-calendar-v3

The frozen control is the previously selected [v2 recipe](runs/mqa-accuracy-check-v1/selection.json) at seeds 17, 29 and 43. All three model digests, validation decisions and previous independent journals verified. Of 188 missed validation calendar requests, 162 received a request for clarification. The previous 160-request wording check showed 31 false calls in 120 negative attempts, versus zero in 750 validation negatives. Its findings informed this follow-up, so it now serves as a development stress set.

Fine-tune each matched parent with the same deterministic training corpus and independent seed shuffles. The extra 65,536 presentations include 15,360 replay examples, 28,672 complete commands, 14,336 examples with a detail missing and 7,168 unsupported operations. Reorder calendar fields and vary case and punctuation, including weekday capitalisation. Keep architecture, tokenizer, greedy decoding and scoring fixed. Use fresh AdamW state, 1,024 steps at batch 64, microbatch 8, 5% warm-up and cosine learning rate from 0.00024 to 0.000024. Use the three final checkpoints. Estimated from v2, allow 7 minutes for the three MPS fits, a further 3 minutes for fresh paired CPU evaluation and 1 GiB of disk.

Before measuring, require a validation exact improvement for each seed, higher pooled calendar accuracy on both known cohorts, zero validation false calls, higher pooled stress accuracy and fewer stress false calls. Freeze the decision before the separate synthetic challenge. Its only pre-evaluation uses are schema, length, balance and duplicate checks. Keep training and the original test split separate. No generated action is ever dispatched.

### V3 decision and follow-up

V3 passed all six criteria with 98.00% validation exact, all 375 calendar attempts correct, zero validation false calls and 7/120 false calls on the earlier wording check. On the separate 240-request challenge it scored 604/720 exact against 481/720, 180/180 calendar matches against 144/180 and 20/360 false calls against 83/360. The [v3 report](reports/mqa-calendar-v3/comparison.md) and saved journals remain fixed.

A separate [preview check](runs/mqa-calendar-v3/preview-checks.json) showed that every v3 seed turned a book club cancellation into a creation. The control clarified it. This motivated a distinct v4 experiment to distinguish verbs when every argument is present. The 240-request challenge is excluded from follow-up training, selection and scoring.

Start each of the three v4 fits from its v3 weights and keep the initial v2 weights as the comparison control. Use 6,144 matched action/unsupported pairs, 8,192 replay examples and 320 fresh AdamW updates with a 0.00016 peak. Regenerate whole pairs with a normalised collision against the two known cohorts or manual probes. Require the validation, calendar and stress improvements over v2, all nine manual probes correct, no additional stress false calls relative to v3, and at most one percentage point lower aggregate exact than v3 on either known cohort. Reserve a new 216-request challenge exclusively for evaluation after freezing this decision.

### Pre-challenge weight average

The full v4 update recovered all nine probes and reduced stress false calls from seven to three, but exact match fell by more than the allowed point relative to v3. V3 therefore remained selected. Before any scoring on the 216-request challenge, fix one within-seed intermediate candidate by averaging corresponding v3 and v4 tensors equally in FP32. It uses the exact same selection criteria and the original optimised v2 control. No additional training, change to the decoder or search over mixing weights. Freeze the outcome before measuring the new challenge. Reuse the six v2 journals on the two known sets. Measure v2, v4 and the final selection on the 216 new commands and keep each control observation once.

### Final selection and separate cancellation challenge

The within-seed midpoint achieved 97.10% validation exact and 83.96% on the earlier wording check. It missed the preview and wording criteria, so the [final decision](runs/mqa-intent-average/selection.json) retained v3. The decision was sealed before scoring the 216-request challenge. Three normalized duplicates were replaced before freezing. The final challenge is independent of both the v3 and v4 training corpora, the original training views, both known evaluation sets and the earlier 240-request challenge by normalized prompt text.

| Model | Validation exact | Final exact | New event exact | False calls | False calls on cancellation |
|---|---:|---:|---:|---:|---:|
| v2 control | 89.43% | 337/648 | 44/144 | 61/324 | 11/72 |
| v3 default | 98.00% | 529/648 | 141/144 | 61/324 | 26/72 |
| v4 alternative | 93.73% | 558/648 | 132/144 | 31/324 | 8/72 |

The final challenge has a higher proportion of calendar changes, cancellations and queries than the earlier sets. V3's reduction in false calls did not carry over to this distribution. V4 addressed the specific cancellation preview and reduced false calls on all three seeds, with a loss in event creation accuracy relative to v3. The CLI retains v3 as the default and offers v4 explicitly. All generated outputs are previews only. No training was adjusted after the final challenge.

In total the two local fine-tuning stages used 4,032 additional updates and about 539 seconds of MPS training across three seeds. The original v2 checkpoints were untouched. The CPU benchmarks used the same greedy decoder and one thread. All 72 project tests and six starter tests passed.

[Final comparison](reports/mqa-calendar/comparison.md) · [V4 cancellation results](reports/mqa-intent-v4/comparison.md) · [Reproduce or verify](LOCAL.md#calendar-intent-follow-up)

# V5 · Distinguishing calendar operations

The primary controls are the matched v4 exports for seeds 17, 29 and 43. Their training receipts, saved predictions and benchmark journals verified. V3 is a separate reference for calendar accuracy. The earlier validation, 160-request wording set and 216-request intent set are development data in this follow-up. The 216-request set had 31 false actions across seeds, 27 of them calendar creations. Of the 12 missed creations, eight were incorrectly declined. The 240-request v3 set is retired and the original released test is excluded.

Use 12,288 paired event examples with matched literal details and different operations, 4,096 incomplete events, 20,480 non-calendar examples and 16,384 replays of prior training examples. Each seed starts from its v4 weights with fresh AdamW state, 1,024 additional local MPS updates at batch 64, microbatch 8, peak 0.00020 and floor 0.000020. Keep the same architecture, tokenizer and raw greedy decoder. Use final weights only. Budget roughly seven minutes of training based on the earlier fits and a further three minutes for paired CPU scoring.

Require no decrease from v4 in total exact on each known set, no fewer validation event matches or more validation false calls, strictly more calendar matches and fewer false calls across the two wording sets, no increase in false calls on the 216-request check, and nine correct manual probes. Measure the gap to v3 independently. Freeze the decision before scoring a new 360-request challenge written by a separate model instance without access to the project. Use it only for duplicate and label checks before selection. Do not tune after the new challenge.

## V5 first pass and follow-up decision

V5 passed its fixed development criteria. On validation it scored 2,874/3,000 overall with all 375 events correct and no false calls. On wording it scored 392/480, including 53/60 events, with 1/120 false calls. On intent it scored 596/648, including 134/144 events, with 3/324 false calls. The original [decision](runs/mqa-operations-v5/selection.json) is preserved. Across the two wording sets, 11 of 17 missed events were incorrectly declined. The other six involved errors copying the title in informal, title-first requests. Two seeds lost a large group of valid shopping requests.

Before measuring any model on the 360 reserved requests, try one additional 256-step continuation from each v5 export, using varied informal creation requests, corrections, contrasting operations, shopping contrasts and replay. Use only training slots and reject normalised evaluation duplicates. This is development informed by the earlier sets. Keep v4 as control and v3 as reference. Require all v5 gates against v4, strictly more pooled calendar matches than v5 across wording and intent without losing events on either, at most one extra false call per set versus v5 and no more than a one-point drop in overall exact match per set versus v5. Otherwise keep v5. Measure only the selected candidate, v4 and v3 on the unchanged challenge. Stop tuning after this decision.

## V5 final results

All three v5 exports and all three v5.1 continuations passed training, CPU/MPS parity and cache checks. The first pass took 418.5 seconds of MPS training. The second took 98.5 seconds. All six used the unchanged 10,098,944-parameter MQA, original tokenizer and greedy decoder. The matched v4 and v3 exports were preserved.

The [follow-up decision](runs/mqa-recovery-v5-1/selection.json) retained **v5**. V5.1 achieved 2,995/3,000 on validation, 60/60 calendar creations on wording and 141/144 creations on the earlier intent set. It failed the validation false-call criterion. Seed 43 supplied Tuesday for a request without a day. The selected v5 correctly asked for clarification on that request. V5.1 was excluded from the fresh challenge.

The [reserved challenge](runs/mqa-operations-v5/challenge-manifest.json) contains 360 unique synthetic prompts and 44 matched pairs. Nine duplicates were replaced before reservation. Normalised prompt overlap was zero across the checked training and evaluation sets, including the [additional training pass](runs/mqa-recovery-v5-1/challenge-manifest.json). The original released test split was excluded. After both decisions, all nine checkpoints were measured on the same fresh requests with one CPU thread. Model order rotated between seeds.

| Seed | Exact v4 → v5 out of 360 | Creations v3 / v4 / v5 out of 90 | False calls v4 → v5 out of 180 |
|---|---:|---:|---:|
| 17 | 316 → 329 | 88 / 87 / 87 | 22 → 7 |
| 29 | 314 → 333 | 87 / 86 / 86 | 25 → 7 |
| 43 | 323 → 336 | 86 / 88 / 89 | 20 → 7 |

Across seeds, exact match rose from 88.24% to 92.41%, calendar exact rose from 261/270 to 262/270, and false calls fell from 67/540 to 21/540. This is a 68.7% relative reduction. V5 prevented 52 earlier false calls but introduced six. False calls on cancellations fell from eight to zero across 120 attempts. Six errors on edits, four on calendar queries and eleven on other unsupported operations remain. On the two earlier wording sets, v5 still missed 11 more calendar creations than v3. Seed 43 also lost 35 validation matches against v4. V5 is the local preview default, with all earlier versions available explicitly. No model output was executed.

All 81 project tests and six starter tests passed. The [full comparison](reports/mqa-operations-v5/comparison.md) links the checkpoints, prediction journals and seed statistics. See the [local guide](LOCAL.md#v5-calendar-operations) for verification and resume commands.

# MQA pretraining v1 · pilot only · 25 December 2026

The selected model is the existing 12-block MQA with 10,098,944 parameters and tied weights. The [separate seed-17 profile](pretrain-v1.json) uses 256 positions, full-vocabulary causal loss and FP32 MPS. No instruction-trained weights were loaded. Only the command training split supplied 512 prompt/JSON pairs for fitting the new byte-level BPE. The existing command validation and test splits stayed closed. No command was executed.

Prepared and audited [the data cache](data/pretrain-v1/manifest.json) from the pinned TinyStories V2 release and the FineWeb-Edu sample-10BT training text. Exactly 140M and 60M training targets are ready. Each validation shard contains 100,096 targets. The [tokenizer](data/pretrain-v1/tokenizer.json) has 4,096 usable IDs and SHA-256 `eff9ab7e926e26ddebdd238b92b1a209765419d78df6dea2c70650ed12a64932`. The source URLs, revisions, licence identifiers, filtering, bytes, hashes and counts are in the manifest.

The disposable [pilot](runs/mqa-pretrain-v1-pilot/result.json) finished 60 updates on the 32 GiB Apple M6 using PyTorch 2.16.0 on macOS 27.2.1. The first 10 warmed the device. Updates 11–60 covered 640,000 targets in 18.353 s, or 34,871 targets/s. The process reached 533.2 MiB RSS during measurement, with sampled Metal live/driver allocations of 163.9/1,136.7 MiB. Weighted held-out loss fell from 8.3577 to 7.2177 nats. The real MPS recovery check had zero loss difference and a maximum weight difference of 1.86e-9. The [pilot export](runs/mqa-pretrain-v1-pilot/export/) reloaded in an independent CPU process with identical logits and greedy IDs. A second evaluation reproduced the validation losses.

The complete controller is implemented. The 200M job has **zero updates**, no active process and no final base model. The two larger budgets are estimates only. All 24 pretraining tests passed, including an isolated stop/resume fixture, checkpoint corruption rejection and export failure handling. No instruction tuning was started. The [pilot report](reports/mqa-pretrain-v1/pilot.md) records the timing assumptions and [local guide](LOCAL.md#mqa-pretraining) covers all commands.

Executed from the project root with the project venv. The initial fetch and FineWeb-Edu range cache were prepared separately before packing. The following public entry points reproduce or verify those stages.

```sh
.venv/bin/python -B -m pBrain pretrain prepare
.venv/bin/python -B -m pBrain pretrain verify
.venv/bin/python -B -m pBrain pretrain pilot
.venv/bin/python -B -m pBrain pretrain evaluate --pilot
.venv/bin/python -I -B runs/mqa-pretrain-v1-pilot/export/generate.py --verify
.venv/bin/python -B -m pytest -q tests/test_pretrain_*.py
.venv/bin/python -B -m pBrain pretrain status
```

The next command, left unexecuted in pilot-only mode, is `cd ~/src/pBrain && .venv/bin/python -B -m pBrain pretrain start`.

# MQA instruction tuning from 200M · 25 December 2026

The full [pretraining job](runs/mqa-pretrain-v1/summary.json) finished at 19:48 UK time. The last checkpoint was best across 35 validations with weighted loss 2.08509 nats and perplexity 8.04533. Its 200M targets comprised 140M TinyStories and 60M FineWeb-Edu. All exported tensors matched the final checkpoint. The [portable base](runs/mqa-pretrain-v1/export/) passed another fresh CPU replay before instruction tuning. All three original v5 exports and their journals verified. The continuation v5.1 is excluded as a control.

## Decision recorded before tuning

Compare the final checkpoints of the three new fits with v5 by seed, using 17, 29 and 43. All start from the same 200M model-only weights and frozen 4,096-entry BPE. Each fit starts with fresh AdamW state. Shuffle 163,840 short instructions with length grouping within shuffled windows, in 2,560 FP32 MPS updates of 64 examples, microbatch 16. Use 5% linear warm-up then cosine decay from 0.00045 to 0.000045. Train on responses and EOS only. The mixture includes original training prompts, varied views, calendar contrasts, incomplete creations and unsupported edits to existing timers, alarms and lists. Use no decoding filters or repair.

Preserve v5 and its original tokenizer. Require no loss of pooled validation exact or calendar matches and no added validation false calls. Across the earlier 160, 216 and 360 wording sets combined, require at least as many exact responses and calendar creations, strictly fewer false calls and all nine manual book-club preview cases correct. Freeze that decision before evaluating both models on 400 independently authored synthetic requests including 60 matched contrasts. Keep the original test split closed. No tuning on the fresh results and no automatic change to the v5 default. This comparison measures the complete recipe, including tokenizer and training mixture changes. The three seeds describe instruction ordering variation conditional on one pretrained parent.

## Measurements and decision

All three instruction fits completed locally on the M6. Seeds 17, 29 and 43 took 236.6, 236.3 and 234.9 seconds of training respectively, a combined 11 min 48 s. The largest sampled MPS driver allocation was 1,617.7 MiB. Every model-only export matched all of its checkpoint tensors. CPU full and cached logits agreed with the saved GPU probe within tolerance. The [plan](runs/mqa-instruct-v1/plan.json) records the pretrained parent, instruction schedules, source hashes, v5 comparisons and training mixture. The [report](reports/mqa-instruct-v1/comparison.md) includes the per-seed results, failures and [raw counts](reports/mqa-instruct-v1/summary.json).

The [development decision](runs/mqa-instruct-v1/selection.json) retained **MQA v5** before the fresh evaluation. Across the 1,000 validation requests per seed, exact responses rose from 2,874 to 2,993 out of 3,000, and both models got all 375 event creations right. Validation false calls increased from 0 to 7 out of 750. All seven came from seed 29 choosing the kitchen for brightness requests without a room. Across the three earlier wording sets, calendar accuracy rose from 449 to 462 out of 474 and false calls fell from 25 to 8 out of 984. The tuned model passed all nine preview probes. These comparisons used the original v5 journals after verification and rescoring.

### New 400-request evaluation

The same 400 independently written synthetic requests went to each model at each seed in six new single-thread CPU runs. The numbers below go from v5 to the instruction-tuned model.

| Seed | Exact / 400 | Created correctly / 100 | False calls / 200 |
|---|---:|---:|---:|
| 17 | 339 → 365 | 90 → 92 | 14 → 7 |
| 29 | 350 → 360 | 93 → 90 | 13 → 10 |
| 43 | 341 → 357 | 92 → 90 | 16 → 8 |
| All | 1,030 → 1,082 | 275 → 272 | 43 → 25 |

False calls fell 41.9% relative to v5. The tuned model prevented 33 and introduced 15. On unsupported calendar operations alone, edits improved from 8 to 4 false calls and questions from 12 to 6, while cancellations worsened from 3 to 5. Both sides of the same-event contrasts were correct on 160/180 attempts, up from 156/180. The model refused all 28 missed creations as unsupported. It never supplied incorrect fields on a correctly identified creation. Mean per-seed CPU throughput fell from 64.5 to 52.3 exact answers per second. The [chart](reports/mqa-instruct-v1/comparison.svg) shows the pooled comparison.

Keep v5 as the default and the tuned models available for [local inspection](LOCAL.md#instruction-tuning-after-200m-tokens). All three shared one pretrained parent. Tokenization and the training mixture also changed, so these observations cannot isolate a pretraining effect. The evaluation covers a restricted command schema with 24 event titles. No generated action was executed. No new tuning used the fresh challenge. A follow-up should target missing locations, varied affirmative booking requests and cancellation phrasing with a new independent holdout.

The full local suite passed 126 tests and five subtests. The checks replayed all seven request categories for each of the three exported models. The original command test split remained sealed.

# MQA instruction follow-up · 25 December 2026

## Design recorded before continued training

Treat the three [instruction v1 checkpoints](runs/mqa-instruct-v1/) as the paired controls and the original MQA v5 as a secondary reference. All three prior exports passed their training, development and benchmark verification again. Use seeds 17, 29 and 43 with each fit initialized from its matching v1 export. Keep the 4,096-entry tokenizer and response-only loss. Run 1,024 updates per seed with fresh AdamW, FP32 MPS, batch 64, microbatch 16, 5% warm-up and cosine decay from 0.000105 to 0.0000105. Use 32,768 distinct prior examples and 32,768 additional examples including matched event creation and unsupported operations, incomplete calendar commands, missing room and other missing fields. Do not change decoding or execute any actions.

Use the three final checkpoints. Compare pooled paired counts against instruction v1. Require no loss of validation exact or event matches, zero validation false calls and all nine preview checks. Across the four earlier wording sets combined require more exact creations, no loss of overall exact matches, no increase in false calls and no loss of exact clarifications. Require fewer cancellation false calls across the three sets with labeled cancellations. Freeze selection before measuring the new 480 requests. Keep the v5 default and all prior runs intact.

The previous 400-request evaluation is now development evidence. Check exact normalized prompt exclusion on all development sets and on an independently written 480-request evaluation with 80 same-event pairs. Score exact event creation, cancellation rejection, clarification and unintended actions separately. Cancellation is outside the supported tool schema. It should yield `unsupported`. A missing required field in a supported request should yield `clarify`. Keep the original test split sealed.

## Follow-up results

The three FP32 MPS continuations completed in 86.85, 85.49 and 90.34 seconds, 4 min 23 s combined. The [frozen development decision](runs/mqa-intent-repair-v2/selection.json) passed all nine checks. All 3,000 validation attempts were exact. Seed 29 corrected all seven missing-room cases. On four earlier wording sets, exact creations rose from 734 to 768 out of 774 and clarifications from 552 to 561 out of 564. False calls fell from 33 to 13 out of 1,584. Cancellations triggered no calls in 312 attempts, down from five.

### Independent 480-request evaluation

Three seeds each answered the same fresh requests. The [full report](reports/mqa-intent-repair-v2/comparison.md) gives exact response rates, per-seed results, remaining errors, timing and links to the three model exports. The [chart](reports/mqa-intent-repair-v2/comparison.svg) compares the paired instruction runs. Each model used its own original tokenizer.

| Metric | MQA v5 | Instruction v1 | Instruction v2 |
|---|---:|---:|---:|
| All exact | 1258/1440 | 1337/1440 | 1376/1440 |
| Exact creations | 292/360 | 335/360 | 347/360 |
| Cancel or delete rejected | 238/240 | 240/240 | 239/240 |
| Clarifications | 342/360 | 327/360 | 346/360 |
| Clarifications for incomplete events | 180/180 | 165/180 | 180/180 |
| All false calls | 42/900 | 17/900 | 18/900 |

V2 fixed 13 previously missed creations and lost one. All 13 remaining creation errors were refusals. For incomplete requests v2 reduced false calls from five to one. It introduced five actions on unsupported calendar operations, including one cancellation, two edits and two questions. On seed 17, “I need choir called off for Saturday at 18:45.” produced an event creation. The 14 false calls on edits were the largest remaining error category. A creation request and a change to an existing event can still be confused.

Use v2 for further supervised experimentation. The default preview remains MQA v5. The optional [question display](pBrain/intent_repair_questions.py) turns a valid `clarify` response into a follow-up using the supported vocabulary. It is excluded from scoring. The model passed the original decision criteria, but the fresh results do not show fewer false calls than v1. The 480 prompts are now prior evidence. Any further comparison needs a new holdout. No calendar actions were executed.

The complete local suite passed 172 tests and five subtests, including tensor equality, cache parity and greedy CPU replay on all seven categories for each seed. The preview returned “What time should I use?” and “Which room do you mean?” for missing time and room details.

# MQA Instruction v3 · 25 December 2026

## Comparison registered before training

Use the exact [Instruction v2](runs/mqa-intent-repair-v2/) model from each of seeds 17, 29 and 43 as its own control and initialization. The three exports, frozen selection and earlier prediction journals passed verification. Twelve of the 14 false calls on edits in the last 480-request evaluation were guest-list changes. Treat those requests and all earlier evaluations as development data only.

Each seed receives 24,576 v2 replay examples plus 12,288 paired contrasts with event arguments drawn from the original training partition. Pair an affirmative booking with an edit (9,216), cancellation (1,024), query (1,024) or incomplete creation (1,024). Train the same 10,098,944-parameter model with the same 4,096-entry tokenizer and response-only loss. Use fresh AdamW state, 768 FP32 MPS updates of 64 examples, microbatch 16, 5% warm-up and cosine decay from 0.000080 to 0.000008. Keep raw greedy decoding, the existing schema and the sealed original command test split. An edit is unsupported and should never trigger an action.

Compare all three final checkpoints with their seed-matched Instruction v2 controls. Preserve validation exact and calendar matches with zero validation false calls. Across the five previous wording sets combined require no loss of exact creations or overall exact matches and strictly fewer false calls. Across the four sets with labeled edits require fewer calls on modifications and no increase on cancellations. Require all nine book-club probes. Freeze this development decision before the 600 fresh requests. Retain the existing preview default and do not tune on the new evaluation.

Run both models locally on the new evaluation after selection. It includes 180 legitimate creations and 180 edit requests per seed, with 120 matched creation/edit pairs. Use all attempts for rates and report the same-request changes and per-seed results separately.

## Development-only adjustment

The first pass (v3a, stored under `mqa-instruction-v3`) passed all validation checks and reduced false calls on the five previous wording sets from 31 to 7. It missed the booking criterion with 1,089 correct versus 1,115 for v2. Overall exact responses fell from 4,666 to 4,658. This [decision](runs/mqa-instruction-v3/selection.json) excludes the first pass from the fresh trial. No inference has run on the reserved 600 prompts.

Use the same criteria and the same v2 control for a shorter second pass (v3b). Initialize again directly from each v2 checkpoint, use 512 updates, peak learning rate 0.000055 decaying to 0.0000055. Use 16,384 v2 replay examples, 6,144 pairs sampled from the first pass and 4,096 additional new bookings expressed indirectly or with the operation after the details. Earlier results informed these wording families. Exclude all exact normalized evaluation prompts again. Freeze this second decision before scoring v2 and v3b on the reserved evaluation, regardless of the development outcome. No subsequent fitting on the new results.

## Instruction v3b results

Across the three seeds, the first pass took 215.82 seconds of training and the shorter pass took 145.04 seconds. Both used the original seed-matched v2 exports. The [second decision](runs/mqa-instruction-v3b/selection.json) passed eight of nine checks. On the five earlier wording sets v3b reduced false calls from 31 to 10 out of 2,484, including a reduction from 19 to zero on 324 edits. Correct bookings rose from 1,115 to 1,130 of 1,134. The validation set was 2,999/3,000 versus v2's 3,000/3,000. One valid guest-room heating request was refused on seed 43. This failed the validation preservation check, so the development selection retained v2. Both models had 375/375 exact validation creations and no validation false calls. No default changed.

### Fresh evaluation of bookings and edits

The [full comparison](reports/mqa-instruction-v3b/comparison.md) and [chart](reports/mqa-instruction-v3b/comparison.svg) cover 600 new synthetic requests measured on both models at seeds 17, 29 and 43. This mix contains 180 modifications per seed. Do not compare its overall rates with those of the earlier 480-request mix.

| Metric | Instruction v2 | Instruction v3b |
|---|---:|---:|
| Exact overall | 1,497/1,800 | 1,638/1,800 |
| Exact creations | 499/540 | 502/540 |
| Correctly rejected edits | 328/540 | 461/540 |
| Edits misread as new bookings | 119/540 | 28/540 |
| All false calls on edits | 127/540 | 32/540 |
| Total false calls | 133/1,080 | 40/1,080 |
| Both booking and edit correct on paired requests | 216/360 | 313/360 |

Bookings held steady or improved on each seed. V3b prevented 95 false calls and introduced two, both on calendar questions. It rejected all 144 cancellations. Guest-list false calls fell from 21 to zero out of 75. Title changes still caused 18 of the remaining 32 false calls on modifications. Keep predictions under human review. The fresh prompts were never used to tune either pass.

All 206 tests and five subtests passed. Checkpoint tensors matched the model-only exports for all six new fits. Cached CPU replay reproduced saved predictions in all seven request categories for the three v3b exports. The [preview guide](LOCAL.md#instruction-v3-bookings-and-edits) illustrates the guest-list case. No actions were executed.
