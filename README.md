# pBrain

A local language-model experiment for turning short English requests into precise structured actions, clarification requests or refusals. Generated actions are never executed.

## Try the model

[**Download pBrain on Hugging Face**](https://huggingface.co/jamesadcock/pBrain) · [Run the CPU preview](hub/model_card.md#try-it-locally) · [Benchmark results](reports/mqa-instruction-v3b/comparison.md)

The public release is **MQA Instruction v3b, seed 29**. It includes 40.4 MB of FP32 SafeTensors weights, the matching tokenizer and a standalone Python preview. You can try it without signing in or training a model.

We chose this experimental checkpoint after comparing three seeds. It answered 550 of 600 synthetic requests exactly and proposed an unwanted action on 7 of 360 requests that required none. Review each proposal before acting on it.

## Start here

Open `~/src/pBrain` as the project root. The Python package is [pBrain/](pBrain/). The measured project already includes its environment, data and checkpoints. For a fresh checkout, follow [the setup guide](LOCAL.md).

```sh
cd ~/src/pBrain
source .venv/bin/activate
python -m pBrain --help
python -m pytest tests -q
python -m pBrain compare --profile confirm
```

The last command rebuilds the comparison from stored measurements. The held-out evaluation is complete. Use validation for further experiments.

## Local pretraining

The [full 200M-token run](runs/mqa-pretrain-v1/summary.json) finished on the MacBook in 2 h 26 min. Step 15,625 was best, with weighted validation loss **2.08509** and perplexity **8.045**. The [verified base export](runs/mqa-pretrain-v1/export/) includes the frozen 4,096-entry tokenizer. The [MacBook pilot](reports/mqa-pretrain-v1/pilot.md) was a separate disposable run.

[Prepare and run](LOCAL.md#mqa-pretraining) · [Profile](pretrain-v1.json) · [Data manifest](data/pretrain-v1/manifest.json) · [Pilot measurements](runs/mqa-pretrain-v1-pilot/result.json) · [Pipeline](pBrain/pretrain.py)

## Selected MQA architecture

![pBrain decoder with four query heads sharing one key and one value head per layer](spec/mqa-overview.svg)

Each of the 12 blocks keeps its own key and value cache. The four queries read that cache independently, then the model joins the four 64-dimensional results. At 128 tokens the complete FP32 cache uses 0.75 MiB for one request.

[Overview PNG](spec/mqa-overview.png) · [Editable SVG](spec/mqa-overview.svg) · [Detailed block diagram](spec/mqa-architecture.svg) · [Attention implementation](pBrain/query.py)

## Project map

| What to open | Files |
|---|---|
| Model and layers | [Dense Transformer](pBrain/model.py), [mixed stacks](pBrain/stack.py), [multi-query attention](pBrain/query.py), [Mamba-2](pBrain/ssm.py), [gated convolution](pBrain/conv.py) |
| Layer order and widths | [Experiment configuration](experiment.json), [shared four-tap filter](pBrain/local.py) |
| Base pretraining | [Data preparation](pBrain/pretrain_data.py), [FineWeb stream](pBrain/pretrain_fineweb.py), [engine](pBrain/pretrain_engine.py), [checkpoint and pilot](pBrain/pretrain_runtime.py), [full run](pBrain/pretrain_run.py), [portable export](pBrain/pretrain_export.py) |
| Instruction tuning after 200M | [Examples](pBrain/instruction_data.py), [training](pBrain/instruction_train.py), [holdout](pBrain/instruction_holdout.py), [benchmark](pBrain/instruction_bench.py), [decision](pBrain/instruction_select.py), [report](pBrain/instruction_report.py), [preview](pBrain/instruction_predict.py), [local commands](LOCAL.md#instruction-tuning-after-200m-tokens) |
| Calendar and clarification follow-up | [Training mixture](pBrain/intent_repair_data.py), [continuation](pBrain/intent_repair_train.py), [benchmark](pBrain/intent_repair_bench.py), [selection](pBrain/intent_repair_select.py), [preview](pBrain/intent_repair_predict.py), [results](reports/mqa-intent-repair-v2/comparison.md) |
| Booking and edit comparison | [First mixture](pBrain/edit_data.py), [shorter pass](pBrain/booking_data.py), [training](pBrain/booking_train.py), [benchmark](pBrain/booking_bench.py), [selection](pBrain/booking_select.py), [preview](pBrain/booking_predict.py), [report](pBrain/edit_report.py) |
| Training and evaluation | [Training loop](pBrain/train.py), [frozen data](pBrain/data.py), [CPU benchmarks](pBrain/bench.py) |
| Screen comparison | [Suite](pBrain/suite.py), [audit](pBrain/audit.py), [report](pBrain/screen.py) |
| Three-seed confirmation | [Trial plan and selection](pBrain/confirm.py), [training and evaluation workers](pBrain/confirm_eval.py), [report builder](pBrain/confirmed.py), [safeguard tests](tests/test_confirm.py) |
| Commands and checks | [CLI](pBrain/__main__.py), [pipeline](pBrain/pipeline.py), [tests](tests/) |
| Local results | [Run log](LAB.md), [control](reports/control.md), [screen](reports/screen.md), [CSV](reports/screen.csv), [setup](LOCAL.md) |
| Confirmation results | [Comparison](reports/confirmed.md), [chart](reports/confirmed.svg), [per-seed results](reports/confirmed.csv), [paired statistics](reports/confirmed.json), [frozen decision](reports/frozen-selection.json) |
| Prompt 12 · MQA ablation | [Results](reports/mqa-ffn-v1/ablation.md), [validation CSV](reports/mqa-ffn-v1/validation.csv), [screen](pBrain/ablate.py), [exploratory repeats](pBrain/ablate_repeat.py), [report code](pBrain/ablation_report.py), [tests](tests/test_ablate.py) |
| MQA accuracy | [Results and weights](reports/mqa-accuracy/comparison.md), [training](pBrain/accuracy.py), [second recipe](pBrain/refine.py), [selection](pBrain/accuracy_select.py), [independent check](pBrain/accuracy_check.py), [local preview](pBrain/predict.py) |
| Earlier calendar experiments | [v3 and v4 results](reports/mqa-calendar/comparison.md), [v3](reports/mqa-calendar-v3/comparison.md), [v4](reports/mqa-intent-v4/comparison.md), [training](pBrain/event_train.py), [paired operation training](pBrain/intent_train.py), [local commands](LOCAL.md#calendar-intent-follow-up) |
| MQA v5 and v5.1 | [Results](reports/mqa-operations-v5/comparison.md), [chart](reports/mqa-operations-v5/comparison.svg), [training examples](pBrain/operation_data.py), [v5 training](pBrain/operation_train.py), [continuation](pBrain/recovery_train.py), [selection](pBrain/recovery_select.py), [benchmark](pBrain/operation_bench.py), [commands](LOCAL.md#v5-calendar-operations) |
| Experiment design | [Master prompt](START.md), [runbook](RUNBOOK.md), [numbered prompts](prompts/), [architecture](spec/architecture.md), [measurement protocol](spec/protocol.md) |
| Offline data | [Data guide](starter/DATA.md), [generator](starter/make_data.py), [scorer](starter/score.py), frozen inputs under `data/commands-v1/` |
| Local artefacts | [Checkpoints and receipts](runs/), [reports](reports/), [source ZIP](archives/pBrain-source.zip), [starter ZIP](archives/pBrain-starter.zip) |

The source archive contains the implementation, tests and documentation. The starter archive contains the original experiment instructions and utilities with updated names. Both exclude the virtual environment, generated data, trained checkpoints and results.

## Current results

[Instruction v3b](reports/mqa-instruction-v3b/comparison.md) reduced edits mistaken for new bookings from **119 to 28 out of 540** versus its Instruction v2 control. Correct creations rose from 499 to 502 out of 540. All false calls fell from 133 to 40 out of 1,080 across 600 fresh synthetic prompts repeated at three seeds. V2 remains selected under the development criteria because v3b missed one heating request on validation. The default MQA v5 command preview is unchanged. [Compare the two instruction models locally](LOCAL.md#instruction-v3-bookings-and-edits).

### Instruction v2 and earlier trials

[Instruction v2](reports/mqa-intent-repair-v2/comparison.md) recovered 12 more event creations and correctly requested details on all 180 incomplete calendar attempts in the new three-seed evaluation. It correctly rejected 239/240 cancellations. Overall exact match improved from 92.85% to 95.56% against instruction v1, while false calls rose from 17 to 18 out of 900. Review every response before acting on it. The [optional local preview](LOCAL.md#calendar-and-clarification-follow-up) can display a follow-up question when the model returns `clarify`.

### First instruction run

[Instruction tuning after 200M tokens](reports/mqa-instruct-v1/comparison.md) improved overall exact match from **85.83% to 90.17%** on 400 new synthetic requests answered by each of three seeds. False calls fell from **43 to 25 out of 600**, while exact calendar creation slipped from **275 to 272 out of 300**. Seed 29 also guessed a room on seven incomplete validation requests, so the experiment retained v5 as the default. Review the [chart](reports/mqa-instruct-v1/comparison.svg), [per-seed results](reports/mqa-instruct-v1/summary.json) and [local preview commands](LOCAL.md#instruction-tuning-after-200m-tokens).

### MQA v5 control

[MQA v5](reports/mqa-operations-v5/comparison.md) is the default for local previews. Starting from the matched v4 controls, it cut false calls from **67 to 21 out of 540** on 360 fresh synthetic requests answered by each of three seeds. Calendar creation was correct on 262/270 attempts, compared with 261/270 for both v4 and v3. Overall exact match rose from 88.24% to 92.41%. Cancellations caused zero false calls in 120 attempts.

On the earlier 216-request intent set, v5 reduced false calls from 31/324 to 3/324, but its 134/144 correct creations still trailed v3’s 141/144. The v5.1 follow-up reached 141/144 but invented a missing day in one validation response. It missed the zero-false-call criterion and was excluded from the fresh comparison.

Use [local previews](LOCAL.md#v5-calendar-operations) to compare `--v3`, `--v4`, `--v5` and `--v5-1`. Unsupported requests for changes and lookups can still produce incorrect actions. Keep all responses under human review.

### Earlier results

[Calendar fine-tuning](reports/mqa-calendar/comparison.md) raised validation exact match from 89.43% to 98.00% for v3. V4 improved handling of cancellations but lost calendar accuracy on the earlier intent challenge.

[MQA with a 1,152-wide feed-forward layer](reports/confirmed.md) won validation on all three seeds. The [width ablation](reports/mqa-ffn-v1/ablation.md) measured the accuracy and memory trade-off for a smaller variant. False-call rates remain too high for unattended use.

[Retraining the selected MQA](reports/mqa-accuracy/comparison.md) with varied wording and extra filler improved average exact match from **64.63% to 89.43%** across three validation seeds. On 160 independent synthetic commands it rose from **32.50% to 56.67%**. The new weights still miss calendar events and make false calls. Use the [local preview](LOCAL.md#comparing-mqa-accuracy) to compare predictions safely.

## The five runs

| Stage | Model | Parameters | FP32 cache at 128 | FP32 cache at 2,048 |
|---|---|---:|---:|---:|
| Control | Dense Transformer, full multi-head attention | 10,098,944 | 3.000 MiB | 48.000 MiB |
| 1 | Multi-query Transformer | 10,098,944 | 0.750 MiB | 12.000 MiB |
| 2 | Mamba-2 mixers with a common MLP | 10,164,512 | 0.829 MiB | 0.829 MiB |
| 3 | Gated convolutions + multi-query attention | 10,108,160 | 0.214 MiB | 3.026 MiB |
| 4 | Gated convolutions + Mamba-2 + multi-query attention | 10,121,480 | 0.412 MiB | 3.225 MiB |

These are analytical values at batch one. Cache excludes weights, reserved space and the runtime. In this design MQA needs slightly less cache than Mamba-2 at 128 tokens. At 2,048 the ordering reverses. The experiment measures whether either advantage matters for a correct, completed request. Long prompts are performance stress tests only.

## What counts as useful?

An input such as “set the kitchen lights to 35%” should produce

```json
{"tool":"set_light","args":{"percent":35,"room":"kitchen"}}
```

“Set the lights to 35%” lacks a room. It should produce `{"tool":"clarify","args":{}}`. The benchmark never operates a real device. Answers must have the right tool and every argument. The generator makes 24,000 training, 1,000 validation and 1,000 test examples from separate wording families. The same slot values can recur. This is deliberately a narrow language task. Assess generalisation separately on independently written requests.

## Cost and outputs

| Mode | Work | Result |
|---|---|---|
| `smoke` | Small correctness runs, plus a real-shape training step | Setup, tests and verified training path |
| `control` | One seed, one epoch, 375 optimiser updates | `reports/control.md` |
| `screen` | Five models including that control, 1,875 total updates | `reports/screen.md`, CSV and raw measurements |
| `confirm` | Five models × three fresh seeds × three epochs, 16,875 new updates | `reports/confirmed.md` plus frozen test results |

Screening uses the same 200 validation commands for generation, all 1,000 for validation loss, one- and two-thread CPU speed tests and a separate end-to-end single-thread request test. Confirmation uses all validation commands. Time is estimated from the Mac's measured pilots. A screen is an inexpensive way to expose failures and trade-offs before long runs.

**Further experiments** — request one at a time

- [12 · Ablations](prompts/12-ablate.md) separates head sharing from FFN width, measures recurrence and tests bounded attention or weight sharing.
- [13 · Shrinking](prompts/13-shrink.md) covers smaller students, distillation, packed quantisation and optional ternary training.
- [14 · Native deployment](prompts/14-native.md) covers a small Zig CPU runtime, numerical checks, ARM optimisation and device measurements.

