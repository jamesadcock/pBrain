# MQA accuracy experiments

**Rephrasing + noise (v2)** reached **89.43%** validation exact match, up **24.80 percentage points** from 64.63%. On independent synthetic commands, exact match rose from 32.50% to **56.67%**.

**Calendar events regressed.** Correct calendar actions fell from 236 to 187 out of 375 validation attempts. The selected checkpoints handled 0/60 independent calendar attempts correctly and emitted 31/120 false calls across all independent no-action requests. Keep these models in preview mode.

## Validation

All three seeds answered the same 1,000 requests. Counts pool predictions across seeds. Each request has one expected JSON object. Exact match requires EOS, a valid schema, the right tool and every argument. False calls count valid actions on requests that require clarification or refusal. A malformed answer can avoid a false call and still fail exact match.

| Training | Exact match | Seed SD (pp) | Correct actions | False calls | Valid schema |
|---|---:|---:|---:|---:|---:|
| Original MQA | 1,939/3,000 (64.63%) | 1.42 | 1,778/2,250 (79.02%) | 416/750 (55.47%) | 90.17% |
| Rephrasing (v1) | 2,182/3,000 (72.73%) | 5.63 | 1,579/2,250 (70.18%) | 0/750 (0.00%) | 94.40% |
| Rephrasing + noise (v2) | 2,683/3,000 (89.43%) | 0.86 | 2,016/2,250 (89.60%) | 0/750 (0.00%) | 99.60% |

### Paired changes by seed

| Recipe | Seed | Control | Candidate | Gain (pp) | Newly correct | Newly wrong | False calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 17 | 649 | 701 | +5.20 | 269 | 217 | 112 → 0 |
| v1 | 29 | 659 | 689 | +3.00 | 241 | 211 | 128 → 0 |
| v1 | 43 | 631 | 792 | +16.10 | 219 | 58 | 176 → 0 |
| v2 | 17 | 649 | 896 | +24.70 | 305 | 58 | 112 → 0 |
| v2 | 29 | 659 | 885 | +22.60 | 303 | 77 | 128 → 0 |
| v2 | 43 | 631 | 902 | +27.10 | 284 | 13 | 176 → 0 |

Across the three matched seeds the selected gain was +24.80 ± 2.25 points (sample SD). The score distribution measures seed variation on a common set of prompts. It does not quantify uncertainty on new language.

## Independent synthetic check

A separate model instance wrote 20 commands per label without the training prompts, validation examples, model code or predictions. The fixture was frozen before selection. It had no normalized matches with the training data, selected prompt variants or validation. The three control and three selected checkpoints each answered all 160 requests once.

| Training | Exact match | Seed SD (pp) | Correct actions | False calls | Valid schema |
|---|---:|---:|---:|---:|---:|
| Original MQA | 156/480 (32.50%) | 9.01 | 122/360 (33.89%) | 50/120 (41.67%) | 74.58% |
| Rephrasing + noise (v2) | 272/480 (56.67%) | 4.52 | 195/360 (54.17%) | 31/120 (25.83%) | 98.96% |

| Seed | Control | Selected | Gain (pp) | Newly correct | Newly wrong | False calls |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 64/160 | 99/160 | +21.88 | 39 | 4 | 16 → 6 |
| 29 | 56/160 | 86/160 | +18.75 | 41 | 11 | 14 → 11 |
| 43 | 36/160 | 87/160 | +31.88 | 52 | 1 | 20 → 14 |

## Correct responses by tool

| Tool | Control /375 | v1 /375 | v2 /375 | Independent control /60 | Independent selected /60 |
|---|---:|---:|---:|---:|---:|
| `set_timer` | 363 | 374 | 373 | 46 | 49 |
| `set_light` | 360 | 296 | 375 | 32 | 51 |
| `set_heat` | 332 | 353 | 375 | 16 | 35 |
| `add_event` | 236 | 38 | 187 | 2 | 0 |
| `set_alarm` | 200 | 375 | 375 | 1 | 6 |
| `add_item` | 287 | 143 | 331 | 25 | 54 |
| `clarify` | 11 | 228 | 300 | 3 | 37 |
| `unsupported` | 150 | 375 | 367 | 31 | 40 |

## Cost

The training examples, number of steps and response tokens were fixed. Longer prompts increase training work. Each latency column averages the three seeds’ one-thread CPU request percentiles. Output lengths vary. Training times are for one seed on MPS. The original measurements were reused, so small speed differences can reflect machine load.

| Training | Input tokens per seed | Train (s) | Loss (nats) | p50 (ms) | p95 (ms) | Correct/s |
|---|---:|---:|---:|---:|---:|---:|
| Original MQA | 2,155,056 | 102.2 | 0.2522 | 15.22 | 20.95 | 41.54 |
| Rephrasing (v1) | 2,221,030 | 108.1 | 0.1335 | 13.69 | 20.45 | 58.57 |
| Rephrasing + noise (v2) | 2,778,045 | 129.7 | 0.0366 | 14.97 | 20.51 | 69.04 |

## Method and limits

The [MQA decoder](../../spec/mqa-overview.svg) has 12 blocks, four queries per key/value head, width 256 and a 1,152-wide feed-forward layer. All variants use 10,098,944 parameters, a tied embedding and the same tokenizer. Training used seeds 17, 29 and 43 with 1,125 updates, 72,000 examples and 1,234,029 supervised tokens per seed. The audit matched batch order, learning rates, label counts, precision and final checkpoints. Generation used one FP32 CPU thread and a greedy 64-token limit with no output correction.

The [first recipe](../../pBrain/variation.py) varies wording and order during training. It improved overall validation accuracy but rejected more valid actions. The [second recipe](../../pBrain/refine.py) added random letter sequences and filler words to training prompts. Its design used the first validation results. Both recipes kept the same targets. Candidates had to improve each seed and avoid increasing pooled false calls. The highest mean validation exact match won, with correct actions as a tie-breaker.

The original released test split was left alone. The independent check uses synthetic requests and the same limited argument vocabulary. Human requests and deployment safety remain unmeasured. No generated actions were executed.

## Evidence

The first control journal was complete when its read-only SQLite connection failed. The [reader correction](../../runs/mqa-accuracy-check-v1/reader-fix.json) pins the original plan, both reader versions and the unchanged journal. All 160 answers were reused. The audit verified the six journals without regenerating any requests.

[Validation v1](../../runs/mqa-accuracy-v1/validation-decision.json) · [Validation v2](../../runs/mqa-accuracy-v2/validation-decision.json) · [Selection](../../runs/mqa-accuracy-check-v1/selection.json) · [Independent results](../../runs/mqa-accuracy-check-v1/results.json) · [Machine-readable summary](summary.json)

Seed 17 was designated in advance for examples. All three selected weight files are available locally.

[Seed 17](../../runs/mqa-accuracy-v2/mqa-views-17-mps/model.pt) · [Seed 29](../../runs/mqa-accuracy-v2/mqa-views-29-mps/model.pt) · [Seed 43](../../runs/mqa-accuracy-v2/mqa-views-43-mps/model.pt)
