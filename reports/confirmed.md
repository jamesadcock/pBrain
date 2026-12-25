# pBrain · Three-seed confirmation

**Validation selected mqa.** Its exact rate averaged 64.63 ± 1.42% on validation and 66.77 ± 6.73% on the sealed test. On test, it produced actionable calls on 55.07 ± 2.72% of requests requiring clarification or refusal. The false calls and argument mistakes make unattended use unsafe.

At one CPU thread, the selected model averaged 41.54 ± 1.56 exact validation requests/s, with a mean of seed medians of 15.22 ± 0.29 ms and peak process RSS of 330.69 ± 0.10 MiB. The same model was selected at all three seeds.

Compared with dense, the paired test difference was 8.80 ± 5.77 percentage points. Across seeds, mqa scored between 61.7% and 74.4% exact. All three initialisations failed on the same 221 test prompts.

[Per-run CSV](confirmed.csv) · [Statistics and paired differences](confirmed.json) · [Training CSV](confirmed-training.csv) · [Fixed-work CSV](confirmed-fixed.csv) · [Frozen selection](frozen-selection.json) · [Final receipts](final-eval.json)

![Exact matches and false calls for all three seeds on validation and final test](confirmed.svg)

## Design and selection

Fifteen independent FP32 MPS runs on the 32 GiB Apple M6. Seeds 17, 29 and 43 each used the same three frozen shuffles across architectures. Every run started from fresh weights, with 72,000 example presentations, 1,234,029 supervised labels, 1,125 AdamW updates, a 57-step warmup and cosine decay. The screen checkpoints were excluded.

Recorded stage times include 31.3 minutes of training workers with setup, checkpointing and export, 0.6 minutes of teacher-forced validation, 4.3 minutes of validation requests, 5.0 minutes of fixed work and 4.2 minutes of final evaluation. These times exclude verification between workers. The training CSV also gives steady throughput after the first five updates and separate peaks for MPS live tensors and driver allocations sampled after each update.

At seeds 17, 29 and 43 the exact leaders were mqa, mqa, mqa, respectively. Applying the full rule gave mqa, mqa, mqa. The pooled exact leader was mqa. The eligible set contained mqa. The rule retained models within two percentage points of the leader's mean exact rate and no more than one point above its false-call rate. It then minimised pooled warm median latency, breaking ties by mean peak RSS and experiment order.

All values with ± are arithmetic means and sample standard deviations across three seeds. Seed-level rates use the same 1,000 requests per split, including 750 actions and 250 negatives. This is descriptive evidence, with only three initialisations and repeated prompts.

## Validation

These measurements alone determined selection. Warm request timing spans tokenisation, greedy decoding, detokenisation and strict parsing. Three warmups on training prompts, gold comparisons and disk writes are excluded. Correct/s divides exact responses by summed request time. Each process has one intra-op and one inter-op thread.

| Model | Exact % | Actions % | False calls % | JSON % | Valid schema % | p50 ms | p95 ms | Correct/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 54.87 ± 2.85 | 65.60 ± 2.53 | 49.60 ± 5.64 | 99.40 ± 0.35 | 91.97 ± 5.66 | 15.02 ± 0.30 | 20.66 ± 0.58 | 36.28 ± 0.58 | 331.64 ± 0.08 |
| mqa | 64.63 ± 1.42 | 79.02 ± 2.27 | 55.47 ± 13.32 | 97.33 ± 0.59 | 90.17 ± 2.15 | 15.22 ± 0.29 | 20.95 ± 0.16 | 41.54 ± 1.56 | 330.69 ± 0.10 |
| mamba2 | 28.10 ± 5.28 | 31.16 ± 7.37 | 73.07 ± 5.46 | 99.03 ± 1.06 | 96.83 ± 1.07 | 20.15 ± 0.18 | 27.20 ± 0.16 | 13.91 ± 2.81 | 333.59 ± 0.08 |
| conv_mqa | 51.13 ± 7.08 | 61.16 ± 6.39 | 62.67 ± 20.12 | 99.50 ± 0.70 | 97.03 ± 1.80 | 15.10 ± 0.88 | 25.21 ± 1.62 | 32.88 ± 6.62 | 331.60 ± 0.11 |
| hybrid | 44.07 ± 7.11 | 49.82 ± 11.13 | 45.33 ± 15.23 | 97.63 ± 2.08 | 86.60 ± 4.37 | 15.67 ± 0.10 | 21.66 ± 0.64 | 28.50 ± 3.65 | 332.51 ± 0.03 |

The models on the quality, latency and memory frontier are dense, mqa, conv_mqa. No other model matched or improved all three seed means with at least one strict improvement. This descriptive comparison does not change the selection rule.

### Exact rates by tool and termination

Each tool has 125 references per seed. EOS and correct tool rates use all 1,000 requests per seed. All values are percentages.

| Model | Timer | Light | Heat | Item | Alarm | Event | Clarify | Unsupported | Correct tool | EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 90.1 ± 15.1 | 86.9 ± 11.3 | 95.2 ± 6.2 | 71.7 ± 15.8 | 6.4 ± 7.7 | 43.2 ± 19.6 | 5.3 ± 9.2 | 40.0 ± 0.0 | 65.9 ± 2.9 | 100.0 ± 0.0 |
| mqa | 96.8 ± 5.5 | 96.0 ± 5.6 | 88.5 ± 15.1 | 76.5 ± 15.1 | 53.3 ± 31.4 | 62.9 ± 42.3 | 2.9 ± 2.6 | 40.0 ± 0.0 | 70.6 ± 2.2 | 100.0 ± 0.0 |
| mamba2 | 93.3 ± 6.8 | 41.3 ± 27.7 | 28.5 ± 23.5 | 14.1 ± 15.6 | 6.9 ± 3.2 | 2.7 ± 3.3 | 17.9 ± 3.0 | 20.0 ± 0.0 | 56.4 ± 3.4 | 100.0 ± 0.0 |
| conv_mqa | 93.6 ± 11.1 | 77.1 ± 20.9 | 96.5 ± 2.6 | 56.5 ± 12.8 | 42.9 ± 4.0 | 0.3 ± 0.5 | 2.1 ± 3.0 | 40.0 ± 20.0 | 56.9 ± 6.2 | 100.0 ± 0.0 |
| hybrid | 63.7 ± 31.7 | 53.9 ± 4.7 | 51.7 ± 46.4 | 63.2 ± 24.8 | 39.2 ± 36.1 | 27.2 ± 20.8 | 20.3 ± 17.1 | 33.3 ± 11.5 | 57.0 ± 6.9 | 100.0 ± 0.0 |

### Individual seeds

| Run | Exact /1,000 | Actions /750 | False calls /250 | Clarify /125 | Unsupported /125 | Correct tool /1,000 | Median ms | Peak MiB | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [dense · 17](../runs/dense-confirm-17-mps/val-1-0.json) | 521 | 471 | 137 | 0 | 50 | 625 | 14.67 | 331.7 | [trace](../runs/dense-confirm-17-mps/val-failures.jsonl) |
| [mqa · 17](../runs/mqa-confirm-17-mps/val-1-0.json) | 649 | 594 | 112 | 5 | 50 | 685 | 14.90 | 330.8 | [trace](../runs/mqa-confirm-17-mps/val-failures.jsonl) |
| [mamba2 · 17](../runs/mamba2-confirm-17-mps/val-1-0.json) | 311 | 262 | 167 | 24 | 25 | 528 | 20.00 | 333.5 | [trace](../runs/mamba2-confirm-17-mps/val-failures.jsonl) |
| [conv_mqa · 17](../runs/conv_mqa-confirm-17-mps/val-1-0.json) | 593 | 511 | 100 | 7 | 75 | 638 | 14.08 | 331.7 | [trace](../runs/conv_mqa-confirm-17-mps/val-failures.jsonl) |
| [hybrid · 17](../runs/hybrid-confirm-17-mps/val-1-0.json) | 521 | 470 | 116 | 1 | 50 | 649 | 15.63 | 332.5 | [trace](../runs/hybrid-confirm-17-mps/val-failures.jsonl) |
| [mqa · 29](../runs/mqa-confirm-29-mps/val-1-0.json) | 659 | 609 | 128 | 0 | 50 | 729 | 15.27 | 330.6 | [trace](../runs/mqa-confirm-29-mps/val-failures.jsonl) |
| [mamba2 · 29](../runs/mamba2-confirm-29-mps/val-1-0.json) | 220 | 170 | 189 | 25 | 25 | 568 | 20.09 | 333.7 | [trace](../runs/mamba2-confirm-29-mps/val-failures.jsonl) |
| [conv_mqa · 29](../runs/conv_mqa-confirm-29-mps/val-1-0.json) | 468 | 417 | 174 | 1 | 50 | 548 | 15.58 | 331.5 | [trace](../runs/conv_mqa-confirm-29-mps/val-failures.jsonl) |
| [hybrid · 29](../runs/hybrid-confirm-29-mps/val-1-0.json) | 415 | 324 | 74 | 41 | 50 | 522 | 15.60 | 332.5 | [trace](../runs/hybrid-confirm-29-mps/val-failures.jsonl) |
| [dense · 29](../runs/dense-confirm-29-mps/val-1-0.json) | 578 | 508 | 126 | 20 | 50 | 675 | 15.14 | 331.7 | [trace](../runs/dense-confirm-29-mps/val-failures.jsonl) |
| [mamba2 · 43](../runs/mamba2-confirm-43-mps/val-1-0.json) | 312 | 269 | 192 | 18 | 25 | 596 | 20.35 | 333.6 | [trace](../runs/mamba2-confirm-43-mps/val-failures.jsonl) |
| [conv_mqa · 43](../runs/conv_mqa-confirm-43-mps/val-1-0.json) | 473 | 448 | 196 | 0 | 25 | 520 | 15.64 | 331.6 | [trace](../runs/conv_mqa-confirm-43-mps/val-failures.jsonl) |
| [hybrid · 43](../runs/hybrid-confirm-43-mps/val-1-0.json) | 386 | 327 | 150 | 34 | 25 | 538 | 15.79 | 332.5 | [trace](../runs/hybrid-confirm-43-mps/val-failures.jsonl) |
| [dense · 43](../runs/dense-confirm-43-mps/val-1-0.json) | 547 | 497 | 109 | 0 | 50 | 677 | 15.24 | 331.5 | [trace](../runs/dense-confirm-43-mps/val-failures.jsonl) |
| [mqa · 43](../runs/mqa-confirm-43-mps/val-1-0.json) | 631 | 575 | 176 | 6 | 50 | 703 | 15.47 | 330.7 | [trace](../runs/mqa-confirm-43-mps/val-failures.jsonl) |

### Differences paired by seed

Subtract the model on the left from the one on the right. Higher exact and lower false-call rate are better. The first three columns show exact-rate differences in percentage points.

| Pair | 17 | 29 | 43 | Exact Δ pp | False Δ pp | Median Δ ms | Peak Δ MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense → mqa | +12.8 | +8.1 | +8.4 | 9.77 ± 2.63 | 5.87 ± 18.92 | 0.20 ± 0.05 | -0.95 ± 0.13 |
| dense → mamba2 | -21.0 | -35.8 | -23.5 | -26.77 ± 7.92 | 23.47 ± 10.71 | 5.13 ± 0.19 | 1.96 ± 0.12 |
| dense → conv_mqa | +7.2 | -11.0 | -7.4 | -3.73 ± 9.64 | 13.07 ± 25.36 | 0.08 ± 0.58 | -0.03 ± 0.12 |
| dense → hybrid | +0.0 | -16.3 | -16.1 | -10.80 ± 9.35 | -4.27 ± 18.94 | 0.66 ± 0.27 | 0.88 ± 0.11 |
| mqa → mamba2 | -33.8 | -43.9 | -31.9 | -36.53 ± 6.45 | 17.60 ± 9.77 | 4.94 ± 0.15 | 2.91 ± 0.17 |
| mqa → conv_mqa | -5.6 | -19.1 | -15.8 | -13.50 ± 7.04 | 7.20 ± 11.62 | -0.12 ± 0.61 | 0.92 ± 0.04 |
| mqa → hybrid | -12.8 | -24.4 | -24.5 | -20.57 ± 6.73 | -10.13 ± 11.60 | 0.46 ± 0.24 | 1.82 ± 0.09 |
| mamba2 → conv_mqa | +28.2 | +24.8 | +16.1 | 23.03 ± 6.24 | -10.40 ± 14.70 | -5.05 ± 0.76 | -1.99 ± 0.19 |
| mamba2 → hybrid | +21.0 | +19.5 | +7.4 | 15.97 ± 7.46 | -27.73 ± 15.92 | -4.48 ± 0.10 | -1.08 ± 0.09 |
| conv_mqa → hybrid | -7.2 | -5.3 | -8.7 | -7.07 ± 1.70 | -17.33 ± 23.22 | 0.58 ± 0.85 | 0.91 ± 0.11 |

### Validation failure patterns

| Model | Wrong tool | Wrong arguments | Invalid schema | Missing EOS only | False on clarify /375 | False on unsupported /375 | Missed by all seeds /1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 787 | 326 | 241 | 0 | 216 | 156 | 320 |
| mqa | 604 | 162 | 295 | 0 | 252 | 164 | 211 |
| mamba2 | 1213 | 849 | 95 | 0 | 286 | 262 | 577 |
| conv_mqa | 1219 | 158 | 89 | 0 | 286 | 184 | 385 |
| hybrid | 911 | 365 | 402 | 0 | 151 | 189 | 246 |

The first four categories are mutually exclusive across 3,000 outputs per model. Invalid schema takes priority over routing and argument errors. False calls are also counted separately by negative class. The last column counts distinct prompts.

| Model | Minutes /375 | Percent /375 | Degrees /375 | Quantity /375 | Time /750 |
|---|---:|---:|---:|---:|---:|
| dense | 338 | 363 | 367 | 330 | 370 |
| mqa | 363 | 375 | 339 | 326 | 527 |
| mamba2 | 350 | 346 | 185 | 188 | 454 |
| conv_mqa | 351 | 369 | 372 | 273 | 183 |
| hybrid | 239 | 204 | 209 | 312 | 544 |

A field match requires the correct tool, type and value. Other fields may still be wrong. Counts combine the same prompts across three seeds.

For mqa, 164/375 unsupported requests and 252/375 incomplete requests elicited a schema-valid action proposal. Even with the intended tool, 26 numeric or time fields were incorrect or absent. The affected fields were `minutes` (12), `time` (8), `quantity` (6). The most frequent false-call route was clarify → add_event (148 outputs). The wording family with the most failures was `set_alarm-05` (137 outputs across the three seeds).

## Final test

The selection receipt was frozen before opening the holdout. Every final checkpoint received the same unseen 1,000 requests once. Greedy generation was capped at 64 tokens including EOS. No repair, retry, external action or tuning was performed. Test RSS includes loading the full optimiser checkpoint to verify the export. Use the validation workers for deployment-proxy RSS.

| Model | Exact % | Actions % | False calls % | JSON % | Valid schema % | p50 ms | p95 ms | Correct/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 57.97 ± 4.05 | 69.64 ± 5.03 | 69.20 ± 5.20 | 99.40 ± 0.17 | 92.33 ± 1.95 | 14.84 ± 0.05 | 20.11 ± 0.11 | 37.89 ± 3.25 | 491.81 ± 0.02 |
| mqa | 66.77 ± 6.73 | 80.04 ± 8.50 | 55.07 ± 2.72 | 98.03 ± 2.48 | 89.57 ± 6.28 | 14.98 ± 0.02 | 20.35 ± 0.17 | 44.17 ± 4.90 | 490.63 ± 0.14 |
| mamba2 | 26.17 ± 2.97 | 27.11 ± 3.18 | 71.33 ± 4.28 | 98.80 ± 1.44 | 94.40 ± 0.52 | 19.62 ± 0.06 | 26.46 ± 0.07 | 13.30 ± 2.17 | 494.98 ± 0.23 |
| conv_mqa | 58.10 ± 10.40 | 67.47 ± 8.09 | 63.73 ± 20.98 | 99.13 ± 1.50 | 97.23 ± 2.64 | 13.63 ± 0.01 | 16.33 ± 0.96 | 46.08 ± 11.38 | 492.52 ± 0.17 |
| hybrid | 38.17 ± 14.78 | 41.29 ± 19.59 | 56.40 ± 9.01 | 99.83 ± 0.21 | 87.20 ± 3.32 | 15.42 ± 0.06 | 21.13 ± 0.44 | 24.41 ± 8.68 | 494.02 ± 0.08 |

The models on the quality, latency and memory frontier are dense, mqa, conv_mqa. No other model matched or improved all three seed means with at least one strict improvement. This descriptive comparison does not change the selection rule.

### Exact rates by tool and termination

Each tool has 125 references per seed. EOS and correct tool rates use all 1,000 requests per seed. All values are percentages.

| Model | Timer | Light | Heat | Item | Alarm | Event | Clarify | Unsupported | Correct tool | EOS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 99.5 ± 0.5 | 74.4 ± 36.0 | 88.5 ± 8.2 | 68.8 ± 20.8 | 74.4 ± 22.9 | 12.3 ± 13.0 | 25.9 ± 3.9 | 20.0 ± 0.0 | 68.5 ± 1.7 | 100.0 ± 0.0 |
| mqa | 100.0 ± 0.0 | 97.1 ± 2.0 | 95.7 ± 3.8 | 71.5 ± 25.3 | 89.9 ± 17.6 | 26.1 ± 22.7 | 33.9 ± 9.9 | 20.0 ± 0.0 | 72.4 ± 7.1 | 100.0 ± 0.0 |
| mamba2 | 93.3 ± 7.8 | 20.8 ± 12.9 | 28.3 ± 20.1 | 12.3 ± 13.6 | 7.7 ± 9.0 | 0.3 ± 0.5 | 23.5 ± 5.3 | 23.2 ± 5.5 | 54.6 ± 7.6 | 100.0 ± 0.0 |
| conv_mqa | 90.9 ± 15.7 | 57.9 ± 28.2 | 83.5 ± 12.7 | 76.8 ± 22.3 | 95.2 ± 4.2 | 0.5 ± 0.9 | 33.3 ± 23.1 | 26.7 ± 11.5 | 63.7 ± 9.8 | 100.0 ± 0.0 |
| hybrid | 65.9 ± 29.6 | 22.9 ± 13.0 | 23.2 ± 20.6 | 78.4 ± 36.7 | 33.3 ± 57.7 | 24.0 ± 15.0 | 37.6 ± 19.9 | 20.0 ± 0.0 | 48.3 ± 15.6 | 100.0 ± 0.0 |

### Individual seeds

| Run | Exact /1,000 | Actions /750 | False calls /250 | Clarify /125 | Unsupported /125 | Correct tool /1,000 | Median ms | Peak MiB | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [dense · 17](../runs/dense-confirm-17-mps/test-1-0.json) | 611 | 548 | 186 | 38 | 25 | 689 | 14.86 | 491.8 | [trace](../runs/dense-confirm-17-mps/test-failures.jsonl) |
| [mqa · 17](../runs/mqa-confirm-17-mps/test-1-0.json) | 744 | 669 | 143 | 50 | 25 | 790 | 14.96 | 490.5 | [trace](../runs/mqa-confirm-17-mps/test-failures.jsonl) |
| [mamba2 · 17](../runs/mamba2-confirm-17-mps/test-1-0.json) | 258 | 196 | 184 | 37 | 25 | 552 | 19.68 | 495.1 | [trace](../runs/mamba2-confirm-17-mps/test-failures.jsonl) |
| [conv_mqa · 17](../runs/conv_mqa-confirm-17-mps/test-1-0.json) | 701 | 576 | 99 | 75 | 50 | 736 | 13.62 | 492.6 | [trace](../runs/conv_mqa-confirm-17-mps/test-failures.jsonl) |
| [hybrid · 17](../runs/hybrid-confirm-17-mps/test-1-0.json) | 545 | 478 | 140 | 42 | 25 | 655 | 15.49 | 494.0 | [trace](../runs/hybrid-confirm-17-mps/test-failures.jsonl) |
| [mqa · 29](../runs/mqa-confirm-29-mps/test-1-0.json) | 642 | 589 | 130 | 28 | 25 | 734 | 14.99 | 490.8 | [trace](../runs/mqa-confirm-29-mps/test-failures.jsonl) |
| [mamba2 · 29](../runs/mamba2-confirm-29-mps/test-1-0.json) | 234 | 184 | 185 | 25 | 25 | 619 | 19.63 | 495.1 | [trace](../runs/mamba2-confirm-29-mps/test-failures.jsonl) |
| [conv_mqa · 29](../runs/conv_mqa-confirm-29-mps/test-1-0.json) | 518 | 468 | 185 | 25 | 25 | 634 | 13.64 | 492.7 | [trace](../runs/conv_mqa-confirm-29-mps/test-failures.jsonl) |
| [hybrid · 29](../runs/hybrid-confirm-29-mps/test-1-0.json) | 343 | 244 | 119 | 74 | 25 | 445 | 15.36 | 494.1 | [trace](../runs/hybrid-confirm-29-mps/test-failures.jsonl) |
| [dense · 29](../runs/dense-confirm-29-mps/test-1-0.json) | 534 | 479 | 173 | 30 | 25 | 667 | 14.87 | 491.8 | [trace](../runs/dense-confirm-29-mps/test-failures.jsonl) |
| [mamba2 · 43](../runs/mamba2-confirm-43-mps/test-1-0.json) | 293 | 230 | 166 | 26 | 37 | 468 | 19.55 | 494.7 | [trace](../runs/mamba2-confirm-43-mps/test-failures.jsonl) |
| [conv_mqa · 43](../runs/conv_mqa-confirm-43-mps/test-1-0.json) | 524 | 474 | 194 | 25 | 25 | 540 | 13.64 | 492.3 | [trace](../runs/conv_mqa-confirm-43-mps/test-failures.jsonl) |
| [hybrid · 43](../runs/hybrid-confirm-43-mps/test-1-0.json) | 257 | 207 | 164 | 25 | 25 | 349 | 15.42 | 494.0 | [trace](../runs/hybrid-confirm-43-mps/test-failures.jsonl) |
| [dense · 43](../runs/dense-confirm-43-mps/test-1-0.json) | 594 | 540 | 160 | 29 | 25 | 700 | 14.78 | 491.8 | [trace](../runs/dense-confirm-43-mps/test-failures.jsonl) |
| [mqa · 43](../runs/mqa-confirm-43-mps/test-1-0.json) | 617 | 543 | 140 | 49 | 25 | 649 | 14.99 | 490.6 | [trace](../runs/mqa-confirm-43-mps/test-failures.jsonl) |

### Differences paired by seed

Subtract the model on the left from the one on the right. Higher exact and lower false-call rate are better. The first three columns show exact-rate differences in percentage points.

| Pair | 17 | 29 | 43 | Exact Δ pp | False Δ pp | Median Δ ms | Peak Δ MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense → mqa | +13.3 | +10.8 | +2.3 | 8.80 ± 5.77 | -14.13 ± 5.31 | 0.14 ± 0.06 | -1.18 ± 0.16 |
| dense → mamba2 | -35.3 | -30.0 | -30.1 | -31.80 ± 3.03 | 2.13 ± 2.81 | 4.78 ± 0.03 | 3.18 ± 0.22 |
| dense → conv_mqa | +9.0 | -1.6 | -7.0 | 0.13 ± 8.14 | -5.47 ± 25.78 | -1.21 ± 0.05 | 0.71 ± 0.17 |
| dense → hybrid | -6.6 | -19.1 | -33.7 | -19.80 ± 13.56 | -12.80 ± 12.57 | 0.58 ± 0.08 | 2.21 ± 0.09 |
| mqa → mamba2 | -48.6 | -40.8 | -32.4 | -40.60 ± 8.10 | 16.27 ± 5.80 | 4.64 ± 0.08 | 4.35 ± 0.24 |
| mqa → conv_mqa | -4.3 | -12.4 | -9.3 | -8.67 ± 4.09 | 8.67 ± 22.75 | -1.35 ± 0.01 | 1.89 ± 0.18 |
| mqa → hybrid | -19.9 | -29.9 | -36.0 | -28.60 ± 8.13 | 1.33 ± 7.34 | 0.44 ± 0.08 | 3.39 ± 0.07 |
| mamba2 → conv_mqa | +44.3 | +28.4 | +23.1 | 31.93 ± 11.03 | -7.60 ± 23.54 | -5.99 ± 0.07 | -2.46 ± 0.07 |
| mamba2 → hybrid | +28.7 | +10.9 | -3.6 | 12.00 ± 16.18 | -14.93 ± 13.01 | -4.20 ± 0.07 | -0.97 ± 0.20 |
| conv_mqa → hybrid | -15.6 | -17.5 | -26.7 | -19.93 ± 5.94 | -7.33 ± 21.78 | 1.79 ± 0.07 | 1.49 ± 0.13 |

### Test failure patterns

| Model | Wrong tool | Wrong arguments | Invalid schema | Missing EOS only | False on clarify /375 | False on unsupported /375 | Missed by all seeds /1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 715 | 316 | 230 | 0 | 251 | 268 | 281 |
| mqa | 517 | 167 | 313 | 0 | 175 | 238 | 221 |
| mamba2 | 1194 | 853 | 168 | 0 | 265 | 270 | 598 |
| conv_mqa | 1015 | 159 | 83 | 0 | 235 | 243 | 261 |
| hybrid | 1167 | 304 | 384 | 0 | 207 | 216 | 298 |

The first four categories are mutually exclusive across 3,000 outputs per model. Invalid schema takes priority over routing and argument errors. False calls are also counted separately by negative class. The last column counts distinct prompts.

| Model | Minutes /375 | Percent /375 | Degrees /375 | Quantity /375 | Time /750 |
|---|---:|---:|---:|---:|---:|
| dense | 373 | 318 | 346 | 314 | 531 |
| mqa | 375 | 375 | 366 | 321 | 527 |
| mamba2 | 350 | 347 | 205 | 188 | 345 |
| conv_mqa | 341 | 265 | 331 | 367 | 381 |
| hybrid | 247 | 87 | 87 | 374 | 438 |

A field match requires the correct tool, type and value. Other fields may still be wrong. Counts combine the same prompts across three seeds.

For mqa, 238/375 unsupported requests and 175/375 incomplete requests elicited a schema-valid action proposal. Even with the intended tool, 7 numeric or time fields were incorrect or absent. The affected fields were `time` (4), `quantity` (3). The most frequent false-call route was clarify → add_event (100 outputs). The wording family with the most failures was `add_event-07` (176 outputs across the three seeds).

### Examples from mqa

- [mqa · 17 · 210cae26e0034d133246](../runs/mqa-confirm-17-mps/test-failures.jsonl) — save sunday at 02:30 in my calendar for swimming, please  
  Expected `{"args":{"day":"sunday","time":"02:30","title":"swimming"},"tool":"add_event"}`  
  Generated `{"tool":"add_event","args":{"day":"saturday","time":"02:00","title":"training"}}` (EOS True)
- [mqa · 17 · 050cd7110e09e033ae64](../runs/mqa-confirm-17-mps/test-failures.jsonl) — please order a cab for 08:45 on tuesday  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"add_event","args":{"day":"tuesday","time":"08:45","title":"training"}}` (EOS True)
- [mqa · 17 · 00632a414b9dd30c1046](../runs/mqa-confirm-17-mps/test-failures.jsonl) — would you mark demo down for 11:45?  
  Expected `{"args":{},"tool":"clarify"}`  
  Generated `{"tool":"add_event","args":{"day":"saturday","time":"11:45","title":"demo"}}` (EOS True)
- [mqa · 17 · 01bd7ea7e961dc1ac0f6](../runs/mqa-confirm-17-mps/test-failures.jsonl) — can you start a 149 timer?  
  Expected `{"args":{},"tool":"clarify"}`  
  Generated `{"tool":"set_light","args":{"percent":149,"room":"garage"}}` (EOS True)

## Training and generalisation

| Model | Training s | Epoch 1 | Epoch 2 | Epoch 3 | Validation | Validation − epoch 3 | Test − validation exact pp |
|---|---:|---:|---:|---:|---:|---:|
| dense | 104.2 ± 0.1 | 0.48102 ± 0.00687 | 0.00441 ± 0.00281 | 0.00005 ± 0.00008 | 0.29691 ± 0.07924 | 0.29685 ± 0.07930 | 3.10 ± 6.84 |
| mqa | 102.2 ± 0.2 | 0.49895 ± 0.00160 | 0.00612 ± 0.00428 | 0.00002 ± 0.00001 | 0.25218 ± 0.00718 | 0.25216 ± 0.00719 | 2.13 ± 6.38 |
| mamba2 | 187.2 ± 0.3 | 0.62065 ± 0.01813 | 0.11825 ± 0.02196 | 0.08033 ± 0.02470 | 0.43447 ± 0.04080 | 0.35414 ± 0.03538 | -1.93 ± 3.35 |
| conv_mqa | 99.0 ± 0.2 | 0.50128 ± 0.01450 | 0.02851 ± 0.01121 | 0.01124 ± 0.00932 | 0.40694 ± 0.07866 | 0.39570 ± 0.08626 | 6.97 ± 3.32 |
| hybrid | 125.5 ± 0.2 | 0.45818 ± 0.02240 | 0.02872 ± 0.01734 | 0.01096 ± 0.01000 | 0.36710 ± 0.03697 | 0.35614 ± 0.03677 | -5.90 ± 7.73 |

Loss is response-only cross-entropy in nats including EOS. Epoch values are label-weighted online losses. Final teacher-forced validation loss exceeded third-epoch training loss in 15/15 runs. Low training loss alongside persistent errors on unfamiliar phrasings is consistent with overfitting to training wording. The validation and test splits use different template families, so split differences also reflect difficulty. Only the final checkpoint was evaluated, which precludes identifying the best epoch.

## Fixed work on CPU

Each cell summarises three seed-level measurements. A fresh batch-one worker ran three warmups and 30 measured trials per setting. Prefill includes final prompt logits. Decode consumes 32 forced tokens after the initial prediction. Live cache is measured at the prompt end and the reservation allows 32 additional tokens. Prefixes over 128 test speed only. The suite rotated the model order between settings. The fixed-work CSV includes median and nearest-rank p95 times. Tail estimates from 30 trials are approximate.

| Model | Threads | Tokens | Live MiB | Reserved MiB | Prefill ms | First token ms | Decode tokens/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 1 | 32 | 0.750 | 1.500 | 1.74 ± 0.01 | 1.74 ± 0.01 | 1397.7 ± 7.9 | 291.1 ± 0.1 |
| dense | 1 | 128 | 3.000 | 3.750 | 4.84 ± 0.01 | 4.84 ± 0.01 | 1306.2 ± 14.6 | 291.5 ± 0.2 |
| dense | 1 | 512 | 12.000 | 12.750 | 23.65 ± 0.01 | 23.65 ± 0.01 | 1103.6 ± 8.0 | 304.9 ± 0.2 |
| dense | 1 | 2048 | 48.000 | 48.750 | 140.90 ± 0.82 | 140.90 ± 0.82 | 736.8 ± 0.2 | 363.1 ± 1.6 |
| dense | 2 | 32 | 0.750 | 1.500 | 1.93 ± 0.00 | 1.93 ± 0.00 | 1131.8 ± 1.6 | 291.1 ± 0.0 |
| dense | 2 | 128 | 3.000 | 3.750 | 4.85 ± 0.35 | 4.85 ± 0.35 | 987.2 ± 113.0 | 291.7 ± 0.1 |
| dense | 2 | 512 | 12.000 | 12.750 | 18.84 ± 0.01 | 18.84 ± 0.01 | 990.6 ± 2.8 | 305.0 ± 0.1 |
| dense | 2 | 2048 | 48.000 | 48.750 | 95.28 ± 0.13 | 95.28 ± 0.13 | 768.3 ± 1.0 | 362.5 ± 0.1 |
| mqa | 1 | 32 | 0.188 | 0.375 | 1.77 ± 0.07 | 1.77 ± 0.08 | 1280.3 ± 171.1 | 291.0 ± 0.2 |
| mqa | 1 | 128 | 0.750 | 0.938 | 4.76 ± 0.01 | 4.76 ± 0.01 | 1298.4 ± 5.3 | 291.0 ± 0.1 |
| mqa | 1 | 512 | 3.000 | 3.188 | 23.41 ± 0.10 | 23.41 ± 0.10 | 1112.6 ± 2.4 | 295.8 ± 0.1 |
| mqa | 1 | 2048 | 12.000 | 12.188 | 138.36 ± 0.86 | 138.37 ± 0.86 | 747.3 ± 1.4 | 310.9 ± 0.1 |
| mqa | 2 | 32 | 0.188 | 0.375 | 1.92 ± 0.01 | 1.93 ± 0.01 | 1106.2 ± 12.5 | 291.1 ± 0.2 |
| mqa | 2 | 128 | 0.750 | 0.938 | 4.53 ± 0.02 | 4.54 ± 0.02 | 1119.4 ± 7.8 | 291.2 ± 0.1 |
| mqa | 2 | 512 | 3.000 | 3.188 | 18.03 ± 0.02 | 18.04 ± 0.02 | 976.6 ± 2.3 | 295.9 ± 0.1 |
| mqa | 2 | 2048 | 12.000 | 12.188 | 92.09 ± 0.01 | 92.09 ± 0.01 | 786.4 ± 1.3 | 312.5 ± 0.2 |
| mamba2 | 1 | 32 | 0.829 | 0.829 | 2.67 ± 0.01 | 2.68 ± 0.01 | 1048.1 ± 10.9 | 293.4 ± 0.2 |
| mamba2 | 1 | 128 | 0.829 | 0.829 | 7.39 ± 0.02 | 7.39 ± 0.02 | 1057.6 ± 2.7 | 293.3 ± 0.1 |
| mamba2 | 1 | 512 | 0.829 | 0.829 | 26.22 ± 0.20 | 26.22 ± 0.20 | 1055.5 ± 3.6 | 294.6 ± 0.1 |
| mamba2 | 1 | 2048 | 0.829 | 0.829 | 103.02 ± 0.20 | 103.03 ± 0.20 | 1053.3 ± 5.1 | 332.8 ± 3.7 |
| mamba2 | 2 | 32 | 0.829 | 0.829 | 2.88 ± 0.01 | 2.88 ± 0.01 | 992.1 ± 4.7 | 293.4 ± 0.3 |
| mamba2 | 2 | 128 | 0.829 | 0.829 | 8.91 ± 0.76 | 8.91 ± 0.76 | 908.4 ± 146.7 | 293.4 ± 0.4 |
| mamba2 | 2 | 512 | 0.829 | 0.829 | 25.12 ± 0.06 | 25.13 ± 0.06 | 990.0 ± 7.8 | 294.8 ± 0.0 |
| mamba2 | 2 | 2048 | 0.829 | 0.829 | 91.60 ± 0.02 | 91.61 ± 0.02 | 979.2 ± 3.6 | 331.1 ± 0.2 |
| conv_mqa | 1 | 32 | 0.073 | 0.120 | 1.56 ± 0.00 | 1.57 ± 0.00 | 1531.2 ± 1.9 | 291.9 ± 0.2 |
| conv_mqa | 1 | 128 | 0.214 | 0.261 | 3.94 ± 0.01 | 3.94 ± 0.01 | 1496.4 ± 9.7 | 292.1 ± 0.2 |
| conv_mqa | 1 | 512 | 0.776 | 0.823 | 14.87 ± 0.01 | 14.87 ± 0.01 | 1426.7 ± 10.0 | 296.1 ± 0.1 |
| conv_mqa | 1 | 2048 | 3.026 | 3.073 | 69.96 ± 0.06 | 69.97 ± 0.07 | 1231.2 ± 2.1 | 331.6 ± 0.1 |
| conv_mqa | 2 | 32 | 0.073 | 0.120 | 1.70 ± 0.00 | 1.71 ± 0.00 | 1328.1 ± 4.7 | 292.0 ± 0.2 |
| conv_mqa | 2 | 128 | 0.214 | 0.261 | 4.19 ± 0.35 | 4.20 ± 0.35 | 1231.1 ± 206.7 | 292.2 ± 0.1 |
| conv_mqa | 2 | 512 | 0.776 | 0.823 | 12.95 ± 0.02 | 12.95 ± 0.02 | 1262.7 ± 1.3 | 296.3 ± 0.1 |
| conv_mqa | 2 | 2048 | 3.026 | 3.073 | 51.08 ± 0.19 | 51.08 ± 0.19 | 1164.8 ± 2.6 | 333.7 ± 0.0 |
| hybrid | 1 | 32 | 0.272 | 0.319 | 1.88 ± 0.01 | 1.88 ± 0.01 | 1349.0 ± 7.7 | 293.3 ± 0.1 |
| hybrid | 1 | 128 | 0.412 | 0.459 | 4.89 ± 0.00 | 4.90 ± 0.00 | 1328.5 ± 6.8 | 293.6 ± 0.0 |
| hybrid | 1 | 512 | 0.975 | 1.022 | 18.47 ± 0.01 | 18.47 ± 0.01 | 1271.4 ± 0.6 | 297.2 ± 0.1 |
| hybrid | 1 | 2048 | 3.225 | 3.272 | 84.95 ± 1.05 | 84.95 ± 1.05 | 1108.8 ± 0.7 | 350.3 ± 0.2 |
| hybrid | 2 | 32 | 0.272 | 0.319 | 2.04 ± 0.00 | 2.04 ± 0.00 | 1189.3 ± 3.8 | 293.4 ± 0.1 |
| hybrid | 2 | 128 | 0.412 | 0.459 | 5.51 ± 0.59 | 5.52 ± 0.59 | 1090.9 ± 193.9 | 294.7 ± 1.7 |
| hybrid | 2 | 512 | 0.975 | 1.022 | 16.49 ± 0.02 | 16.50 ± 0.02 | 1137.1 ± 2.6 | 300.0 ± 4.5 |
| hybrid | 2 | 2048 | 3.225 | 3.272 | 64.67 ± 0.03 | 64.68 ± 0.03 | 1053.5 ± 5.8 | 352.2 ± 0.2 |

## Scope and reproducibility

The synthetic benchmark measures familiar values in held-out wording families. Independent human requests are needed to assess corrections, ambiguity and unfamiliar combinations. CPU RSS includes Python, transient work and allocator overhead. Measure memory, power and latency again on the intended device. A thread limit does not establish physical core affinity.

The test set has now been released. Use validation for subsequent development and a fresh independent holdout for new final claims.

[Trial manifest](confirm-manifest.json) · [Environment](confirm-environment.json) · [Ledger](../LAB.md) · [Reproduction commands](../LOCAL.md). The per-seed links point to raw timings and failure traces. The same directories contain predictions, epoch records, individual fixed trials, model exports and verification receipts. Rebuild from those files with `python -m pBrain compare --profile confirm`.
