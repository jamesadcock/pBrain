# pBrain · Does MQA need the wider feed-forward layer?

**Keep Q1152 as the selected model.** The original screen rule declined Q960. The smaller model saves 1,179,648 parameters (11.68%) and 4.50 MiB of FP32 weights. The validation results below distinguish the effects of sharing KV heads and widening the feed-forward layer.

[Per-run results](validation.csv) · [Fixed CPU work](fixed.csv) · [Paired IDs and diagnostics](ablation.json) · [Screen decision](../../runs/mqa-ffn-v1/screen-gate.json) · [Lab ledger](../../LAB.md)

A960 has four key/value heads and a 960-wide feed-forward layer. Q960 shares one KV head across four queries at that same width. Q1152 uses the saved parameters to widen the feed-forward layer to 1,152. Only A960 and Q1152 have equal parameter counts. The experiment reuses their original measured rows and trains Q960 from scratch. All have 12 independent blocks.

## Decisions from the three-seed validation comparison

| Hypothesis | Change | Exact Δ pp | False-call Δ pp | Weight and latency cost | Uncertainty and decision |
|---|---|---:|---:|---|---|
| KV sharing helps at fixed width | A960 → Q960 | +6.47 ± 0.97 | -0.67 ± 8.33 | −4.50 MiB, -0.57 ± 0.35 ms | Exact improved in 3/3 seeds. Keep sharing. The change also reduces parameter count. |
| The extra FFN capacity helps MQA | Q960 → Q1152 | +3.30 ± 2.55 | +6.53 ± 16.81 | +4.50 MiB, +0.77 ± 0.30 ms | Exact improved in 3/3 seeds. Keep the width for the selected model. Treat Q960 as a smaller research option. |
| Reallocating the dense budget helps | A960 → Q1152 | +9.77 ± 2.63 | +5.87 ± 18.92 | 0.00 MiB, +0.20 ± 0.05 ms | Exact improved in 3/3 seeds. Keep Q1152. Both the KV head count and FFN width change. |

Positive exact differences are better. Negative false-call and latency differences are better. Values with ± show the mean and sample standard deviation of paired differences across three initialisations.

## Exploratory repeats · 1,125 updates

The screen decision stayed in force. Its large accuracy gain and false-call cost motivated [a separate follow-up](../../runs/mqa-ffn-v1/exploratory-plan.json) after inspecting the screen. This comparison uses validation only and makes no new final selection. Each run used three passes, 72,000 presentations and 1,234,029 supervised labels. Means and sample standard deviations use the same 1,000 requests at seeds 17, 29 and 43.

| Model | Parameters | FP32 MiB | 128-token cache (MiB) | Exact % | Actions exact % | False calls % | Median ms | p95 ms | Correct/s | Peak RSS MiB | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A960 | 10,098,944 | 38.52 | 3.00 | 54.87 ± 2.85 | 65.60 ± 2.53 | 49.60 ± 5.64 | 15.02 ± 0.30 | 20.66 ± 0.58 | 36.28 ± 0.58 | 331.64 ± 0.08 | 104.18 ± 0.12 |
| Q960 | 8,919,296 | 34.02 | 0.75 | 61.33 ± 2.27 | 75.11 ± 3.03 | 48.93 ± 8.22 | 14.44 ± 0.44 | 20.33 ± 1.19 | 40.95 ± 2.00 | 322.02 ± 0.09 | 96.57 ± 0.08 |
| Q1152 | 10,098,944 | 38.52 | 0.75 | 64.63 ± 1.42 | 79.02 ± 2.27 | 55.47 ± 13.32 | 15.22 ± 0.29 | 20.95 ± 0.16 | 41.54 ± 1.56 | 330.69 ± 0.10 | 102.17 ± 0.21 |

| Run | Exact | Actions exact | False calls | Valid tool, wrong args | Loss in nats | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| [A960 · 17](../../runs/dense-confirm-17-mps/val-1-0.json) | 521/1000 | 471/750 | 137/250 | 103 | 0.3841 | 14.67 |
| [A960 · 29](../../runs/dense-confirm-29-mps/val-1-0.json) | 578/1000 | 508/750 | 126/250 | 97 | 0.2292 | 15.14 |
| [A960 · 43](../../runs/dense-confirm-43-mps/val-1-0.json) | 547/1000 | 497/750 | 109/250 | 126 | 0.2775 | 15.24 |
| [Q1152 · 17](../../runs/mqa-confirm-17-mps/val-1-0.json) | 649/1000 | 594/750 | 112/250 | 29 | 0.2596 | 14.90 |
| [Q1152 · 29](../../runs/mqa-confirm-29-mps/val-1-0.json) | 659/1000 | 609/750 | 128/250 | 66 | 0.2516 | 15.27 |
| [Q1152 · 43](../../runs/mqa-confirm-43-mps/val-1-0.json) | 631/1000 | 575/750 | 176/250 | 67 | 0.2453 | 15.47 |
| [Q960 · 17](../../runs/mqa-ffn-v1/q960-confirm-17-mps/val-1-0.json) | 588/1000 | 538/750 | 142/250 | 81 | 0.2806 | 14.21 |
| [Q960 · 29](../../runs/mqa-ffn-v1/q960-confirm-29-mps/val-1-0.json) | 632/1000 | 582/750 | 101/250 | 50 | 0.2419 | 14.17 |
| [Q960 · 43](../../runs/mqa-ffn-v1/q960-confirm-43-mps/val-1-0.json) | 620/1000 | 570/750 | 124/250 | 79 | 0.2372 | 14.95 |

Pairs subtract the left model from the right. Gains and losses count individual requests that changed exact-match status, in seed order.

| Pair | Exact Δ pp | False calls Δ pp | Median Δ ms | Peak RSS Δ MiB | Gains / losses |
|---|---:|---:|---:|---:|---|
| A960 → Q960 | +6.47 ± 0.97 | -0.67 ± 8.33 | -0.57 ± 0.35 | -9.61 ± 0.17 | 110/43, 117/63, 127/54 |
| Q960 → Q1152 | +3.30 ± 2.55 | +6.53 ± 16.81 | +0.77 ± 0.30 | +8.67 ± 0.10 | 102/41, 71/44, 150/139 |
| A960 → Q1152 | +9.77 ± 2.63 | +5.87 ± 18.92 | +0.20 ± 0.05 | -0.95 ± 0.13 | 184/56, 132/51, 159/75 |

### What changed on incomplete and unsupported requests

Counts pool three seeds. Each row covers 375 cases, or the same 125 requests evaluated three times. A false call is a schema-valid action. An invalid response also fails exact match.

| Model | Expected | Exact | False call | Invalid schema | Other non-call |
|---|---|---:|---:|---:|---:|
| A960 | clarify | 20 | 216 | 89 | 50 |
| A960 | unsupported | 150 | 156 | 69 | 0 |
| Q960 | clarify | 0 | 207 | 109 | 59 |
| Q960 | unsupported | 150 | 160 | 65 | 0 |
| Q1152 | clarify | 11 | 252 | 62 | 50 |
| Q1152 | unsupported | 150 | 164 | 61 | 0 |

Q960 produced 49 fewer false calls than Q1152, but also 51 more invalid negative responses and 11 fewer correct clarifications. Q960 never gave the exact clarification response. Its lower false-call rate does not establish more reliable handling of incomplete requests. The direction of the false-call difference changed between seeds.

On the 2,250 actionable cases, Q1152 gave 1,778 exact answers versus 1,690 for Q960 and 1,476 for A960. Among valid proposals with the right tool, wrong arguments accounted for 162, 210 and 326 failures respectively. The one-epoch accuracy advantage of Q960 over Q1152 reversed at every longer run. The schedules and scoring cohort both changed, so these measurements cannot isolate the effect of training longer.

## Initial screen · 375 updates

One pass over 24,000 training examples with 411,343 supervised labels. Seed 17 used 25 validation requests per tool and 50 negatives overall. These are separate runs with a shorter learning-rate schedule and different scoring cohort.

| Model | Parameters | FP32 MiB | 128-token cache (MiB) | Exact % | Actions exact % | False calls % | Median ms | p95 ms | Correct/s | Peak RSS MiB | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A960 | 10,098,944 | 38.52 | 3.00 | 48.00 | 54.00 | 62.00 | 14.80 | 21.35 | 32.14 | 329.97 | 35.11 |
| Q960 | 8,919,296 | 34.02 | 0.75 | 60.50 | 73.33 | 66.00 | 14.69 | 20.38 | 39.96 | 321.08 | 32.46 |
| Q1152 | 10,098,944 | 38.52 | 0.75 | 38.00 | 44.00 | 46.00 | 16.47 | 22.30 | 22.57 | 329.58 | 38.88 |

| Run | Exact | Actions exact | False calls | Valid tool, wrong args | Loss in nats | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| [A960 · 17](../../runs/dense-screen-17-mps/requests-1-0.json) | 96/200 | 81/150 | 31/50 | 27 | 0.1765 | 14.80 |
| [Q1152 · 17](../../runs/mqa-screen-17-mps/requests-1-0.json) | 76/200 | 66/150 | 23/50 | 47 | 0.2143 | 16.47 |
| [Q960 · 17](../../runs/mqa-ffn-v1/q960-screen-17-mps/requests-1-0.json) | 121/200 | 110/150 | 33/50 | 36 | 0.1397 | 14.69 |

Pairs subtract the left model from the right. Gains and losses count individual requests that changed exact-match status, in seed order.

| Pair | Exact Δ pp | False calls Δ pp | Median Δ ms | Peak RSS Δ MiB | Gains / losses |
|---|---:|---:|---:|---:|---|
| A960 → Q960 | +12.50 | +4.00 | -0.11 | -8.89 | 45/20 |
| Q960 → Q1152 | -22.50 | -20.00 | +1.78 | +8.50 | 7/52 |
| A960 → Q1152 | -10.00 | -16.00 | +1.67 | -0.39 | 17/37 |

Q960 gained 45 exact matches over Q1152 but made ten additional false calls. Its 33/50 false calls exceeded the Q1152 allowance of 28 and the dense comparison limit of 31. The gate therefore dropped Q960 from automatic promotion. Close performance on one screen would not establish equivalence.

## Fixed CPU workloads

One thread, batch one. Values show the mean of the seed medians, with sample SD when repeated. Each worker used three warmups and 10 screen or 30 repeat trials. Live cache excludes the 32 extra positions reserved for forced decoding. Longer prefixes measure speed and storage only.

| Profile | Model | Prefix | Live MiB | Reserved MiB | First token ms | Decode tokens/s |
|---|---|---:|---:|---:|---:|---:|
| screen | A960 | 128 | 3.00 | 3.75 | 4.84 | 1296.4 |
| screen | A960 | 2048 | 48.00 | 48.75 | 140.73 | 730.0 |
| screen | Q960 | 128 | 0.75 | 0.94 | 4.48 | 1281.1 |
| screen | Q960 | 2048 | 12.00 | 12.19 | 133.04 | 729.5 |
| screen | Q1152 | 128 | 0.75 | 0.94 | 5.03 | 1181.1 |
| screen | Q1152 | 2048 | 12.00 | 12.19 | 143.01 | 700.6 |
| confirm | A960 | 128 | 3.00 | 3.75 | 4.84 ± 0.01 | 1306.2 ± 14.6 |
| confirm | A960 | 2048 | 48.00 | 48.75 | 140.90 ± 0.82 | 736.8 ± 0.2 |
| confirm | Q960 | 128 | 0.75 | 0.94 | 4.36 ± 0.01 | 1352.6 ± 5.8 |
| confirm | Q960 | 2048 | 12.00 | 12.19 | 131.96 ± 0.17 | 766.9 ± 2.2 |
| confirm | Q1152 | 128 | 0.75 | 0.94 | 4.76 ± 0.01 | 1298.4 ± 5.3 |
| confirm | Q1152 | 2048 | 12.00 | 12.19 | 138.37 ± 0.86 | 747.3 ± 1.4 |

## Scope and next experiments

The Apple M6 used FP32 MPS training and fresh FP32 CPU workers. Batches, supervised labels, learning-rate schedules and request IDs were paired within each profile and seed. Request timing includes tokenisation, greedy generation, decoding and parsing. RSS includes the Python process and allocator. Controls were measured earlier, so small latency differences can reflect system conditions. Training seconds cover the training loop. Worker totals including setup, export, loss, request and fixed-work measurement are in the JSON.

These results describe synthetic commands with familiar values and unfamiliar wording. No model should execute actions unattended. Independent human commands and target-device testing remain necessary. No new test scoring was performed.

Remaining prompt 12 experiments in expected-value order

1. Share a four-layer MQA group across three uses. This directly targets model size while holding executed depth fixed. Measure independent caches, quality, peak RSS and latency.
2. Compare a 256-token MQA window with full history if longer requests matter. Check RoPE offsets and bounded ring storage through 8,192 tokens. A separately trained retrieval task is needed to assess retention.
3. Replace the hybrid S mixers with C at unchanged FFN widths, then vary state size to 16 and 64 separately. These isolate recurrence costs in a family that trailed MQA on validation.

Rebuild with `python -m pBrain.ablation_report` in the project environment.
