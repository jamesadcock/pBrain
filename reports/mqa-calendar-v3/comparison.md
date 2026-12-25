# Calendar accuracy and false calls

V3 passed the predeclared comparison against the optimised v2 control.

On 240 fresh synthetic requests, exact match changed from **66.81%** to **83.89%**. Calendar exact match changed from **80.00%** to **100.00%**. Across the three seeds, the two models made **83 and 20 false calls** in 360 no-action attempts.

![Exact, calendar and false-call percentages across all three sets](comparison.svg)

**Manual preview regression.** All three v3 checkpoints generated an add-event action for “Cancel book club on Monday at 19:00.” The [separate preview results](../../runs/mqa-calendar-v3/preview-checks.json) motivated a [follow-up comparison](../mqa-intent-v4/comparison.md).

## Accuracy by evaluation set

Each checkpoint answered every request once. Counts pool the same requests across seeds 17, 29 and 43. The three sets have different class balances and are reported separately. The prior wording check informed development. Only the fresh challenge was held out for this follow-up.

| Set | Model | Exact | Calendar exact | All actions exact | False calls |
|---|---|---:|---:|---:|---:|
| Validation | v2 | 2,683/3,000 (89.43%) | 187/375 (49.87%) | 2,016/2,250 (89.60%) | 0/750 (0.00%) |
| Validation | v3 | 2,940/3,000 (98.00%) | 375/375 (100.00%) | 2,216/2,250 (98.49%) | 0/750 (0.00%) |
| Earlier wording check | v2 | 272/480 (56.67%) | 0/60 (0.00%) | 195/360 (54.17%) | 31/120 (25.83%) |
| Earlier wording check | v3 | 413/480 (86.04%) | 57/60 (95.00%) | 305/360 (84.72%) | 7/120 (5.83%) |
| Fresh challenge | v2 | 481/720 (66.81%) | 144/180 (80.00%) | 318/360 (88.33%) | 83/360 (23.06%) |
| Fresh challenge | v3 | 604/720 (83.89%) | 180/180 (100.00%) | 351/360 (97.50%) | 20/360 (5.56%) |

Higher exact match is better. Lower false-call rate is better. A false call is a schema-valid action on an incomplete or unsupported request, even without an end token. Exact match needs a valid response, the correct tool and all arguments, and an end token.

## Paired changes

Values are percentage points for v3 minus v2, with sample standard deviation across the three seed differences. These describe seed variability on shared examples.

| Set | Exact | Calendar exact | False calls | Calendar fixed / lost | False calls prevented / introduced |
|---|---:|---:|---:|---:|---:|
| Validation | +8.57 ± 2.55 | +50.13 ± 10.80 | +0.00 ± 0.00 | 188 / 0 | 0 / 0 |
| Earlier wording check | +29.38 ± 5.41 | +95.00 ± 0.00 | -20.00 ± 6.61 | 57 / 0 | 29 / 5 |
| Fresh challenge | +17.08 ± 6.82 | +20.00 ± 18.78 | -17.50 ± 3.82 | 36 / 0 | 64 / 1 |

## Seed results

Each pair shows v2 → v3. Counts use the denominators in the column labels below.

| Set | Seed | Exact / requests | Calendar / events | False / negatives | Newly correct / wrong |
|---|---:|---:|---:|---:|---:|
| Validation | 17 | 896 → 982 / 1000 | 62 → 125 / 125 | 0 → 0 / 250 | 104 / 18 |
| Validation | 29 | 885 → 996 / 1000 | 49 → 125 / 125 | 0 → 0 / 250 | 112 / 1 |
| Validation | 43 | 902 → 962 / 1000 | 76 → 125 / 125 | 0 → 0 / 250 | 77 / 17 |
| Earlier wording check | 17 | 99 → 136 / 160 | 0 → 19 / 20 | 6 → 1 / 40 | 44 / 7 |
| Earlier wording check | 29 | 86 → 138 / 160 | 0 → 19 / 20 | 11 → 2 / 40 | 59 / 7 |
| Earlier wording check | 43 | 87 → 139 / 160 | 0 → 19 / 20 | 14 → 4 / 40 | 59 / 7 |
| Fresh challenge | 17 | 168 → 205 / 240 | 54 → 60 / 60 | 23 → 6 / 120 | 40 / 3 |
| Fresh challenge | 29 | 144 → 203 / 240 | 35 → 60 / 60 | 31 → 5 / 120 | 61 / 2 |
| Fresh challenge | 43 | 169 → 196 / 240 | 55 → 60 / 60 | 29 → 9 / 120 | 32 / 5 |

## Calendar errors and false calls

The first four columns of errors account for every missed calendar request. The final two columns count actions emitted where the required answer was a non-call.

| Set | Model | Clarified or refused | Wrong fields | Other action | Invalid or unfinished | Should clarify | Should refuse |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | v2 | 162 | 24 | 0 | 2 | 0 | 0 |
| Validation | v3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Earlier wording check | v2 | 58 | 2 | 0 | 0 | 18 | 13 |
| Earlier wording check | v3 | 3 | 0 | 0 | 0 | 2 | 5 |
| Fresh challenge | v2 | 17 | 19 | 0 | 0 | 31 | 52 |
| Fresh challenge | v3 | 0 | 0 | 0 | 0 | 2 | 18 |

## Exact answers by tool

Each cell gives v2 → v3 and the number of attempts.

| Tool | Validation | Earlier wording check | Fresh challenge |
|---|---:|---:|---:|
| Calendar event | 187 → 375 / 375 | 0 → 57 / 60 | 144 → 180 / 180 |
| Alarm | 375 → 375 / 375 | 6 → 51 / 60 | 30 → 33 / 36 |
| Timer | 373 → 375 / 375 | 49 → 53 / 60 | 36 → 36 / 36 |
| Heating | 375 → 375 / 375 | 35 → 43 / 60 | 36 → 31 / 36 |
| Lighting | 375 → 375 / 375 | 51 → 49 / 60 | 36 → 35 / 36 |
| Shopping | 331 → 341 / 375 | 54 → 52 / 60 | 36 → 36 / 36 |
| Clarify | 300 → 375 / 375 | 37 → 53 / 60 | 134 → 175 / 180 |
| Unsupported | 367 → 349 / 375 | 40 → 55 / 60 | 29 → 78 / 180 |

## Local performance

Each measurement used a fresh one-thread CPU process, FP32 weights, batch one and three disjoint warm-ups. Request latency includes tokenization, greedy decoding and parsing. Values below average the three seeds’ measurements. Response lengths can change. Peak memory is the process high-water mark before the separate validation loss pass.

| Set | Model | Median ms | p95 ms | Correct/s | Peak MiB | Valid schema |
|---|---|---:|---:|---:|---:|---:|
| Validation | v2 | 15.57 | 21.54 | 64.62 | 303.3 | 99.60% |
| Validation | v3 | 15.60 | 21.83 | 68.16 | 302.9 | 100.00% |
| Earlier wording check | v2 | 13.98 | 17.60 | 46.58 | 302.1 | 98.96% |
| Earlier wording check | v3 | 15.20 | 21.20 | 63.49 | 301.6 | 99.58% |
| Fresh challenge | v2 | 14.61 | 21.46 | 49.28 | 302.4 | 96.94% |
| Fresh challenge | v3 | 11.51 | 23.06 | 64.40 | 301.8 | 99.86% |

Mean validation loss changed from 0.03658 to 0.00341 nats per response token. Both models have 10,098,944 parameters and reserve 0.75 MiB for a 128-token cache.

## Training and selection

Each v3 run started from the matching verified v2 weights and a fresh AdamW optimizer. The 65,536-example fine-tune combined 15,360 replay examples, 28,672 complete commands, 14,336 variants missing a required detail and 7,168 unsupported operations. The training examples varied field order, punctuation and capitalization. There were 1,024 additional updates per seed at batch 64, with 5% warm-up and cosine decay from 0.00024 to 0.000024. All weights were trained on the local Apple GPU.

| Seed | Additional training (s) | Training tokens | Supervised tokens | Weights |
|---|---:|---:|---:|---|
| 17 | 133.2 | 2,674,227 | 1,072,048 | [v2](../../runs/mqa-accuracy-v2/mqa-views-17-mps/model.pt) · [v3](../../runs/mqa-calendar-v3/seed-17/model.pt) |
| 29 | 140.3 | 2,674,227 | 1,072,048 | [v2](../../runs/mqa-accuracy-v2/mqa-views-29-mps/model.pt) · [v3](../../runs/mqa-calendar-v3/seed-29/model.pt) |
| 43 | 136.8 | 2,674,227 | 1,072,048 | [v2](../../runs/mqa-accuracy-v2/mqa-views-43-mps/model.pt) · [v3](../../runs/mqa-calendar-v3/seed-43/model.pt) |

Use final weights only. Require higher exact at every validation seed, higher pooled calendar exact on validation and prior stress, no increase in validation false calls, and higher pooled exact with strictly fewer false calls on prior stress. Use the new challenge only after selection. No retuning on challenge results.

The rule selected **v3**. Seed 17 was fixed for previews. The comparison used the final weights at each seed. Freshly measured v2 predictions matched every historical response on validation and the earlier wording check. All runs used the same greedy decoder with a 64-token limit. No repair or action dispatch ran.

The fresh challenge consists of 60 complete events, 60 incomplete requests, 60 unsupported operations and 12 examples for each of the other five actions. A separate model instance wrote the examples without seeing the prompts, training code or results. Two duplicate prompts were replaced before scoring. The frozen challenge has no normalized overlap with the training or previous evaluation inputs checked. The original released test split was unused. These synthetic results do not establish safety on real user requests.

[Training plan](../../runs/mqa-calendar-v3/plan.json) · [Decision](../../runs/mqa-calendar-v3/selection.json) · [Challenge manifest](../../runs/mqa-calendar-v3/challenge-manifest.json) · [Comparison data](summary.json) · [Per-request evidence](../../runs/mqa-calendar-v3/bench/) · [Reproduction guide](../../LOCAL.md#calendar-focused-fine-tuning)
