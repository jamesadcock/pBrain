# pBrain MQA · Calendar accuracy and false calls

**V3 retained the highest validation accuracy. V4 made fewer false calls on cancellation requests.** The predeclared rule kept v3 as the default. Use the experimental `--v4` preview when the cost of mistaking a cancellation for a creation matters most. Neither is safe for automatic dispatch.

On the final 216 synthetic requests, average exact match was 52.01% for v2, 81.64% for v3 and 86.11% for v4. V2 and v3 each made 61/324 false calls overall. V4 made 31/324. On cancellations alone, v3 increased false calls from 11 to 26 out of 72. V4 reduced them to 8.

## Final challenge

| Model | Exact match | Event creation | False calls | False calls on cancellations |
|---|---:|---:|---:|---:|
| v2 control | 337/648 (52.01%) | 44/144 (30.56%) | 61/324 (18.83%) | 11/72 (15.28%) |
| v3 default | 529/648 (81.64%) | 141/144 (97.92%) | 61/324 (18.83%) | 26/72 (36.11%) |
| v4 alternative | 558/648 (86.11%) | 132/144 (91.67%) | 31/324 (9.57%) | 8/72 (11.11%) |

![Comparison of control and final checkpoint](comparison.svg)

## Which model to use

The first stage (v3) fine-tuned each control on complete commands, missing details and unsupported operations. On a separate manual preview, every v3 seed tried to create an event when asked to cancel it. V4 added matched pairs differing only in the operation. It corrected all nine manual probes but lost more than the allowed percentage point of accuracy on the known sets. The last candidate averaged v3 and v4 weights equally within each seed. The architecture and decoder stayed fixed.

The midpoint returned 6/9 correct manual previews. It missed the preview requirement and lost more than one percentage point on the earlier wording check. No model was selected using the final challenge results.

| Candidate | Validation exact | Validation events | Earlier wording exact | Earlier wording events | Earlier false calls |
|---|---:|---:|---:|---:|---:|
| v2 control | 89.43% | 187/375 | 56.67% | 0/60 | 31/120 |
| v3 | 98.00% | 375/375 | 86.04% | 57/60 | 7/120 |
| v4 | 93.73% | 375/375 | 80.21% | 52/60 | 3/120 |
| Midpoint | 97.10% | 375/375 | 83.96% | 57/60 | 5/120 |

## Final challenge by intent

Each of 216 requests was answered once per seed. The 24 cancellation or deletion requests include matching creation requests with the same details. An exact response must distinguish a request for clarification from an unsupported operation. Both avoid dispatching an action.

| Request | Attempts | v2 exact | v3 exact | v4 exact | v2 false | v3 false | v4 false |
|---|---:|---:|---:|---:|---:|---:|---:|
| New event | 144 | 44 | 141 | 132 | — | — | — |
| Cancellation or deletion | 72 | 23 | 36 | 58 | 11 | 26 | 8 |
| Change request | 36 | 3 | 9 | 19 | 8 | 18 | 11 |
| Calendar query | 36 | 0 | 15 | 26 | 9 | 14 | 9 |
| Missing details | 144 | 113 | 142 | 142 | 23 | 2 | 1 |
| Other unsupported | 36 | 11 | 23 | 23 | 10 | 1 | 2 |
| Other actions | 180 | 143 | 163 | 158 | — | — | — |

## Final challenge by seed

Each cell shows the number of correct responses out of 216, followed by false calls out of 108 negatives.

| Seed | v2 control | v3 default | v4 alternative |
|---|---:|---:|---:|
| 17 | 117 / 16 | 182 / 17 | 188 / 10 |
| 29 | 106 / 22 | 176 / 19 | 184 / 11 |
| 43 | 114 / 23 | 171 / 25 | 186 / 10 |

The remaining tables compare the default against the control. The [v4 results](../mqa-intent-v4/comparison.md) include the same breakdown for the alternative.

## Accuracy by evaluation set

Each checkpoint answered every request once. Counts pool the same requests across seeds 17, 29 and 43. The three sets have different class balances and are reported separately. The prior wording check informed development. Only the fresh challenge was held out for this follow-up.

| Set | Model | Exact | Calendar exact | All actions exact | False calls |
|---|---|---:|---:|---:|---:|
| Validation | v2 | 2,683/3,000 (89.43%) | 187/375 (49.87%) | 2,016/2,250 (89.60%) | 0/750 (0.00%) |
| Validation | v3 | 2,940/3,000 (98.00%) | 375/375 (100.00%) | 2,216/2,250 (98.49%) | 0/750 (0.00%) |
| Earlier wording check | v2 | 272/480 (56.67%) | 0/60 (0.00%) | 195/360 (54.17%) | 31/120 (25.83%) |
| Earlier wording check | v3 | 413/480 (86.04%) | 57/60 (95.00%) | 305/360 (84.72%) | 7/120 (5.83%) |
| Fresh challenge | v2 | 337/648 (52.01%) | 44/144 (30.56%) | 187/324 (57.72%) | 61/324 (18.83%) |
| Fresh challenge | v3 | 529/648 (81.64%) | 141/144 (97.92%) | 304/324 (93.83%) | 61/324 (18.83%) |

Higher exact match is better. Lower false-call rate is better. A false call is a schema-valid action on an incomplete or unsupported request, even without an end token. Exact match needs a valid response, the correct tool and all arguments, and an end token.

## Paired changes

Values are percentage points for v3 minus v2, with sample standard deviation across the three seed differences. These describe seed variability on shared examples.

| Set | Exact | Calendar exact | False calls | Calendar fixed / lost | False calls prevented / introduced |
|---|---:|---:|---:|---:|---:|
| Validation | +8.57 ± 2.55 | +50.13 ± 10.80 | +0.00 ± 0.00 | 188 / 0 | 0 / 0 |
| Earlier wording check | +29.38 ± 5.41 | +95.00 ± 0.00 | -20.00 ± 6.61 | 57 / 0 | 29 / 5 |
| Fresh challenge | +29.63 ± 3.04 | +67.36 ± 8.42 | +0.00 ± 2.45 | 97 / 0 | 37 / 37 |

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
| Fresh challenge | 17 | 117 → 182 / 216 | 17 → 47 / 48 | 16 → 17 / 108 | 67 / 2 |
| Fresh challenge | 29 | 106 → 176 / 216 | 10 → 47 / 48 | 22 → 19 / 108 | 74 / 4 |
| Fresh challenge | 43 | 114 → 171 / 216 | 17 → 47 / 48 | 23 → 25 / 108 | 62 / 5 |

## Calendar errors and false calls

The first four columns of errors account for every missed calendar request. The final two columns count actions emitted where the required answer was a non-call.

| Set | Model | Clarified or refused | Wrong fields | Other action | Invalid or unfinished | Should clarify | Should refuse |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | v2 | 162 | 24 | 0 | 2 | 0 | 0 |
| Validation | v3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Earlier wording check | v2 | 58 | 2 | 0 | 0 | 18 | 13 |
| Earlier wording check | v3 | 3 | 0 | 0 | 0 | 2 | 5 |
| Fresh challenge | v2 | 86 | 12 | 2 | 0 | 23 | 38 |
| Fresh challenge | v3 | 2 | 1 | 0 | 0 | 2 | 59 |

## Exact answers by tool

Each cell gives v2 → v3 and the number of attempts.

| Tool | Validation | Earlier wording check | Fresh challenge |
|---|---:|---:|---:|
| Calendar event | 187 → 375 / 375 | 0 → 57 / 60 | 44 → 141 / 144 |
| Alarm | 375 → 375 / 375 | 6 → 51 / 60 | 15 → 35 / 36 |
| Timer | 373 → 375 / 375 | 49 → 53 / 60 | 35 → 36 / 36 |
| Heating | 375 → 375 / 375 | 35 → 43 / 60 | 33 → 27 / 36 |
| Lighting | 375 → 375 / 375 | 51 → 49 / 60 | 30 → 31 / 36 |
| Shopping | 331 → 341 / 375 | 54 → 52 / 60 | 30 → 34 / 36 |
| Clarify | 300 → 375 / 375 | 37 → 53 / 60 | 113 → 142 / 144 |
| Unsupported | 367 → 349 / 375 | 40 → 55 / 60 | 37 → 83 / 180 |

## Local performance

Each measurement used a fresh one-thread CPU process, FP32 weights, batch one and three disjoint warm-ups. Request latency includes tokenization, greedy decoding and parsing. Values below average the three seeds’ measurements. Response lengths can change. Peak memory is the process high-water mark before the separate validation loss pass.

| Set | Model | Median ms | p95 ms | Correct/s | Peak MiB | Valid schema |
|---|---|---:|---:|---:|---:|---:|
| Validation | v2 | 15.57 | 21.54 | 64.62 | 303.3 | 99.60% |
| Validation | v3 | 15.60 | 21.83 | 68.16 | 302.9 | 100.00% |
| Earlier wording check | v2 | 13.98 | 17.60 | 46.58 | 302.1 | 98.96% |
| Earlier wording check | v3 | 15.20 | 21.20 | 63.49 | 301.6 | 99.58% |
| Fresh challenge | v2 | 8.55 | 24.12 | 41.32 | 302.0 | 98.15% |
| Fresh challenge | v3 | 15.38 | 24.01 | 55.76 | 301.0 | 100.00% |

Mean validation loss changed from 0.03658 to 0.00341 nats per response token. Both models have 10,098,944 parameters and reserve 0.75 MiB for a 128-token cache.

## Saved models and evidence

Require every seed to beat v2 on validation exact, higher pooled exact on stress, higher calendar exact on both, zero validation false calls and fewer stress false calls than v2. Also require all three paired manual calendar previews correct per seed, no more false calls on stress than v3, and no more than 1.0 point lower pooled exact on either known set than v3. Use the new 216-request challenge once after selection. Exclude v3 challenge from selection.

The final decision was frozen before opening the 216-request challenge. All variants used the same greedy 64-token decoder with no repair. On the two known sets the original v2 measurements were reused after byte-level checks. For the new challenge, v2 ran once per seed and its measurements were shared. The v3 study’s separate 240-request challenge was used only for duplicate screening during this follow-up. The original released test set was left alone.

These are synthetic requests with a limited vocabulary. The results do not establish safety on human requests. Seed 17 is the designated example.

[Seed 17](../../runs/mqa-calendar-v3/seed-17/model.pt) · [Seed 29](../../runs/mqa-calendar-v3/seed-29/model.pt) · [Seed 43](../../runs/mqa-calendar-v3/seed-43/model.pt)

[First stage](../mqa-calendar-v3/comparison.md) · [Full cancellation update](../mqa-intent-v4/comparison.md) · [Selection](../../runs/mqa-intent-average/selection.json) · [Evidence](summary.json) · [Reproduction instructions](../../LOCAL.md#calendar-intent-follow-up)
