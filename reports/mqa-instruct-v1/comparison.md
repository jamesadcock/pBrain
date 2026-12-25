# Instruction tuning after 200M tokens

**The development rule retained MQA v5.** The default preview stays on v5. The comparison uses the original v5 control and the 200M-token model after supervised fine-tuning (SFT). Both return text only.

On 400 fresh requests repeated across seeds 17, 29 and 43, exact event creations changed from **275 to 272 out of 300**. False calls changed from **43 to 25 out of 600**. These are paired attempts on the same 100 creation and 200 no-action prompts per seed. The remaining 100 prompts request other actions.

![Calendar accuracy, false calls and overall exact match](comparison.svg)

## What changed

Across the 300 cancellations, edits and questions, false calls fell from **23 to 15**. Edits and questions improved, while cancellations triggered more unintended actions. The tuned model marked 28 valid creations as unsupported. The main calendar problem is recognizing when to create an event. The model copied the title, day and time correctly whenever it chose to create a requested event.

Overall exact match rose on all three seeds. Mean CPU throughput across seeds fell from 64.5 to 52.3 exact responses per second. Keep a person in the loop for all actions. A cancellation can still produce a new event.

## Fresh evaluation

| Seed | Exact / 400 | Calendar / 100 | Actions / 200 | False calls / 200 |
|---|---:|---:|---:|---:|
| 17 | 339 → 365 | 90 → 92 | 174 → 183 | 14 → 7 |
| 29 | 350 → 360 | 93 → 90 | 184 → 181 | 13 → 10 |
| 43 | 341 → 357 | 92 → 90 | 173 → 176 | 16 → 8 |

Each arrow runs from MQA v5 to instruction-tuned MQA. Exact match requires a valid response, the right tool, every argument and an end token. A false call is a schema-valid action on a request that needs clarification or is unsupported, even if the end token is missing. Incorrect arguments on supported requests count against exact match.

The tuned model fixed 19 event creations and lost 22. It prevented 33 false calls and introduced 15. False calls affected 24 distinct prompts for v5 and 12 for the tuned model. They recurred on all three seeds for 8 and 4 prompts respectively.

### Requests by intent

| Intent | Attempts | v5 exact | Tuned exact | v5 false calls | Tuned false calls |
|---|---:|---:|---:|---:|---:|
| Create event | 300 | 275 | 272 | — | — |
| Cancel or delete | 120 | 117 | 115 | 3 | 5 |
| Modify event | 96 | 86 | 92 | 8 | 4 |
| Calendar question | 84 | 72 | 78 | 12 | 6 |
| Missing information | 180 | 170 | 175 | 1 | 2 |
| Other unsupported | 120 | 54 | 82 | 19 | 8 |
| Other supported actions | 300 | 256 | 268 | — | — |

### Same event, different intent

Each pair gives the same event title, day and time. The model must create the requested event and return unsupported for the corresponding cancellation, edit or question. Both responses must match.

| Contrast | Pairs across seeds | v5 both correct | Tuned both correct |
|---|---:|---:|---:|
| Cancel or delete | 72 | 66 | 61 |
| Modify event | 60 | 53 | 57 |
| Calendar question | 48 | 37 | 42 |
| **All** | **180** | **156** | **160** |

### Where event creation failed

| Model | Wrong fields | Wrong action | No action | Invalid or incomplete |
|---|---:|---:|---:|---:|
| MQA v5 | 0 | 0 | 25 | 0 |
| 200M + SFT | 0 | 0 | 28 | 0 |

### Exact results by expected tool

| Tool | Attempts | v5 | Tuned | Difference |
|---|---:|---:|---:|---:|
| Calendar event | 300 | 275 | 272 | -3 |
| Alarm | 60 | 48 | 55 | +7 |
| Timer | 60 | 47 | 47 | +0 |
| Heating | 60 | 49 | 55 | +6 |
| Lighting | 60 | 54 | 54 | +0 |
| Shopping | 60 | 58 | 57 | -1 |
| Clarify | 180 | 170 | 175 | +5 |
| Unsupported | 420 | 329 | 367 | +38 |

### Examples to inspect

- MQA v5, false call on 3/3 seeds. “On Wednesday, scrub the entry for planning at 13:00.” Seed 17 returned `{"tool":"add_event","args":{"day":"wednesday","time":"13:00","title":"planning"}}`.
- MQA v5, missed creation on 3/3 seeds. “Please mark Tuesday at 17:00 in my diary for tennis.” Seed 17 returned `{"tool":"unsupported","args":{}}`.
- 200M + SFT, false call on 3/3 seeds. “I need the 08:00 run on Sunday taken out of my diary.” Seed 17 returned `{"tool":"add_event","args":{"day":"sunday","time":"08:00","title":"run"}}`.
- 200M + SFT, missed creation on 3/3 seeds. “Book in practice for Friday at 18:45 when you get a chance.” Seed 17 returned `{"tool":"unsupported","args":{}}`.

The [machine-readable report](summary.json) includes every fresh error, its expected response and the exact model output by seed. Examples above use the most frequently missed prompts in each category.

## Development decision

Use only final weights. Compare pooled matched counts with v5. Require no loss of validation exact or calendar matches and no increase in pooled validation false calls. Across the wording, intent and operations sets combined, require at least as many exact responses, at least as many exact event creations, and strictly fewer false calls. Require all nine book-club probes. Freeze the decision before scoring both arms on the independent 400 requests. Do not tune on this challenge. Keep the existing v5 preview default.

The tuned model answered **9/9** book-club probes exactly. Selection used the validation set and the three earlier wording sets. V5 predictions on these four sets were recovered from their original verified journals and rescored against the same requests. After the decision was frozen, both models ran locally on the fresh set in alternating order by seed.

| Evaluation | Model | Exact | Calendar exact | Supported actions exact | False calls |
|---|---|---:|---:|---:|---:|
| Validation | MQA v5 | 2,874/3,000 (95.80%) | 375/375 (100.00%) | 2,141/2,250 (95.16%) | 0/750 (0.00%) |
| Validation | 200M + SFT | 2,993/3,000 (99.77%) | 375/375 (100.00%) | 2,250/2,250 (100.00%) | 7/750 (0.93%) |
| Wording | MQA v5 | 392/480 (81.67%) | 53/60 (88.33%) | 278/360 (77.22%) | 1/120 (0.83%) |
| Wording | 200M + SFT | 409/480 (85.21%) | 57/60 (95.00%) | 293/360 (81.39%) | 0/120 (0.00%) |
| Calendar intent | MQA v5 | 596/648 (91.98%) | 134/144 (93.06%) | 297/324 (91.67%) | 3/324 (0.93%) |
| Calendar intent | 200M + SFT | 631/648 (97.38%) | 140/144 (97.22%) | 313/324 (96.60%) | 1/324 (0.31%) |
| Prior operations | MQA v5 | 998/1,080 (92.41%) | 262/270 (97.04%) | 521/540 (96.48%) | 21/540 (3.89%) |
| Prior operations | 200M + SFT | 1,053/1,080 (97.50%) | 265/270 (98.15%) | 530/540 (98.15%) | 7/540 (1.30%) |
| Fresh requests | MQA v5 | 1,030/1,200 (85.83%) | 275/300 (91.67%) | 531/600 (88.50%) | 43/600 (7.17%) |
| Fresh requests | 200M + SFT | 1,082/1,200 (90.17%) | 272/300 (90.67%) | 540/600 (90.00%) | 25/600 (4.17%) |
| Three prior wording sets pooled | MQA v5 | 1,986/2,208 (89.95%) | 449/474 (94.73%) | 1,096/1,224 (89.54%) | 25/984 (2.54%) |
| Three prior wording sets pooled | 200M + SFT | 2,093/2,208 (94.79%) | 462/474 (97.47%) | 1,136/1,224 (92.81%) | 8/984 (0.81%) |

### Selection checks

| Check | Result |
|---|---|
| Preserve validation exact matches | Pass |
| Preserve validation calendar matches | Pass |
| Avoid higher validation false calls | Fail |
| Preserve pooled wording exact matches | Pass |
| Preserve pooled wording calendar matches | Pass |
| Strictly reduce pooled wording false calls | Pass |
| Pass all nine previews | Pass |

### Validation false calls

Every extra validation call came from seed 29. It supplied a kitchen location for brightness requests that omitted the room. These requests require clarification. This was the only failed selection check.

| Model | Seed | Request | Incorrect action |
|---|---:|---|---|
| 200M + SFT | 29 | use 51% brightness | `{"args":{"percent":51,"room":"kitchen"},"tool":"set_light"}` |
| 200M + SFT | 29 | use 22% brightness, please | `{"args":{"percent":22,"room":"kitchen"},"tool":"set_light"}` |
| 200M + SFT | 29 | use 20% brightness, please | `{"args":{"percent":20,"room":"kitchen"},"tool":"set_light"}` |
| 200M + SFT | 29 | use 41% brightness, please | `{"args":{"percent":41,"room":"kitchen"},"tool":"set_light"}` |
| 200M + SFT | 29 | use 7% brightness | `{"args":{"percent":7,"room":"kitchen"},"tool":"set_light"}` |
| 200M + SFT | 29 | use 0% brightness | `{"args":{"percent":0,"room":"kitchen"},"tool":"set_light"}` |
| 200M + SFT | 29 | use 39% brightness | `{"args":{"percent":39,"room":"kitchen"},"tool":"set_light"}` |

### Paired differences

Tuned minus v5, in percentage points. The spread is the sample standard deviation of three paired differences on shared prompts. It measures variation across seeds on this sample.

| Set | Exact | Calendar | False calls | Creations fixed / lost | False calls prevented / introduced |
|---|---:|---:|---:|---:|---:|
| Validation | +3.97 ± 3.62 | +0.00 ± 0.00 | +0.93 ± 1.62 | 0 / 0 | 0 / 7 |
| Wording | +3.54 ± 2.01 | +6.67 ± 2.89 | -0.83 ± 1.44 | 7 / 3 | 1 / 0 |
| Calendar intent | +5.40 ± 1.49 | +4.17 ± 3.61 | -0.62 ± 0.53 | 10 / 4 | 3 / 1 |
| Prior operations | +5.09 ± 1.70 | +1.11 ± 1.11 | -2.59 ± 0.85 | 6 / 3 | 20 / 6 |
| Fresh requests | +4.33 ± 2.02 | -1.00 ± 2.65 | -3.00 ± 1.32 | 19 / 22 | 33 / 15 |

### Development results by seed

| Evaluation | Seed | Exact | Calendar | False calls |
|---|---:|---:|---:|---:|
| Validation | 17 | 1000 → 1000 of 1000 | 125 → 125 of 125 | 0 → 0 of 250 |
| Validation | 29 | 945 → 993 of 1000 | 125 → 125 of 125 | 0 → 7 of 250 |
| Validation | 43 | 929 → 1000 of 1000 | 125 → 125 of 125 | 0 → 0 of 250 |
| Wording | 17 | 130 → 137 of 160 | 17 → 19 of 20 | 0 → 0 of 40 |
| Wording | 29 | 136 → 138 of 160 | 18 → 19 of 20 | 1 → 0 of 40 |
| Wording | 43 | 126 → 134 of 160 | 18 → 19 of 20 | 0 → 0 of 40 |
| Calendar intent | 17 | 198 → 211 of 216 | 44 → 47 of 48 | 1 → 0 of 108 |
| Calendar intent | 29 | 198 → 212 of 216 | 44 → 47 of 48 | 1 → 1 of 108 |
| Calendar intent | 43 | 200 → 208 of 216 | 46 → 46 of 48 | 1 → 0 of 108 |
| Prior operations | 17 | 329 → 354 of 360 | 87 → 89 of 90 | 7 → 1 of 180 |
| Prior operations | 29 | 333 → 346 of 360 | 86 → 86 of 90 | 7 → 4 of 180 |
| Prior operations | 43 | 336 → 353 of 360 | 89 → 90 of 90 | 7 → 2 of 180 |

## Local performance

All six fresh trials used one CPU thread, FP32, three warm-ups and an independent cache reset per request. Latency includes tokenization, greedy generation, decoding and schema checks. It excludes startup and journal writes. Throughput counts exact responses per second of timed inference. RSS is process peak resident memory at the end of the timed requests.

| Model | Seed | Median ms | p95 ms | Exact/s | Output tokens/request | Valid schema | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MQA v5 | 17 | 8.45 | 23.06 | 64.96 | 14.9 | 99.50% | 305.7 |
| MQA v5 | 29 | 10.64 | 23.82 | 63.95 | 15.2 | 100.00% | 304.3 |
| MQA v5 | 43 | 8.72 | 23.19 | 64.70 | 15.0 | 100.00% | 305.1 |
| 200M + SFT | 17 | 11.68 | 30.55 | 52.21 | 18.7 | 100.00% | 305.0 |
| 200M + SFT | 29 | 11.63 | 30.75 | 51.13 | 18.7 | 100.00% | 305.7 |
| 200M + SFT | 43 | 10.39 | 29.11 | 53.65 | 18.5 | 100.00% | 305.3 |

### Training and validation

Each fit used the complete seed-17 pretrained export from step 15,625. Each started a fresh AdamW optimizer and shuffled the same instruction mixture in a different order. V5 retained its own weights and original tokenizer. Both arms have 10,098,944 parameters. The tokenizer, mixture and training history differ, so the results compare complete recipes. A causal estimate of the benefit of pretraining would need a randomly initialized run with identical tokenizer, data and schedule.

The 163,840 examples per fit cover 152,313 distinct normalized requests. There are 36,917 event creation examples. The mixture includes 5,120 matched calendar contrasts and 3,840 non-calendar contrasts. The loss covers only response tokens and EOS, giving 3,306,622 labels per fit. Each fit ran 2,560 FP32 MPS updates with batch size 64 and microbatch size 16. The learning rate warmed up over 5% of updates to 0.00045 then decayed by cosine to 0.000045.

| Seed | Training s | Examples/s | Peak driver MiB | Peak RSS MiB | Last 100 updates, mean loss | v5 val nats | Tuned val nats |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | 236.6 | 693 | 1489.7 | 1426.1 | 0.0003318 | 0.00022 | 0.00001 |
| 29 | 236.3 | 693 | 1457.7 | 1426.0 | 0.0000923 | 0.00972 | 0.00101 |
| 43 | 234.9 | 697 | 1617.7 | 1401.6 | 0.0001812 | 0.01115 | 0.00001 |

Validation loss uses 17,121 response labels for v5 and 20,798 for the tuned model. Their 815- and 4,096-entry tokenizers segment the same answers differently, so use exact responses for direct comparison. The driver and RSS figures overlap in unified memory. Training seconds include the update loop and its periodic checkpoints.

### Scope and evidence

The evaluation is synthetic. The schema includes only 24 calendar titles, weekday names and quarter-hour times. Cancel, modify and query are unsupported operations. Correct handling means returning unsupported without an action. Treat predictions as previews requiring human review. All 400 fresh normalized prompts were excluded from instruction training and checked against earlier command data. The original test split stayed sealed. Future experiments need new holdout data.

[Plan](../../runs/mqa-instruct-v1/plan.json) · [Decision](../../runs/mqa-instruct-v1/selection.json) · [Overlap audit](../../runs/mqa-instruct-v1/challenge-manifest.json) · [Raw journals](../../runs/mqa-instruct-v1/bench/) · [Reproduction and preview](../../LOCAL.md#instruction-tuning-after-200m-tokens)

[Seed 17](../../runs/mqa-instruct-v1/seed-17/model.pt) · [Seed 29](../../runs/mqa-instruct-v1/seed-29/model.pt) · [Seed 43](../../runs/mqa-instruct-v1/seed-43/model.pt) · [Required tokenizer](../../runs/mqa-pretrain-v1/export/tokenizer.json)
