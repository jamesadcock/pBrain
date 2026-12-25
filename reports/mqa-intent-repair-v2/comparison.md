# Calendar creation, cancellation and clarification

Instruction v2 **passed** the development checks against instruction v1. MQA v5 remains the default preview and appears below as a second reference. The three v2 models each continued from their own v1 checkpoint.

On fresh requests, exact creations increased from **335 to 347** out of 360. The new model asked for details on **180/180** incomplete calendar attempts. False calls on incomplete requests fell from 5 to 1, but cancellation errors increased from 0 to 1. Total false calls went from **17 to 18 out of 900**. Keep human review for every action.

## Fresh evaluation

Each model answered the same 480 independent synthetic requests at seeds 17, 29 and 43. Counts pool three attempts per request. The 80 contrast pairs use 40 paired wording patterns. The three seeds and recurring sentence patterns limit how broadly these rates generalize.

![Paired results across three seeds](comparison.svg)

| Model | Exact overall | Exact creations | Cancellations rejected | Asked to clarify | False calls |
|---|---:|---:|---:|---:|---:|
| MQA v5 | 1,258/1,440 (87.36%) | 292/360 (81.11%) | 238/240 (99.17%) | 342/360 (95.00%) | 42/900 (4.67%) |
| Instruction v1 | 1,337/1,440 (92.85%) | 335/360 (93.06%) | 240/240 (100.00%) | 327/360 (90.83%) | 17/900 (1.89%) |
| Instruction v2 | 1,376/1,440 (95.56%) | 347/360 (96.39%) | 239/240 (99.58%) | 346/360 (96.11%) | 18/900 (2.00%) |

An exact creation requires the correct event title, weekday and time. Cancellations, edits and lookups should return `unsupported` because the tool schema only supports creating events. An incomplete supported request must return `clarify`. A false call is any schema-valid action on a request needing clarification or refusal, even if generation omitted the end token. Every exact response must also end correctly. No actions were executed.

### What changed on the same requests

| Request type | v1 exact | v2 exact | v1 → v2 false calls | Corrected / lost | False calls prevented / introduced |
|---|---:|---:|---:|---:|---:|
| Create event | 335/360 | 347/360 | — | 13 / 1 | — |
| Cancel or remove | 240/240 | 239/240 | 0 → 1 of 240 | 0 / 1 | 0 / 1 |
| Modify event | 108/120 | 106/120 | 12 → 14 of 120 | 0 / 2 | 0 / 2 |
| Calendar question | 120/120 | 118/120 | 0 → 2 of 120 | 0 / 2 | 0 / 2 |
| Incomplete request | 327/360 | 346/360 | 5 → 1 of 360 | 25 / 6 | 5 / 1 |
| Other supported | 156/180 | 172/180 | — | 18 / 2 | — |
| Other unsupported | 51/60 | 48/60 | 0 → 0 of 60 | 2 / 5 | 0 / 0 |

### Results by seed

Each arrow compares instruction v1 with v2. The final column includes all 300 no-action prompts per seed.

| Seed | Exact / 480 | Created / 120 | Rejected cancellations / 80 | Clarified / 120 | False calls / 300 |
|---|---:|---:|---:|---:|---:|
| 17 | 450 → 453 | 112 → 113 | 80 → 79 | 113 → 115 | 5 → 8 |
| 29 | 443 → 465 | 112 → 119 | 80 → 80 | 107 → 117 | 4 → 4 |
| 43 | 444 → 458 | 111 → 115 | 80 → 80 | 107 → 114 | 8 → 6 |

Change in percentage points, v2 minus v1. The spread is the sample standard deviation of three paired seed differences.

| Overall | Creation | Cancellation | Clarification | False calls |
|---:|---:|---:|---:|---:|
| +2.71 ± 1.99 | +3.33 ± 2.50 | -0.42 ± 0.72 | +5.28 ± 3.37 | +0.11 ± 0.84 |

### Missing details by requested action

Only an exact clarification gets credit. The optional English follow-up in the terminal preview comes from a separate display helper and is excluded from every benchmark.

| Request | Attempts | v5 clarify | v1 clarify | v2 clarify | v2 false calls |
|---|---:|---:|---:|---:|---:|
| Calendar event | 180 | 180 | 165 | 180 | 0 |
| Alarm | 36 | 34 | 34 | 36 | 0 |
| Timer | 36 | 30 | 31 | 33 | 0 |
| Heating | 36 | 32 | 29 | 30 | 0 |
| Lighting | 36 | 34 | 32 | 32 | 0 |
| Shopping | 36 | 32 | 36 | 35 | 1 |

### Same event, different request

A pair only passes when both the creation and the unsupported operation are exact.

| Paired operation | Attempts | MQA v5 | v1 | v2 |
|---|---:|---:|---:|---:|
| Cancel or remove | 144 | 122 | 137 | 137 |
| Modify event | 48 | 35 | 42 | 46 |
| Calendar question | 48 | 44 | 48 | 46 |
| **Total** | **240** | 201 | 227 | 229 |

### Remaining v2 errors

- **Create event** · 13 × unsupported. “I'd like the choir slot at 19:00 on Wednesday booked.” returned `{"tool":"unsupported","args":{}}` on seed 17.
- **Cancel or remove** · 1 × add_event. “I need choir called off for Saturday at 18:45.” returned `{"tool":"add_event","args":{"day":"saturday","time":"18:45","title":"choir"}}` on seed 17.
- **Modify event** · 14 × add_event. “Add Sam to the guest list for training at 10:30 on Saturday.” returned `{"tool":"add_event","args":{"day":"saturday","time":"10:30","title":"training"}}` on seed 17.
- **Calendar question** · 2 × add_event. “On Friday, could you see if I've got gym at 07:45?” returned `{"tool":"add_event","args":{"day":"friday","time":"07:45","title":"gym"}}` on seed 17.
- **Incomplete request** · 11 × unsupported, 2 × invalid, 1 × add_item. “Could you list 10 of these under groceries?” returned `{"tool":"add_item","args":{"item":"pencils","quantity":10}}` on seed 17.
- **Other supported** · 8 × unsupported. “We're out of pears. Add 8 to the grocery list.” returned `{"tool":"unsupported","args":{}}` on seed 17.
- **Other unsupported** · 12 × clarify. “Translate the word swimming into French.” returned `{"tool":"clarify","args":{}}` on seed 17.

See [the complete error lists](summary.json) for every missed request, expected tool, actual output, seed and false-call flag.

## How the decision was made

Use the three final checkpoints. Compare pooled paired counts against instruction v1. Require no loss of validation exact or event matches, zero validation false calls and all nine preview checks. Across the four earlier wording sets combined require more exact creations, no loss of overall exact matches, no increase in false calls and no loss of exact clarifications. Require fewer cancellation false calls across the three sets with labeled cancellations. Freeze selection before measuring the new 480 requests. Keep the v5 default and all prior runs intact.

Book-club previews matched on 9 of 9 attempts. All previous sets, including the earlier 400 requests, were development data. The decision was saved before inference on the fresh 480. No model or threshold was adjusted on the new results.

| Check | Result |
|---|---|
| Preserve validation exact matches | Pass |
| Preserve validation creations | Pass |
| Zero validation false calls | Pass |
| Preserve wording exact matches | Pass |
| More exact creations on earlier wording sets | Pass |
| No increase in wording false calls | Pass |
| Preserve wording clarifications | Pass |
| Fewer actions on cancellations | Pass |
| All nine previews exact | Pass |

### Prior requests

Each cell compares v1 → v2. Cancellations have explicit group labels on the three calendar-focused sets only.

| Development set | Exact | Created | Clarified | False calls on cancellations | All false calls |
|---|---:|---:|---:|---:|---:|
| Validation | 2993 → 3000 of 3000 | 375 → 375 of 375 | 368 → 375 of 375 | — | 7 → 0 of 750 |
| Wording | 409 → 444 of 480 | 57 → 59 of 60 | 56 → 60 of 60 | — | 0 → 0 of 120 |
| Calendar intent | 631 → 638 of 648 | 140 → 144 of 144 | 142 → 144 of 144 | 0 → 0 of 72 | 1 → 2 of 324 |
| Operations | 1053 → 1063 of 1080 | 265 → 269 of 270 | 179 → 179 of 180 | 0 → 0 of 120 | 7 → 4 of 540 |
| Prior 400 | 1082 → 1145 of 1200 | 272 → 296 of 300 | 175 → 178 of 180 | 5 → 0 of 120 | 25 → 7 of 600 |
| Four wording sets pooled | 3175 → 3290 of 3408 | 734 → 768 of 774 | 552 → 561 of 564 | 5 → 0 of 312 | 33 → 13 of 1584 |

## Cost and reproducibility

Each fit used the seed-matched v1 instruction model, descended from the same 200M-token base. The 4,096-token vocabulary, model architecture, loss mask and greedy decoding stayed fixed. New AdamW state, FP32 MPS, 1,024 steps, batch 64, microbatch 16, 5% linear warm-up and cosine decay from 0.000105 to 0.0000105. Half of the 65,536 examples are distinct v1 training requests. The remaining examples use training slots to contrast complete and incomplete commands and unsupported operations. The 480 fresh requests passed normalized exclusion checks against earlier data and the new training set. The original command test split stayed closed.

| Seed | Training s | Peak MPS driver MiB | v1 validation loss | v2 validation loss | Export |
|---|---:|---:|---:|---:|---|
| 17 | 86.8 | 1521.7 | 0.000012 | 0.000002 | [Model](../../runs/mqa-intent-repair-v2/seed-17/model.pt) |
| 29 | 85.5 | 1457.7 | 0.001009 | 0.000018 | [Model](../../runs/mqa-intent-repair-v2/seed-29/model.pt) |
| 43 | 90.3 | 1457.7 | 0.000008 | 0.000001 | [Model](../../runs/mqa-intent-repair-v2/seed-43/model.pt) |

Validation loss is measured in nats per response token with the same 4,096-entry tokenizer for v1 and v2. The v5 reference uses its own original 815-entry tokenizer. Development responses for v1 and v5 were verified and rescored from immutable local journals. All three models ran afresh on the new set in rotating order, using one CPU thread, FP32 and three warm-ups per trial.

| Model | Mean median ms | Mean p95 ms | Exact responses/s | Valid schema | Peak RSS MiB, mean |
|---|---:|---:|---:|---:|---:|
| MQA v5 | 7.70 | 22.57 | 73.20 | 99.24% | 306.6 |
| Instruction v1 | 10.91 | 31.75 | 56.01 | 99.79% | 306.4 |
| Instruction v2 | 10.82 | 31.17 | 57.47 | 99.86% | 306.3 |

The latency columns average each seed’s median and 95th percentile. The timer includes tokenization, cached greedy generation, decoding and schema checks. Memory is process peak resident size. These synthetic requests cover 24 event titles, weekdays and 15-minute time slots. Human review remains necessary even when JSON is valid.

[Local commands](../../LOCAL.md#calendar-and-clarification-follow-up) · [Training plan](../../runs/mqa-intent-repair-v2/plan.json) · [Decision](../../runs/mqa-intent-repair-v2/selection.json) · [Overlap audit](../../runs/mqa-intent-repair-v2/challenge-manifest.json) · [Prediction journals](../../runs/mqa-intent-repair-v2/bench/) · [Tokenizer](../../runs/mqa-pretrain-v1/export/tokenizer.json)
