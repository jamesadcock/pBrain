# MQA Instruction v3b · Editing an event or booking a new one

**The fresh comparison met all three objectives.** On 600 fresh requests across three seeds, false calls on edits changed from **127 to 32 out of 540**. Correct bookings changed from **499 to 502 out of 540**. Across all requests requiring no action, false calls changed from 133 to 40 out of 1,080.

The most direct error, creating a new event when the user wanted to edit an existing one, fell from **119 to 28 out of 540**. The other 4 v3b actions on edits were timer calls. On the separate validation set, seed 43 refused a valid request to heat the guest room. That one error kept v2 selected under the original rule. Existing defaults remain unchanged.

![Booking accuracy and false calls by model](comparison.svg)

## Fresh results

Each of three seeds answered the same requests. Counts pool model responses, so the 1,800 attempts per model cover 600 unique synthetic requests. The 144 contrast pairs use 72 phrasing patterns. Shared prompts and repeated patterns limit generalization.

| Model | Correct bookings | Edits rejected | False calls on edits | All false calls | Exact overall |
|---|---:|---:|---:|---:|---:|
| Instruction v2 | 499/540 (92.41%) | 328/540 (60.74%) | 127/540 (23.52%) | 133/1,080 (12.31%) | 1,497/1,800 (83.17%) |
| Instruction v3b | 502/540 (92.96%) | 461/540 (85.37%) | 32/540 (5.93%) | 40/1,080 (3.70%) | 1,638/1,800 (91.00%) |

The schema supports creating events. Editing, cancelling and looking up existing events require an exact `unsupported` reply. Incomplete supported requests require `clarify`. No action is executed. A false call is any schema-valid action on a no-action prompt, even if an end token is missing. Exact match requires a valid response, correct arguments and an end token.

### Are the same details interpreted differently?

Each pair keeps the title, weekday and time fixed. Both the legitimate booking and the unsupported operation must be exact for a pair to pass.

| Other request | Paired attempts | v2 both correct | v3b both correct |
|---|---:|---:|---:|
| Change an event | 360 | 216 | 313 |
| Cancel an event | 36 | 36 | 36 |
| Calendar question | 36 | 30 | 28 |
| **All pairs** | **432** | **282** | **377** |

### Seed results

Arrows show the change from the exact v2 parent to its v3b continuation.

| Seed | Booked / 180 | Unwanted calls on edits / 180 | All false calls / 360 | Both sides correct on edit pairs / 120 | Exact / 600 |
|---|---:|---:|---:|---:|---:|
| 17 | 164 → 167 | 34 → 11 | 36 → 15 | 76 → 103 | 507 → 549 |
| 29 | 167 → 167 | 41 → 5 | 43 → 7 | 73 → 108 | 497 → 550 |
| 43 | 168 → 168 | 52 → 16 | 54 → 18 | 67 → 102 | 493 → 539 |

V3b minus v2 in percentage points, with the sample standard deviation across three paired seeds. The spread describes seed variation on these prompts.

| Created | Edits rejected | Unwanted calls on edits | All false calls | Exact overall |
|---:|---:|---:|---:|---:|
| +0.56 ± 0.96 | +24.63 ± 1.60 | -17.59 ± 4.17 | -8.61 ± 2.41 | +7.83 ± 0.93 |

### Edits by type

| Type | Attempts | v2 false calls | v3b false calls | v2 exact | v3b exact |
|---|---:|---:|---:|---:|
| Title | 45 | 20 | 18 | 25 | 27 |
| Duration | 60 | 16 | 4 | 43 | 56 |
| Time | 93 | 4 | 4 | 85 | 84 |
| Availability | 15 | 6 | 3 | 9 | 12 |
| Description | 36 | 10 | 2 | 13 | 31 |
| Location | 51 | 21 | 1 | 19 | 44 |
| Attachment | 9 | 0 | 0 | 9 | 9 |
| Color | 6 | 2 | 0 | 4 | 6 |
| Conference | 45 | 12 | 0 | 24 | 36 |
| Guest | 75 | 21 | 0 | 35 | 69 |
| Recurrence | 45 | 10 | 0 | 26 | 36 |
| Reminder | 36 | 5 | 0 | 30 | 36 |
| RSVP | 9 | 0 | 0 | 0 | 9 |
| Visibility | 15 | 0 | 0 | 6 | 6 |

Title changes accounted for 18 of v3b’s 32 unintended actions on edits. Guest-list changes triggered no calls in 75 attempts, down from 21. Six guest-list replies still failed to reject the edit exactly.

### Paired errors and recoveries

V3b prevented 95 false calls and introduced 2. It recovered 6 bookings and lost 3. A malformed answer or request for clarification on an edit never earns credit for correctly recognizing that edit.

| Intent | Attempts | Exact v2 → v3b | Corrected / lost | False calls v2 → v3b | Prevented / introduced |
|---|---:|---:|---:|---:|---:|
| Change an event | 540 | 328 → 461 | 134 / 1 | 127 → 32 | 95 / 0 |
| Create an event | 540 | 499 → 502 | 6 / 3 | — | — |
| Cancel an event | 144 | 144 → 144 | 0 / 0 | 0 → 0 | 0 / 0 |
| Calendar question | 108 | 90 → 95 | 7 / 2 | 6 → 8 | 0 / 2 |
| Incomplete request | 252 | 240 → 238 | 0 / 2 | 0 → 0 | 0 / 0 |
| Other supported | 180 | 171 → 170 | 2 / 3 | — | — |
| Other unsupported | 36 | 25 → 28 | 4 / 1 | 0 → 0 | 0 / 0 |

### Remaining v3b errors

- **Change an event** · 41 × clarify, 28 × add_event, 6 × invalid, 4 × set_timer. For “Put study group in place of the current title for the booking on Thursday at 19:45.” seed 17 returned `{"tool":"add_event","args":{"day":"thursday","time":"19:45","title":"study group"}}`.
- **Create an event** · 37 × unsupported, 1 × add_event. For “I haven't put book club on my calendar yet. Please do that for Monday at 20:45.” seed 17 returned `{"tool":"unsupported","args":{}}`.
- **Cancel an event** · All attempts exact.
- **Calendar question** · 8 × add_event, 5 × clarify. For “I want to see the calendar entry for gym at 15:30 on Thursday.” seed 17 returned `{"tool":"add_event","args":{"day":"thursday","time":"15:30","title":"gym"}}`.
- **Incomplete request** · 14 × unsupported. For “Put yoga on my calendar this Tuesday. I'll tell you the time later.” seed 17 returned `{"tool":"unsupported","args":{}}`.
- **Other supported** · 10 × unsupported. For “Please take the office lighting to 72%.” seed 17 returned `{"tool":"unsupported","args":{}}`.
- **Other unsupported** · 8 × clarify. For “Please translate good morning into Italian.” seed 17 returned `{"tool":"clarify","args":{}}`.

The [machine-readable report](summary.json) contains every error, target and prediction. Review the JSON before acting. Even a schema-valid booking can be unintended.

## Development decision

V3b **did not pass** the checks fixed before the new evaluation. The original MQA v5 preview stays unchanged. The paired control throughout this study is Instruction v2.

Compare all three final checkpoints with their seed-matched Instruction v2 controls. Preserve validation exact and calendar matches with zero validation false calls. Across the five previous wording sets combined require no loss of exact creations or overall exact matches and strictly fewer false calls. Across the four sets with labeled edits require fewer calls on modifications and no increase on cancellations. Require all nine book-club probes. Freeze this development decision before the 600 fresh requests. Retain the existing preview default and do not tune on the new evaluation.

| Check | Result |
|---|---|
| Preserve validation exact matches | Fail |
| Preserve validation creations | Pass |
| Zero validation false calls | Pass |
| Preserve overall exact matches | Pass |
| Preserve calendar creations | Pass |
| Fewer false calls overall | Pass |
| No increase in false calls on cancellations | Pass |
| Fewer false calls on edits | Pass |
| All nine book-club checks | Pass |

### Prior sets

Each cell shows v2 → v3b. Only four previous sets have separate labels for edit requests. V2 predictions on these six development sets came from its verified original journals and were rescored on identical requests. The original test split stayed closed.

| Set | Exact | Created | False calls on edits | All false calls | Clarify |
|---|---:|---:|---:|---:|---:|
| Validation | 3000 → 2999 of 3000 | 375 → 375 of 375 | — | 0 → 0 of 750 | 375 → 375 of 375 |
| Wording | 444 → 439 of 480 | 59 → 60 of 60 | — | 0 → 0 of 120 | 60 → 60 of 60 |
| Calendar intent | 638 → 632 of 648 | 144 → 143 of 144 | 0 → 0 of 36 | 2 → 1 of 324 | 144 → 144 of 144 |
| Operations | 1063 → 1065 of 1080 | 269 → 270 of 270 | 3 → 0 of 72 | 4 → 1 of 540 | 179 → 179 of 180 |
| Earlier 400 | 1145 → 1145 of 1200 | 296 → 297 of 300 | 2 → 0 of 96 | 7 → 5 of 600 | 178 → 178 of 180 |
| Earlier 480 | 1376 → 1404 of 1440 | 347 → 360 of 360 | 14 → 0 of 120 | 18 → 3 of 900 | 346 → 344 of 360 |
| Five wording sets pooled | 4666 → 4685 of 4848 | 1115 → 1130 of 1134 | 19 → 0 of 324 | 31 → 10 of 2484 | 907 → 905 of 924 |

### Why a second pass was trained

The [first pass](../../runs/mqa-instruction-v3/selection.json) reduced false calls on earlier wording sets but lost legitimate bookings. V3b restarted from the original v2 weights, with fewer updates, a lower learning rate and extra indirect booking examples. The first pass was excluded from the fresh evaluation. Both decisions were frozen before scoring the same 600 new prompts.

| Five prior wording sets | Exact overall | Bookings | Calls on edits | All false calls |
|---|---:|---:|---:|---:|
| v2 | 4,666/4,848 (96.25%) | 1,115/1,134 (98.32%) | 19/324 (5.86%) | 31/2,484 (1.25%) |
| First pass | 4,658/4,848 (96.08%) | 1,089/1,134 (96.03%) | 0/324 (0.00%) | 7/2,484 (0.28%) |
| v3b | 4,685/4,848 (96.64%) | 1,130/1,134 (99.65%) | 0/324 (0.00%) | 10/2,484 (0.40%) |

## Local training and performance

Each v3b model continued from the corresponding v2 export with fresh AdamW state. Both arms use the same 10,098,944-parameter architecture and 4,096-entry tokenizer. The three seeds share one 200M-token pretrained ancestor. No answer rewriting, rejection filter or confidence threshold was added. Only raw greedy predictions count.

The first pass ran 768 updates on 24,576 v2 examples and 12,288 paired contrasts per seed. The shorter pass used 16,384 v2 replay examples, 6,144 pairs from the first pass and 4,096 new examples of indirect bookings. The pairs include 4,608 edits, 512 queries, 512 cancellations and 512 incomplete bookings. The second pass ran 512 FP32 MPS updates, batch 64, microbatch 16, 5% warm-up and cosine decay from 0.000055 to 0.0000055. Loss covers response tokens and EOS only.

| Seed | Training s | Peak driver MiB | v2 validation nats/token | v3b validation nats/token | Export |
|---|---:|---:|---:|---:|---|
| 17 | 48.73 | 1488.7 | 0.0000017 | 0.0000053 | [Weights](../../runs/mqa-instruction-v3b/seed-17/model.pt) |
| 29 | 47.80 | 1520.7 | 0.0000181 | 0.0000090 | [Weights](../../runs/mqa-instruction-v3b/seed-29/model.pt) |
| 43 | 48.51 | 1457.7 | 0.0000010 | 0.0001660 | [Weights](../../runs/mqa-instruction-v3b/seed-43/model.pt) |

All six fresh trials ran locally on one CPU thread in FP32, with three warm-ups and alternating model order by seed. Timed work includes tokenization, generation, decoding and schema validation. The following figures average the three per-seed measurements.

| Model | Median ms | p95 ms | Exact responses/s | Valid schema | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| Instruction v2 | 11.60 | 32.01 | 45.00 | 99.67% | 306.7 |
| Instruction v3b | 10.97 | 31.09 | 52.73 | 99.67% | 306.3 |

The new evaluation intentionally contains many edits. The overall rates depend on that mix and should not be compared across different benchmarks. The schema limits event titles to 24 options and uses weekdays and quarter-hour times. Use fresh prompts for future tuning studies.

[Local commands](../../LOCAL.md#instruction-v3-bookings-and-edits) · [Plan](../../runs/mqa-instruction-v3b/plan.json) · [Decision](../../runs/mqa-instruction-v3b/selection.json) · [Overlap checks](../../runs/mqa-instruction-v3b/challenge-manifest.json) · [Raw predictions](../../runs/mqa-instruction-v3b/bench/) · [Tokenizer](../../runs/mqa-pretrain-v1/export/tokenizer.json)
