# MQA v5 · Calendar operations and false calls

**V5 passed selection**

On the fresh 360-request challenge, v4 and v5 made **67 and 21 false calls** in 540 no-action attempts. V5 handled **262/270** calendar creations correctly, compared with 261 for v4 and 261 for v3. Each of the 360 unique requests was answered by all three seed checkpoints per version.

![Accuracy, calendar creation and false-call rates by model](comparison.svg)

## Benchmark results

V4 is the matched control. V3 is the calendar reference. The three known cohorts informed development. The last cohort was scored after the decision was frozen. Results are kept separate because the sets have different mixes of requests.

| Set | Version | Exact responses | Calendar creations | All actions correct | False calls |
|---|---|---:|---:|---:|---:|
| Validation | v3 | 2,940/3,000 (98.00%) | 375/375 (100.00%) | 2,216/2,250 (98.49%) | 0/750 (0.00%) |
| Validation | v4 | 2,812/3,000 (93.73%) | 375/375 (100.00%) | 2,090/2,250 (92.89%) | 0/750 (0.00%) |
| Validation | v5 | 2,874/3,000 (95.80%) | 375/375 (100.00%) | 2,141/2,250 (95.16%) | 0/750 (0.00%) |
| Wording | v3 | 413/480 (86.04%) | 57/60 (95.00%) | 305/360 (84.72%) | 7/120 (5.83%) |
| Wording | v4 | 385/480 (80.21%) | 52/60 (86.67%) | 278/360 (77.22%) | 3/120 (2.50%) |
| Wording | v5 | 392/480 (81.67%) | 53/60 (88.33%) | 278/360 (77.22%) | 1/120 (0.83%) |
| Calendar intent | v3 | 529/648 (81.64%) | 141/144 (97.92%) | 304/324 (93.83%) | 61/324 (18.83%) |
| Calendar intent | v4 | 558/648 (86.11%) | 132/144 (91.67%) | 290/324 (89.51%) | 31/324 (9.57%) |
| Calendar intent | v5 | 596/648 (91.98%) | 134/144 (93.06%) | 297/324 (91.67%) | 3/324 (0.93%) |
| Fresh challenge | v3 | 871/1,080 (80.65%) | 261/270 (96.67%) | 520/540 (96.30%) | 133/540 (24.63%) |
| Fresh challenge | v4 | 953/1,080 (88.24%) | 261/270 (96.67%) | 518/540 (95.93%) | 67/540 (12.41%) |
| Fresh challenge | v5 | 998/1,080 (92.41%) | 262/270 (97.04%) | 521/540 (96.48%) | 21/540 (3.89%) |

Exact match requires a valid JSON response, the right operation, every argument correct and an end token. A false call is a schema-valid action on an incomplete or unsupported request, even if the model omitted the end token. Correctly declining a request and asking for clarification are different answers. Either avoids a false call.

## Fresh challenge by operation

Paired cells below give v4 → v5 counts. The number of attempts includes all three seeds.

| Request type | Attempts | Exact | False calls |
|---|---:|---:|---:|
| Create an event | 270 | 261 → 262 | — |
| Cancel or delete | 120 | 112 → 120 | 8 → 0 |
| Change an event | 72 | 39 → 64 | 31 → 6 |
| Calendar question | 72 | 45 → 54 | 12 → 4 |
| Missing details | 180 | 178 → 177 | 0 → 0 |
| Other unsupported | 96 | 61 → 62 | 16 → 11 |
| Other supported actions | 270 | 257 → 259 | — |

### Matched calendar pairs

The title, day and time are identical within each pair. A pair is correct only if the model both creates the requested event and returns the expected refusal for the contrasting operation.

| Opposing request | Pairs across seeds | v3 | v4 | v5 |
|---|---:|---:|---:|---:|
| Cancel or delete | 60 | 41 | 56 | 60 |
| Change an event | 36 | 5 | 22 | 31 |
| Calendar question | 36 | 8 | 25 | 33 |

## Changes against v4

Values are v5 minus v4 in percentage points, with sample standard deviation across the three paired seeds. Positive accuracy and negative false-call differences are improvements. Seed variability on the same examples does not measure uncertainty for new users.

| Set | Exact | Calendar exact | False calls | Events gained / lost | False calls prevented / added |
|---|---:|---:|---:|---:|---:|
| Validation | +2.07 ± 4.90 | +0.00 ± 0.00 | +0.00 ± 0.00 | 0 / 0 | 0 / 0 |
| Wording | +1.46 ± 2.95 | +1.67 ± 10.41 | -1.67 ± 1.44 | 4 / 3 | 3 / 1 |
| Calendar intent | +5.86 ± 1.07 | +1.39 ± 6.01 | -8.64 ± 0.53 | 6 / 4 | 28 / 0 |
| Fresh challenge | +4.17 ± 0.96 | +0.37 ± 0.64 | -8.52 ± 1.40 | 4 / 3 | 52 / 6 |

## Results by seed

The calendar counts show v3, v4 and v5 in order. Other columns show the v4 control and v5.

| Set | Seed | Exact v4 → v5 | Events v3 / v4 / v5 | False calls v4 → v5 |
|---|---:|---:|---:|---:|
| Validation | 17 | 943 → 1000 of 1000 | 125 / 125 / 125 of 125 | 0 → 0 of 250 |
| Validation | 29 | 905 → 945 of 1000 | 125 / 125 / 125 of 125 | 0 → 0 of 250 |
| Validation | 43 | 964 → 929 of 1000 | 125 / 125 / 125 of 125 | 0 → 0 of 250 |
| Wording | 17 | 126 → 130 of 160 | 19 / 19 / 17 of 20 | 1 → 0 of 40 |
| Wording | 29 | 130 → 136 of 160 | 19 / 17 / 18 of 20 | 1 → 1 of 40 |
| Wording | 43 | 129 → 126 of 160 | 19 / 16 / 18 of 20 | 1 → 0 of 40 |
| Calendar intent | 17 | 188 → 198 of 216 | 47 / 45 / 44 of 48 | 10 → 1 of 108 |
| Calendar intent | 29 | 184 → 198 of 216 | 47 / 45 / 44 of 48 | 11 → 1 of 108 |
| Calendar intent | 43 | 186 → 200 of 216 | 47 / 42 / 46 of 48 | 10 → 1 of 108 |
| Fresh challenge | 17 | 316 → 329 of 360 | 88 / 87 / 87 of 90 | 22 → 7 of 180 |
| Fresh challenge | 29 | 314 → 333 of 360 | 87 / 86 / 86 of 90 | 25 → 7 of 180 |
| Fresh challenge | 43 | 323 → 336 of 360 | 86 / 88 / 89 of 90 | 20 → 7 of 180 |

## Correct responses by tool

Counts give v4 → v5 and the total number of attempts.

| Tool | Validation | Wording | Calendar intent | Fresh challenge |
|---|---:|---:|---:|---:|
| Calendar event | 375 → 375 of 375 | 52 → 53 of 60 | 132 → 134 of 144 | 261 → 262 of 270 |
| Alarm | 375 → 375 of 375 | 46 → 40 of 60 | 32 → 33 of 36 | 53 → 52 of 54 |
| Timer | 335 → 375 of 375 | 40 → 45 of 60 | 33 → 35 of 36 | 52 → 52 of 54 |
| Heating | 375 → 375 of 375 | 43 → 44 of 60 | 27 → 30 of 36 | 50 → 50 of 54 |
| Lighting | 375 → 375 of 375 | 49 → 49 of 60 | 31 → 31 of 36 | 50 → 51 of 54 |
| Shopping | 255 → 266 of 375 | 48 → 47 of 60 | 35 → 34 of 36 | 52 → 54 of 54 |
| Clarify | 372 → 375 of 375 | 50 → 55 of 60 | 142 → 144 of 144 | 178 → 177 of 180 |
| Unsupported | 350 → 358 of 375 | 57 → 59 of 60 | 126 → 155 of 180 | 257 → 300 of 360 |

## Remaining calendar errors

An incorrectly refused creation did not trigger an action. A wrong argument indicates that the model attempted a creation but failed to copy at least one field correctly.

| Set | Model | Wrongly refused | Wrong arguments | Wrong tool | Invalid or incomplete response |
|---|---|---:|---:|---:|---:|
| Validation | v4 | 0 | 0 | 0 | 0 |
| Validation | v5 | 0 | 0 | 0 | 0 |
| Wording | v4 | 7 | 0 | 1 | 0 |
| Wording | v5 | 4 | 3 | 0 | 0 |
| Calendar intent | v4 | 9 | 0 | 3 | 0 |
| Calendar intent | v5 | 7 | 3 | 0 | 0 |
| Fresh challenge | v4 | 9 | 0 | 0 | 0 |
| Fresh challenge | v5 | 7 | 1 | 0 | 0 |

## Local inference

All nine fresh runs used the same single-threaded FP32 CPU worker, with a new process per checkpoint and three warm-ups before timing. Model order rotated across seeds. The table reports the mean of the three seed measurements, including the mean of each seed’s latency percentile. Latencies include tokenisation and greedy decoding. Output lengths can vary.

| Version | Median | p95 | Correct responses/s | Peak process MiB | Valid schema |
|---|---:|---:|---:|---:|---:|
| v3 | 15.54 ms | 23.55 ms | 54.91 | 302.9 | 99.54% |
| v4 | 14.48 ms | 22.41 ms | 63.52 | 303.8 | 99.81% |
| v5 | 11.65 ms | 23.52 ms | 69.38 | 304.1 | 99.81% |

## Development passes

After the first pass, the most common calendar error on the earlier wording and intent sets was refusing a valid creation. The follow-up used training examples with informal phrasing, title-first requests and corrected times. Both passes used the known sets during development. Only the selected version was scored on the fresh challenge.

| Set | Pass | Exact responses | Calendar creations | False calls |
|---|---|---:|---:|---:|
| Validation | v5 | 2,874/3,000 (95.80%) | 375/375 (100.00%) | 0/750 (0.00%) |
| Validation | v5.1 | 2,995/3,000 (99.83%) | 375/375 (100.00%) | 1/750 (0.13%) |
| Wording | v5 | 392/480 (81.67%) | 53/60 (88.33%) | 1/120 (0.83%) |
| Wording | v5.1 | 414/480 (86.25%) | 60/60 (100.00%) | 0/120 (0.00%) |
| Calendar intent | v5 | 596/648 (91.98%) | 134/144 (93.06%) | 3/324 (0.93%) |
| Calendar intent | v5.1 | 603/648 (93.06%) | 141/144 (97.92%) | 3/324 (0.93%) |

V5.1 matched v3 on the intent set and exceeded it on wording. It failed one condition. Seed 43 invented a Tuesday for “put team meeting in the diary at 00:00”, producing one false call on validation where v4 and v5 had none. V5 remains the selected preview. The 360-request challenge was reserved for the winning candidate and its two comparators, so there is no fresh score for v5.1.

V5.1 continued each v5 checkpoint for 256 more updates on 16,384 examples. These included 6,144 informal creations, 3,072 contrasting calendar operations, 3,072 shopping requests and removals, and 4,096 examples replayed from v5.

The first and second passes used 418.5 and 98.5 seconds of local GPU time respectively, summed across the three seeds.

[First decision](../../runs/mqa-operations-v5/selection.json) · [Follow-up decision](../../runs/mqa-recovery-v5-1/selection.json)

## Training and selection

Each 10,098,944-parameter model started from its own v4 checkpoint. One pass through 65,536 examples included 12,288 matched calendar pairs, 4,096 incomplete calendar requests, 20,480 examples for other tasks and 16,384 examples replayed from prior training. Each seed used 1,024 FP32 MPS updates with a fresh AdamW optimizer, batch size 64 and microbatch size 8. Only the final checkpoint was evaluated. The architecture, tokenizer and decoder stayed fixed. There is no output repair or refusal filter.

| Seed | Training time | v5 export | Validation loss, nats/token |
|---:|---:|---|---:|
| 17 | 133.4 s | [Weights](../../runs/mqa-operations-v5/seed-17/model.pt) | 0.000223 |
| 29 | 140.0 s | [Weights](../../runs/mqa-operations-v5/seed-29/model.pt) | 0.009725 |
| 43 | 145.2 s | [Weights](../../runs/mqa-operations-v5/seed-43/model.pt) | 0.011154 |

Compare final checkpoints to v4 only. Require at least as many exact responses on each known set, no lost validation events or added validation false calls, more correct events and fewer false calls across the two wording sets, no increase in intent-set false calls, and all nine book-club probes correct. Report v3 calendar parity separately. Score the fresh set only after freezing the decision and do not tune on it.

Keep v4 as the primary control. Apply all v5 development gates to v5.1. Also require more pooled wording and intent event matches than v5, no loss of events on either, at most one additional false call per set versus v5 and no more than a one-point drop in exact match per known set versus v5. Otherwise keep v5. Measure only the winner on the reserved challenge with v4 and v3. No further tuning.

The preview check passed 9/9 times. V4 and v3 results on the three known sets were verified and rescored from the original journals, including checks of the prompts, warm-ups and checkpoint digests. All v5 predictions were generated locally. All three versions were freshly measured on the 360 requests after selection. Each version answered the same requests across seeds.

The challenge uses the same fixed 24-title calendar vocabulary as training. It tests new wording and combinations within that vocabulary. The independent synthetic challenge has no normalised prompt overlap with the checked training and development sets or earlier challenges. Similar language can still recur. These results do not establish performance on real users. The original test split was excluded. Every output was a preview and no action was executed.

[Reproduction guide](../../LOCAL.md#v5-calendar-operations) · [Plan](../../runs/mqa-operations-v5/plan.json) · [Decision](../../runs/mqa-operations-v5/selection.json) · [Challenge audit](../../runs/mqa-operations-v5/challenge-manifest.json) · [Trial journals](../../runs/mqa-operations-v5/bench/) · [Full scores](summary.json)
