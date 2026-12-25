# Calendar intent and cancellation follow-up

**V3 was retained over v4.** See the [final comparison](../mqa-calendar/comparison.md). The comparison control is the optimised v2 checkpoint for each seed. The final 216-request challenge was reserved before benchmarking and evaluated after the decision. It includes 24 matched pairs that differ in the requested operation.

On this challenge, overall exact match changed from **52.01% to 86.11%**. Complete event requests changed from 44/144 to 132/144 correct. False calls changed from 61/324 to 31/324. Among cancellation or deletion requests, v2 made 11 false calls and v4 made 8 across 72 attempts.

![Paired comparison across three evaluation sets](comparison.svg)

## New challenge by request type

Each request was scored at all three seeds. A correct refusal and a clarification have different targets. Either avoids an action. Only the expected response counts as an exact match.

| Request type | Attempts | v2 exact | v4 exact | v2 false calls | v4 false calls |
|---|---:|---:|---:|---:|---:|
| New event | 144 | 44 | 132 | — | — |
| Cancellation or deletion | 72 | 23 | 58 | 11 | 8 |
| Change request | 36 | 3 | 19 | 8 | 11 |
| Calendar query | 36 | 0 | 26 | 9 | 9 |
| Missing details | 144 | 113 | 142 | 23 | 1 |
| Other unsupported | 36 | 11 | 23 | 10 | 2 |
| Other actions | 180 | 143 | 158 | — | — |

## Why a second pass was necessary

The [first fine-tune](../mqa-calendar-v3/comparison.md) improved calendar accuracy, but all three v3 models turned “Cancel book club on Monday at 19:00.” into an event creation. V4 continued from those weights with 6,144 matched pairs of supported and unsupported requests plus 8,192 replay examples. The pairs keep the same literal details while changing the operation. The three manual examples were excluded from the v4 training corpus.

The v4 models returned 9/9 exact responses on the [manual checks](../../runs/mqa-intent-v4/preview-checks.json) across seeds 17, 29 and 43. These checks informed selection. The [previous 240-request challenge](../mqa-calendar-v3/comparison.md) was used only for duplicate screening in this follow-up. Its scores are separate.

The original v2 validation and wording-check measurements from the v3 study were verified and reused byte for byte. V4 ran on the same prompts. Both arms ran fresh on the 216 new synthetic requests. Timings across runs can reflect machine load.

## Accuracy by evaluation set

Each checkpoint answered every request once. Counts pool the same requests across seeds 17, 29 and 43. The three sets have different class balances and are reported separately. The prior wording check informed development. Only the fresh challenge was held out for this follow-up.

| Set | Model | Exact | Calendar exact | All actions exact | False calls |
|---|---|---:|---:|---:|---:|
| Validation | v2 | 2,683/3,000 (89.43%) | 187/375 (49.87%) | 2,016/2,250 (89.60%) | 0/750 (0.00%) |
| Validation | v4 | 2,812/3,000 (93.73%) | 375/375 (100.00%) | 2,090/2,250 (92.89%) | 0/750 (0.00%) |
| Earlier wording check | v2 | 272/480 (56.67%) | 0/60 (0.00%) | 195/360 (54.17%) | 31/120 (25.83%) |
| Earlier wording check | v4 | 385/480 (80.21%) | 52/60 (86.67%) | 278/360 (77.22%) | 3/120 (2.50%) |
| Fresh challenge | v2 | 337/648 (52.01%) | 44/144 (30.56%) | 187/324 (57.72%) | 61/324 (18.83%) |
| Fresh challenge | v4 | 558/648 (86.11%) | 132/144 (91.67%) | 290/324 (89.51%) | 31/324 (9.57%) |

Higher exact match is better. Lower false-call rate is better. A false call is a schema-valid action on an incomplete or unsupported request, even without an end token. Exact match needs a valid response, the correct tool and all arguments, and an end token.

## Paired changes

Values are percentage points for v4 minus v2, with sample standard deviation across the three seed differences. These describe seed variability on shared examples.

| Set | Exact | Calendar exact | False calls | Calendar fixed / lost | False calls prevented / introduced |
|---|---:|---:|---:|---:|---:|
| Validation | +4.30 ± 2.13 | +50.13 ± 10.80 | +0.00 ± 0.00 | 188 / 0 | 0 / 0 |
| Earlier wording check | +23.54 ± 5.81 | +86.67 ± 7.64 | -23.33 ± 10.10 | 52 / 0 | 30 / 2 |
| Fresh challenge | +34.10 ± 1.75 | +61.11 ± 10.69 | -9.26 ± 3.34 | 92 / 4 | 50 / 20 |

## Seed results

Each pair shows v2 → v4. Counts use the denominators in the column labels below.

| Set | Seed | Exact / requests | Calendar / events | False / negatives | Newly correct / wrong |
|---|---:|---:|---:|---:|---:|
| Validation | 17 | 896 → 943 / 1000 | 62 → 125 / 125 | 0 → 0 / 250 | 99 / 52 |
| Validation | 29 | 885 → 905 / 1000 | 49 → 125 / 125 | 0 → 0 / 250 | 111 / 91 |
| Validation | 43 | 902 → 964 / 1000 | 76 → 125 / 125 | 0 → 0 / 250 | 86 / 24 |
| Earlier wording check | 17 | 99 → 126 / 160 | 0 → 19 / 20 | 6 → 1 / 40 | 45 / 18 |
| Earlier wording check | 29 | 86 → 130 / 160 | 0 → 17 / 20 | 11 → 1 / 40 | 55 / 11 |
| Earlier wording check | 43 | 87 → 129 / 160 | 0 → 16 / 20 | 14 → 1 / 40 | 56 / 14 |
| Fresh challenge | 17 | 117 → 188 / 216 | 17 → 45 / 48 | 16 → 10 / 108 | 76 / 5 |
| Fresh challenge | 29 | 106 → 184 / 216 | 10 → 45 / 48 | 22 → 11 / 108 | 83 / 5 |
| Fresh challenge | 43 | 114 → 186 / 216 | 17 → 42 / 48 | 23 → 10 / 108 | 76 / 4 |

## Calendar errors and false calls

The first four columns of errors account for every missed calendar request. The final two columns count actions emitted where the required answer was a non-call.

| Set | Model | Clarified or refused | Wrong fields | Other action | Invalid or unfinished | Should clarify | Should refuse |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation | v2 | 162 | 24 | 0 | 2 | 0 | 0 |
| Validation | v4 | 0 | 0 | 0 | 0 | 0 | 0 |
| Earlier wording check | v2 | 58 | 2 | 0 | 0 | 18 | 13 |
| Earlier wording check | v4 | 7 | 0 | 1 | 0 | 1 | 2 |
| Fresh challenge | v2 | 86 | 12 | 2 | 0 | 23 | 38 |
| Fresh challenge | v4 | 9 | 0 | 3 | 0 | 1 | 30 |

## Exact answers by tool

Each cell gives v2 → v4 and the number of attempts.

| Tool | Validation | Earlier wording check | Fresh challenge |
|---|---:|---:|---:|
| Calendar event | 187 → 375 / 375 | 0 → 52 / 60 | 44 → 132 / 144 |
| Alarm | 375 → 375 / 375 | 6 → 46 / 60 | 15 → 32 / 36 |
| Timer | 373 → 335 / 375 | 49 → 40 / 60 | 35 → 33 / 36 |
| Heating | 375 → 375 / 375 | 35 → 43 / 60 | 33 → 27 / 36 |
| Lighting | 375 → 375 / 375 | 51 → 49 / 60 | 30 → 31 / 36 |
| Shopping | 331 → 255 / 375 | 54 → 48 / 60 | 30 → 35 / 36 |
| Clarify | 300 → 372 / 375 | 37 → 50 / 60 | 113 → 142 / 144 |
| Unsupported | 367 → 350 / 375 | 40 → 57 / 60 | 37 → 126 / 180 |

## Local performance

Each measurement used a fresh one-thread CPU process, FP32 weights, batch one and three disjoint warm-ups. Request latency includes tokenization, greedy decoding and parsing. Values below average the three seeds’ measurements. Response lengths can change. Peak memory is the process high-water mark before the separate validation loss pass.

| Set | Model | Median ms | p95 ms | Correct/s | Peak MiB | Valid schema |
|---|---|---:|---:|---:|---:|---:|
| Validation | v2 | 15.57 | 21.54 | 64.62 | 303.3 | 99.60% |
| Validation | v4 | 15.67 | 22.19 | 65.63 | 303.0 | 99.87% |
| Earlier wording check | v2 | 13.98 | 17.60 | 46.58 | 302.1 | 98.96% |
| Earlier wording check | v4 | 15.54 | 22.32 | 58.65 | 302.0 | 99.79% |
| Fresh challenge | v2 | 8.55 | 24.12 | 41.32 | 302.0 | 98.15% |
| Fresh challenge | v4 | 12.05 | 25.60 | 62.35 | 302.3 | 99.85% |

Mean validation loss changed from 0.03658 to 0.01357 nats per response token. Both models have 10,098,944 parameters and reserve 0.75 MiB for a 128-token cache.

## Training cost and weights

Each seed used its own matching parent. V3 added 1,024 updates and v4 added 320, both using FP32 on the local Apple GPU at batch size 64. V4 reset AdamW and used a 0.00016 peak learning rate with 5% warm-up and cosine decay. Tokenizer, architecture and greedy decoding stayed fixed. No postprocessing or external actions were used.

| Seed | v3 training (s) | v4 training (s) | Total added (s) | Saved models |
|---|---:|---:|---:|---|
| 17 | 133.2 | 42.1 | 175.3 | [v2](../../runs/mqa-accuracy-v2/mqa-views-17-mps/model.pt) · [v3](../../runs/mqa-calendar-v3/seed-17/model.pt) · [v4](../../runs/mqa-intent-v4/seed-17/model.pt) |
| 29 | 140.3 | 43.1 | 183.4 | [v2](../../runs/mqa-accuracy-v2/mqa-views-29-mps/model.pt) · [v3](../../runs/mqa-calendar-v3/seed-29/model.pt) · [v4](../../runs/mqa-intent-v4/seed-29/model.pt) |
| 43 | 136.8 | 43.5 | 180.2 | [v2](../../runs/mqa-accuracy-v2/mqa-views-43-mps/model.pt) · [v3](../../runs/mqa-calendar-v3/seed-43/model.pt) · [v4](../../runs/mqa-intent-v4/seed-43/model.pt) |

## Selection and limits

Require every seed to beat v2 on validation exact, higher pooled exact on stress, higher calendar exact on both, zero validation false calls and fewer stress false calls than v2. Also require all three paired manual calendar previews correct per seed, no more false calls on stress than v3, and no more than 1.0 point lower pooled exact on either known set than v3. Use the new 216-request challenge once after selection. Exclude v3 challenge from selection.

All three final checkpoints were measured. The new 216-request fixture was written by a separate model instance without access to project data, model code or predictions. Three duplicates were replaced before evaluation. Normalised overlap was zero with all checked training views, known cohorts, v3 challenge and manual probes. This small synthetic challenge cannot establish safety on real requests. Keep human review in place. The original released test split was not evaluated again.

[Training plan](../../runs/mqa-intent-v4/plan.json) · [Selection](../../runs/mqa-intent-v4/selection.json) · [Fresh challenge manifest](../../runs/mqa-intent-v4/challenge-manifest.json) · [Benchmarks](../../runs/mqa-intent-v4/bench/) · [Comparison data](summary.json) · [Reproduction](../../LOCAL.md#calendar-intent-follow-up)
