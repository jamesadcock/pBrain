# pBrain • hybrid

Run `hybrid-screen-17-mps` • seed 17 • MPS training • CPU FP32 evaluation

Measured stages took 64.52 s in total, including worker startup. PyTorch 2.16.0, 10,121,480 unique parameters. Weights occupy 40,485,920 bytes (38.610 MiB). The model-only file is 40,513,901 bytes.

Apple M6, 32 GiB, arm64, macOS 27.2.1 (26B7131), Python 3.12.16. Now drawing from 'Battery Power'. Energy unavailable.

## Training

One epoch over 24,000 unique rows, 718,352 non-pad inputs, 411,343 response labels including EOS. 375 AdamW updates, batch 64, microbatch [8]. Training including setup and saves took 47.13 s. Data loading, training and export together took 47.89 s. After five warmups, update time averaged 0.1201 s (533.0 examples/s, 15955 input and 9137 supervised tokens/s).

Final optimiser checkpoint 121,665,947 bytes. Maximum absolute logit error after CPU export 1.91e-06, cached CPU versus full 2.62e-06.

Training process peak RSS 848.1 MiB. Pressure readings ['1'] at step 1, every 10 updates and at completion.
Post-update MPS samples peaked at 159.4 MiB live tensors and 393.7 MiB driver allocations. These overlap and can miss within-step peaks.

| Update | LR | Response loss | Gradient norm before clip |
|---:|---:|---:|---:|
| 1 | 0.0000316 | 6.74467 | 18.2260 |
| 19 | 0.0006000 | 1.72845 | 2.2941 |
| 50 | 0.0005900 | 0.41757 | 0.6348 |
| 100 | 0.0005339 | 0.17936 | 0.5809 |
| 150 | 0.0004388 | 0.14765 | 0.4780 |
| 200 | 0.0003229 | 0.11501 | 0.1228 |
| 250 | 0.0002083 | 0.10796 | 0.1921 |
| 300 | 0.0001170 | 0.09384 | 0.1268 |
| 350 | 0.0000665 | 0.05643 | 0.0789 |
| 375 | 0.0000600 | 0.04578 | 0.0633 |

[All updates](../runs/hybrid-screen-17-mps/history.jsonl) • [Training receipt](../runs/hybrid-screen-17-mps/train.receipt.json)

## Validation

Teacher-forced loss on 1,000 rows and 17,121 labels was 0.19374 nats (perplexity 1.214) in 1.76 s.

Greedy generation stops at EOS or 64 tokens. Exact success requires EOS and strict parsed equality.

| Metric | Count | Rate |
|---|---:|---:|
| eos | 200/200 | 100.0% |
| exact | 87/200 | 43.5% |
| json valid | 198/200 | 99.0% |
| schema valid | 195/200 | 97.5% |
| tool correct | 136/200 | 68.0% |
| Six actionable tools | 73/150 | 48.7% |
| False calls on negatives | 33/50 | 66.0% |
| add_event | 1/25 | 4.0% |
| add_item | 0/25 | 0.0% |
| clarify | 4/25 | 16.0% |
| set_alarm | 1/25 | 4.0% |
| set_heat | 21/25 | 84.0% |
| set_light | 25/25 | 100.0% |
| set_timer | 25/25 | 100.0% |
| unsupported | 10/25 | 40.0% |

48 schema-valid predictions chose the right tool with wrong arguments. 0 continuations contained unexpected control tokens.

Number and time copying counts a field as correct only with the expected tool, type and value.

- degrees matched on 21/25 requests.
- minutes matched on 25/25 requests.
- percent matched on 25/25 requests.
- quantity matched on 24/25 requests.
- time matched on 27/50 requests.

### Error breakdown

Of 113 unsuccessful requests, 64 lacked the correct tool name and 49 named it but failed the complete answer check. 33 of the failures were actionable false calls. The tool and field breakdowns separate routing errors from copying errors. A single synthetic validation split cannot establish reliability on independently written requests.

## One-thread requests

End-to-end median 17.04 ms, p95 23.66 ms, mean 16.83 ms. 3,709 tokens emitted over 200 requests, 25.84 exact successes/s. Peak process RSS 331.1 MiB. Maximum live state 0.297 MiB, reserved 0.412 MiB.

Cold startup 452.0 ms including model load 85.7 ms. First call 11.11 ms. Three training warmups excluded. Each measured request includes tokenisation through parsing. Gold scoring and file I/O are excluded.

[Raw predictions](../runs/hybrid-screen-17-mps/predictions.jsonl) • [Request timings](../runs/hybrid-screen-17-mps/requests-1-0.json)

## Fixed work

Batch one. Three warmups per fresh CPU process. Each row uses the final prompt logits, first selection and 32 forced single-token steps. TTFT includes selection. Times are in ms and memory in MiB.

| Threads | Prefix | n | Load | Prefill p50/p95 | TTFT p50/p95 | Decode p50/p95 | Median tok/s | State prompt / reserved | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [32](../runs/hybrid-screen-17-mps/fixed-1-32.json) | 10 | 82.0 | 1.96/2.22 | 1.97/2.22 | 25.44/26.32 | 1258.0 | 0.272 / 0.319 | 293.2 |
| 1 | [128](../runs/hybrid-screen-17-mps/fixed-1-128.json) | 10 | 82.9 | 5.42/6.00 | 5.42/6.01 | 30.73/33.87 | 1041.4 | 0.412 / 0.459 | 293.4 |
| 1 | [512](../runs/hybrid-screen-17-mps/fixed-1-512.json) | 10 | 87.0 | 20.37/34.09 | 20.37/34.10 | 31.64/60.19 | 1011.6 | 0.975 / 1.022 | 299.7 |
| 1 | [2048](../runs/hybrid-screen-17-mps/fixed-1-2048.json) | 10 | 81.3 | 85.86/86.83 | 85.87/86.83 | 29.01/29.26 | 1103.3 | 3.225 / 3.272 | 350.0 |
| 2 | [32](../runs/hybrid-screen-17-mps/fixed-2-32.json) | 10 | 79.1 | 2.04/2.06 | 2.04/2.06 | 26.98/27.06 | 1186.0 | 0.272 / 0.319 | 293.1 |
| 2 | [128](../runs/hybrid-screen-17-mps/fixed-2-128.json) | 10 | 80.9 | 5.17/5.21 | 5.18/5.21 | 27.05/27.48 | 1182.9 | 0.412 / 0.459 | 293.2 |
| 2 | [512](../runs/hybrid-screen-17-mps/fixed-2-512.json) | 10 | 79.4 | 16.52/16.90 | 16.52/16.90 | 28.21/28.64 | 1134.5 | 0.975 / 1.022 | 296.8 |
| 2 | [2048](../runs/hybrid-screen-17-mps/fixed-2-2048.json) | 10 | 78.4 | 65.03/65.18 | 65.04/65.19 | 30.53/30.81 | 1048.2 | 3.225 / 3.272 | 351.7 |

The final cache fills the reservation. Nearest-rank p95 is approximate at small sample sizes. Thread settings do not establish affinity. Lengths over 128 measure speed only. Python RSS includes framework and temporary storage. These synthetic requests cannot establish general or edge-device performance.

## Examples

- correct negative • pencil in training for sunday  
  Expected `{"args":{},"tool":"clarify"}`  
  Generated `{"tool":"clarify","args":{}}` (EOS True)
- failure • include 15 plates on the shopping list  
  Expected `{"args":{"item":"plates","quantity":15},"tool":"add_item"}`  
  Generated `{"tool":"add_item","args":{"item":"lemons","quantity":15}}` (EOS True)
- invalid • list 18 bagels for my next shop  
  Expected `{"args":{"item":"bagels","quantity":18},"tool":"add_item"}`  
  Generated `{"tool":"set_18}}` (EOS True)
- negative • use 56% volume, please  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"set_light","args":{"percent":56,"room":"studio"}}` (EOS True)
- success • would you set the heat to 24 C in the kitchen?  
  Expected `{"args":{"degrees":24,"room":"kitchen"},"tool":"set_heat"}`  
  Generated `{"tool":"set_heat","args":{"degrees":24,"room":"kitchen"}}` (EOS True)

## SHA-256 evidence

- Source `e0b194f11e761f84acbf7960885907e94f5113f5018744c8fc7cd71557633e67`
- Configuration `067ed437a9bf2ff6aa5b26000ca13b3f035bab8659e4af5bdbebfcb09e0721c6`
- Model `6dbaa5752da2ce3fff199eaac299e0f5e7fa772f5f846285ae26d1f0ab273775`
- Fixed work `2e8aae6245a0d3f765a11a5ee23bf0d020e95857faee04b033cc01662bb890de`
- train.jsonl `6349ee7479ba783e812f752fec18ff3d5555f6c0408ea3d8fbef2d2a7d9bf5f8`
- val.jsonl `b9fe9996eee49e826507f99a6fcce8b3a40588ddf67379cab584422901e97970`
- screen.jsonl `ac1f1fe5d1e26dfcee15415e83a7c32f820543ffc1fb711d593dbbedef3e5ac6`
- tokenizer.json `cca9b637c94af2114094f57c67fc833296d154e85054b210c83239d841e1e087`
- 17-0-order.json `02f7d11c42aaf4232b58d718aac401ecd003c01bc72ba369d4bd52ade8da7d79`
- 17-0-batches.json `3e3bff9eaa77410039d3b32da54b0446a66c89091d8a0ea72afcb5a9c0f62aa7`
- 17-0-labels.json `6b38df4ee7902782c6c2cde4a9f4581dba9547374717f7591253d7be1276c9f3`
- Final checkpoint `aa6a2ccce73ce5be6d2df4f4501bc75bd767f57b0993e38f9c5a348165784701`

## Paired validation and CPU comparison

Pattern `CSCQCSCQCSCQ`. Maximum cached/full logit error 1.19e-06 CPU and 2.09e-06 training device. [State checks](check-hybrid.json).

Q uses one stored KV head and four queries. The expanded views have zero head stride and share storage. Backend workspace may include temporary copies. Q also widens the FFN from 960 to 1,152. The unchanged-width ablation is deferred.

S uses FP32 PyTorch chunks of 32 and direct single-step recurrence. Each S mixer uses an FFN of 672, so changes relative to C (960) also include the narrower FFN. Fixed recurrent state excludes activations and runtime allocations.

Depthwise filters use a uniform distribution on [−0.5, 0.5], the inverse square root of fan-in four. Live bytes by mixer at 128 and 2,048 tokens are {'C': 18432, 'Q': 196608, 'S': 217344} and {'C': 18432, 'Q': 3145728, 'S': 217344}.

Wrong or invalid arguments among correctly routed actionable requests occurred on 49/122. Mismatched fields by name were {'item': 24, 'day': 1, 'title': 24}.

### Changed outcomes by request

Only layers 2, 6 and 10 changed from C to S. Their FFN widths also changed. [Mixed-state parity](hybrid-parity.json).

| Change | Expected tool | Request |
|---|---|---|
| Lost | add_item | include 15 plates on the shopping list |
| Gained | set_heat | would you set the heat to 24 C in the kitchen? |
| Gained | set_light | make the office lights 94% bright |
| Gained | set_heat | could you set the heat to 15 C in the garage? |
| Lost | add_item | please include 50 green apples on the shopping list |
| Lost | add_item | could you include 32 tomatoes on the shopping list? |
| Gained | clarify | pencil in training for sunday |
| Gained | set_heat | keep the bedroom at 19 degrees, please |
| Lost | add_item | can you include 3 tea bags on the shopping list? |
| Lost | add_item | could you include 2 tomatoes on the shopping list? |
| Gained | set_heat | could you keep the lounge at 23 degrees? |
| Gained | set_heat | could you keep the lounge at 24 degrees? |
| Gained | clarify | pencil in team meeting for monday |
| Gained | set_light | would you make the lounge lights 21% bright? |
| Gained | set_light | use 27% brightness in the bedroom, please |
| Gained | clarify | would you pencil in planning for tuesday? |
| Gained | set_light | make the office lights 76% bright |
| Gained | set_light | can you use 90% brightness in the study? |
| Gained | set_heat | keep the studio at 28 degrees |
| Gained | set_heat | could you keep the bathroom at 17 degrees? |
| Gained | set_light | use 96% brightness in the study |
| Gained | set_heat | could you set the heat to 19 C in the kitchen? |
| Gained | set_light | make the bathroom lights 36% bright, please |
| Gained | set_light | can you use 22% brightness in the study? |
| Gained | set_light | use 93% brightness in the bathroom |
| Gained | set_light | could you make the studio lights 20% bright? |
| Gained | set_light | use 69% brightness in the studio, please |
| Lost | add_item | would you include 48 spoons on the shopping list? |
| Gained | set_light | would you use 26% brightness in the office? |
| Gained | set_heat | set the heat to 15 C in the kitchen |
| Lost | add_item | could you include 11 green apples on the shopping list? |
| Gained | set_light | could you make the lounge lights 12% bright? |
| Gained | set_light | make the bedroom lights 91% bright |
| Gained | set_light | would you use 34% brightness in the studio? |
| Gained | set_heat | set the heat to 28 C in the office, please |
| Lost | add_item | include 25 tea bags on the shopping list, please |
| Gained | set_light | would you make the bedroom lights 72% bright? |
| Gained | set_heat | can you set the heat to 20 C in the kitchen? |
| Lost | add_item | include 38 limes on the shopping list, please |
| Gained | set_alarm | schedule a 23:00 alarm on wednesday, please |
| Lost | add_item | include 38 pencils on the shopping list |
| Gained | set_heat | please keep the studio at 18 degrees |
| Gained | clarify | please pencil in choir for monday |
| Lost | add_item | include 48 pencils on the shopping list |
| Gained | set_heat | could you keep the bedroom at 16 degrees? |
| Gained | set_heat | keep the garage at 18 degrees |
| Gained | add_event | could you pencil in swimming for friday at 08:45? |

### Against conv_mqa

On the same IDs, gained 36 exact and lost 11. The reference had 40/92 argument errors conditional on a correct actionable tool.

| Metric | Reference | Candidate | Difference | Relative |
|---|---:|---:|---:|---:|
| Exact (%) | 31.000 | 43.500 | +12.500 | +40.32% |
| False calls (%) | 44.000 | 66.000 | +22.000 | +50.00% |
| Peak request RSS (MiB) | 330.141 | 331.062 | +0.922 | +0.28% |
| Request median (ms) | 15.481 | 17.038 | +1.557 | +10.06% |

Rate differences are percentage points. One-thread timing pairs below show reference → candidate. Decode is mean ms per step within the median 32-step interval.

| Prefix | Prefill ms | First token ms | Step ms | Live bytes | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.660 → 1.962 | 1.666 → 1.966 | 0.708 → 0.795 | 76800.000 → 284928.000 | 291.578 → 293.188 |
| 128 | 4.127 → 5.415 | 4.132 → 5.421 | 0.718 → 0.960 | 224256.000 → 432384.000 | 291.719 → 293.406 |
| 512 | 15.783 → 20.368 | 15.788 → 20.374 | 0.809 → 0.989 | 814080.000 → 1022208.000 | 295.500 → 299.688 |
| 2048 | 75.632 → 85.860 | 75.638 → 85.865 | 0.861 → 0.906 | 3173376.000 → 3381504.000 | 331.219 → 349.953 |

| Field | Reference correct | Candidate correct |
|---|---:|---:|
| degrees | 17/25 | 21/25 |
| minutes | 25/25 | 25/25 |
| percent | 25/25 | 25/25 |
| quantity | 14/25 | 24/25 |
| time | 11/50 | 27/50 |

Exact gains by ID — 011155822c047a0bd64a, 01ca9de6458f5b4d2dfb, 02255e82032346f0c28d, 04d6257585f6f766a6c1, 051470440069d02e01a2, 0733d8e5160401c8a6c7, 078bd12efb09f5d3df63, 08b03d80bb3c34d80d50, 0cb05915f29cad8b9e19, 0cb2115f7eb972cb24d1, 0dc4364ddc80fdc306b2, 0de8e7250ea461ec7b81, 0e843f1480122d020c98, 0e874a6734e0f70f86fc, 0ea0ae5d80787180efb3, 0ef4253114ace36b1f8a, 102a4dc62ab6d4166a1c, 106bf1dca418c2ecb013, 111d0092579138206431, 121b5ae22e02978a42b6, 12e5557267dc4a747541, 12f356a50989dd32f548, 1595f64e11f45f1691ff, 161d17580fcb46940fe5, 185e5370775d5952c309, 18728df813471136f152, 1aa3e31a7006afba6c66, 1ecb74051e64260c04e7, 21cabc4af372f5423eb8, 233674e595eb9a20ac28, 2596357b79c62d40b5af, 2789746c889178214051, 284273c5397b04de7416, 2b2bb36d8ddf850086ca, 2badbca27a41a039898c, 35fc9add701ff597f3db

Exact losses by ID — 00950ca0de639a544c70, 0241c2487bb5a1ca7049, 02de749ccb29566b22e0, 054ae89a88faeef30981, 05869bf4914960a39b51, 145ac00cbffc2375dd7d, 163cf4ab3750c4ba1cda, 213eab0e8a53e7da208f, 237ff01fb52767031ef2, 2728be0f4d1d57b9deb4, 2853749bd6fee083fd9c
