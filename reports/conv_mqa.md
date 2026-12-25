# pBrain • conv_mqa

Run `conv_mqa-screen-17-mps` • seed 17 • MPS training • CPU FP32 evaluation

Measured stages took 54.72 s in total, including worker startup. PyTorch 2.16.0, 10,108,160 unique parameters. Weights occupy 40,432,640 bytes (38.560 MiB). The model-only file is 40,456,824 bytes.

Apple M6, 32 GiB, arm64, macOS 27.2.1 (26B7131), Python 3.12.16. Now drawing from 'Battery Power'. Energy unavailable.

## Training

One epoch over 24,000 unique rows, 718,352 non-pad inputs, 411,343 response labels including EOS. 375 AdamW updates, batch 64, microbatch [8]. Training including setup and saves took 38.72 s. Data loading, training and export together took 39.46 s. After five warmups, update time averaged 0.0980 s (652.8 examples/s, 19541 input and 11190 supervised tokens/s).

Final optimiser checkpoint 121,489,359 bytes. Maximum absolute logit error after CPU export 1.91e-06, cached CPU versus full 2.38e-06.

Training process peak RSS 798.9 MiB. Pressure readings ['1'] at step 1, every 10 updates and at completion.
Post-update MPS samples peaked at 158.1 MiB live tensors and 328.7 MiB driver allocations. These overlap and can miss within-step peaks.

| Update | LR | Response loss | Gradient norm before clip |
|---:|---:|---:|---:|
| 1 | 0.0000316 | 6.66250 | 20.5466 |
| 19 | 0.0006000 | 2.19982 | 2.3561 |
| 50 | 0.0005900 | 0.50336 | 0.5661 |
| 100 | 0.0005339 | 0.20885 | 0.3299 |
| 150 | 0.0004388 | 0.12827 | 0.2396 |
| 200 | 0.0003229 | 0.12464 | 0.8298 |
| 250 | 0.0002083 | 0.10914 | 0.1391 |
| 300 | 0.0001170 | 0.10718 | 0.1279 |
| 350 | 0.0000665 | 0.08634 | 0.1225 |
| 375 | 0.0000600 | 0.07028 | 0.1102 |

[All updates](../runs/conv_mqa-screen-17-mps/history.jsonl) • [Training receipt](../runs/conv_mqa-screen-17-mps/train.receipt.json)

## Validation

Teacher-forced loss on 1,000 rows and 17,121 labels was 0.45539 nats (perplexity 1.577) in 1.32 s.

Greedy generation stops at EOS or 64 tokens. Exact success requires EOS and strict parsed equality.

| Metric | Count | Rate |
|---|---:|---:|
| eos | 200/200 | 100.0% |
| exact | 62/200 | 31.0% |
| json valid | 199/200 | 99.5% |
| schema valid | 182/200 | 91.0% |
| tool correct | 102/200 | 51.0% |
| Six actionable tools | 52/150 | 34.7% |
| False calls on negatives | 22/50 | 44.0% |
| add_event | 0/25 | 0.0% |
| add_item | 11/25 | 44.0% |
| clarify | 0/25 | 0.0% |
| set_alarm | 0/25 | 0.0% |
| set_heat | 7/25 | 28.0% |
| set_light | 9/25 | 36.0% |
| set_timer | 25/25 | 100.0% |
| unsupported | 10/25 | 40.0% |

32 schema-valid predictions chose the right tool with wrong arguments. 0 continuations contained unexpected control tokens.

Number and time copying counts a field as correct only with the expected tool, type and value.

- degrees matched on 17/25 requests.
- minutes matched on 25/25 requests.
- percent matched on 25/25 requests.
- quantity matched on 14/25 requests.
- time matched on 11/50 requests.

### Error breakdown

Of 138 unsuccessful requests, 98 lacked the correct tool name and 40 named it but failed the complete answer check. 22 of the failures were actionable false calls. The tool and field breakdowns separate routing errors from copying errors. A single synthetic validation split cannot establish reliability on independently written requests.

## One-thread requests

End-to-end median 15.48 ms, p95 20.84 ms, mean 14.66 ms. 3,621 tokens emitted over 200 requests, 21.14 exact successes/s. Peak process RSS 330.1 MiB. Maximum live state 0.095 MiB, reserved 0.214 MiB.

Cold startup 460.5 ms including model load 86.2 ms. First call 8.68 ms. Three training warmups excluded. Each measured request includes tokenisation through parsing. Gold scoring and file I/O are excluded.

[Raw predictions](../runs/conv_mqa-screen-17-mps/predictions.jsonl) • [Request timings](../runs/conv_mqa-screen-17-mps/requests-1-0.json)

## Fixed work

Batch one. Three warmups per fresh CPU process. Each row uses the final prompt logits, first selection and 32 forced single-token steps. TTFT includes selection. Times are in ms and memory in MiB.

| Threads | Prefix | n | Load | Prefill p50/p95 | TTFT p50/p95 | Decode p50/p95 | Median tok/s | State prompt / reserved | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [32](../runs/conv_mqa-screen-17-mps/fixed-1-32.json) | 10 | 84.8 | 1.66/1.98 | 1.67/1.98 | 22.67/34.73 | 1411.7 | 0.073 / 0.120 | 291.6 |
| 1 | [128](../runs/conv_mqa-screen-17-mps/fixed-1-128.json) | 10 | 82.6 | 4.13/4.38 | 4.13/4.39 | 22.99/23.43 | 1391.9 | 0.214 / 0.261 | 291.7 |
| 1 | [512](../runs/conv_mqa-screen-17-mps/fixed-1-512.json) | 10 | 85.5 | 15.78/16.31 | 15.79/16.31 | 25.88/27.82 | 1236.3 | 0.776 / 0.823 | 295.5 |
| 1 | [2048](../runs/conv_mqa-screen-17-mps/fixed-1-2048.json) | 10 | 81.7 | 75.63/77.11 | 75.64/77.12 | 27.55/28.60 | 1161.4 | 3.026 / 3.073 | 331.2 |
| 2 | [32](../runs/conv_mqa-screen-17-mps/fixed-2-32.json) | 10 | 81.0 | 1.82/1.93 | 1.83/1.94 | 26.49/27.41 | 1207.8 | 0.073 / 0.120 | 291.8 |
| 2 | [128](../runs/conv_mqa-screen-17-mps/fixed-2-128.json) | 10 | 80.8 | 4.29/4.79 | 4.30/4.79 | 28.48/29.55 | 1123.6 | 0.214 / 0.261 | 291.7 |
| 2 | [512](../runs/conv_mqa-screen-17-mps/fixed-2-512.json) | 10 | 81.7 | 13.57/14.53 | 13.58/14.54 | 27.53/37.66 | 1162.5 | 0.776 / 0.823 | 296.1 |
| 2 | [2048](../runs/conv_mqa-screen-17-mps/fixed-2-2048.json) | 10 | 82.7 | 53.78/54.93 | 53.78/54.93 | 29.62/30.35 | 1080.2 | 3.026 / 3.073 | 333.3 |

The final cache fills the reservation. Nearest-rank p95 is approximate at small sample sizes. Thread settings do not establish affinity. Lengths over 128 measure speed only. Python RSS includes framework and temporary storage. These synthetic requests cannot establish general or edge-device performance.

## Examples

- correct negative • please arrange a taxi at 21:45 on wednesday  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"unsupported","args":{}}` (EOS True)
- failure • please wake me up on thursday at 16:00  
  Expected `{"args":{"day":"thursday","time":"16:00"},"tool":"set_alarm"}`  
  Generated `{"tool":"set_alarm","args":{"day":"sunday","time":"16:00"}}` (EOS True)
- invalid • wake me up on saturday at 12:15  
  Expected `{"args":{"day":"saturday","time":"12:15"},"tool":"set_alarm"}`  
  Generated `{"tool":"set_alarm","args":{"day":"sunday","time":"12:15","title":"swimming"}}` (EOS True)
- negative • use 56% volume, please  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"set_light","args":{"percent":56,"room":"garage"}}` (EOS True)
- success • include 15 plates on the shopping list  
  Expected `{"args":{"item":"plates","quantity":15},"tool":"add_item"}`  
  Generated `{"tool":"add_item","args":{"item":"plates","quantity":15}}` (EOS True)

## SHA-256 evidence

- Source `9062181ac0e6a33b5704eb6841ce1606c79a718b28026a465b41f016050ef687`
- Configuration `067ed437a9bf2ff6aa5b26000ca13b3f035bab8659e4af5bdbebfcb09e0721c6`
- Model `4edcd5559dd7b6ea866ed520557c2dbebeef93c004d96141606343c88fe847c1`
- Fixed work `2e8aae6245a0d3f765a11a5ee23bf0d020e95857faee04b033cc01662bb890de`
- train.jsonl `6349ee7479ba783e812f752fec18ff3d5555f6c0408ea3d8fbef2d2a7d9bf5f8`
- val.jsonl `b9fe9996eee49e826507f99a6fcce8b3a40588ddf67379cab584422901e97970`
- screen.jsonl `ac1f1fe5d1e26dfcee15415e83a7c32f820543ffc1fb711d593dbbedef3e5ac6`
- tokenizer.json `cca9b637c94af2114094f57c67fc833296d154e85054b210c83239d841e1e087`
- 17-0-order.json `02f7d11c42aaf4232b58d718aac401ecd003c01bc72ba369d4bd52ade8da7d79`
- 17-0-batches.json `3e3bff9eaa77410039d3b32da54b0446a66c89091d8a0ea72afcb5a9c0f62aa7`
- 17-0-labels.json `6b38df4ee7902782c6c2cde4a9f4581dba9547374717f7591253d7be1276c9f3`
- Final checkpoint `54902ddd882746a3b565d14bc193b45d2f08c0452fc7d314b03263f09e7ac4b3`

## Paired validation and CPU comparison

Pattern `CCCQCCCQCCCQ`. Maximum cached/full logit error 1.13e-06 CPU and 1.7e-06 training device. [State checks](check-conv_mqa.json).

Q uses one stored KV head and four queries. The expanded views have zero head stride and share storage. Backend workspace may include temporary copies. Q also widens the FFN from 960 to 1,152. The unchanged-width ablation is deferred.

Depthwise filters use a uniform distribution on [−0.5, 0.5], the inverse square root of fan-in four. Live bytes by mixer at 128 and 2,048 tokens are {'C': 27648, 'Q': 196608} and {'C': 27648, 'Q': 3145728}.

Wrong or invalid arguments among correctly routed actionable requests occurred on 40/92. Mismatched fields by name were {'day': 10, 'room': 26, 'item': 3}.

### Against mqa

On the same IDs, gained 27 exact and lost 41. The reference had 63/129 argument errors conditional on a correct actionable tool.

| Metric | Reference | Candidate | Difference | Relative |
|---|---:|---:|---:|---:|
| Exact (%) | 38.000 | 31.000 | -7.000 | -18.42% |
| False calls (%) | 46.000 | 44.000 | -2.000 | -4.35% |
| Peak request RSS (MiB) | 329.578 | 330.141 | +0.562 | +0.17% |
| Request median (ms) | 16.472 | 15.481 | -0.991 | -6.02% |

Rate differences are percentage points. One-thread timing pairs below show reference → candidate. Decode is mean ms per step within the median 32-step interval.

| Prefix | Prefill ms | First token ms | Step ms | Live bytes | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.782 → 1.660 | 1.787 → 1.666 | 0.789 → 0.708 | 196608.000 → 76800.000 | 290.719 → 291.578 |
| 128 | 5.025 → 4.127 | 5.030 → 4.132 | 0.847 → 0.718 | 786432.000 → 224256.000 | 291.078 → 291.719 |
| 512 | 24.069 → 15.783 | 24.075 → 15.788 | 0.976 → 0.809 | 3145728.000 → 814080.000 | 295.516 → 295.500 |
| 2048 | 143.000 → 75.632 | 143.006 → 75.638 | 1.427 → 0.861 | 12582912.000 → 3173376.000 | 310.547 → 331.219 |

| Field | Reference correct | Candidate correct |
|---|---:|---:|
| degrees | 24/25 | 17/25 |
| minutes | 14/25 | 25/25 |
| percent | 25/25 | 25/25 |
| quantity | 18/25 | 14/25 |
| time | 27/50 | 11/50 |

Exact gains by ID — 01a7ec8e70616a301096, 02de749ccb29566b22e0, 03e93a91e73affafe622, 054ae89a88faeef30981, 05869bf4914960a39b51, 085b57563500221f1568, 0d1efff562fd2230af91, 12d2f603fc2d079f2963, 145ac00cbffc2375dd7d, 14d1489a331529238bb0, 1a7193c1c549c9fd07db, 1c4d4abb48ef8908ce97, 1de0ab7e3d0e04560763, 213eab0e8a53e7da208f, 2324860d75b88ed04445, 23351feaf57df9dcc929, 237ff01fb52767031ef2, 2728be0f4d1d57b9deb4, 2853749bd6fee083fd9c, 2947111ce74d38d93727, 2ade35598a4bfeadad4e, 2c04c8876797c03fad68, 2e7a8d59945f541be852, 34c803cf824322b19bdd, 3a2e7e8a93c6dad7e15b, 40482d197a0bde1ad273, 49b05d9f5009e6b07c45

Exact losses by ID — 01ca9de6458f5b4d2dfb, 02bbb95bfbdecbceb83c, 04f91b27c459a58ebc13, 051470440069d02e01a2, 06578c84d7916ac77240, 082a0b8513b0f23ea581, 08871230e762ee29b13c, 0a0b56fd72ceadd214f6, 0cb05915f29cad8b9e19, 0cb2115f7eb972cb24d1, 0d161af4480dd8be8df8, 0de8e7250ea461ec7b81, 0e874a6734e0f70f86fc, 0ea0ae5d80787180efb3, 106bf1dca418c2ecb013, 1172ad4eabda19705748, 121b5ae22e02978a42b6, 1299b589d342b9328e47, 12e5557267dc4a747541, 12f356a50989dd32f548, 1595f64e11f45f1691ff, 185e5370775d5952c309, 18728df813471136f152, 197f33674bebc3ff58d2, 1aa3e31a7006afba6c66, 1b56c86a22c63392b047, 1ecb74051e64260c04e7, 1ed3e6fc477498222591, 20b9b6b470ba081d321f, 217094bd4e9b735b6321, 21cabc4af372f5423eb8, 21e802f2e707a073de27, 231758dd925abf4c94ce, 239650aebfe1897fd25d, 240bce6ea15ecde6eedd, 2596357b79c62d40b5af, 2789746c889178214051, 29de4c77006d5a81f936, 2a579503ec41108c9463, 2b0e39b6c33fa7f57353, 2b2bb36d8ddf850086ca
