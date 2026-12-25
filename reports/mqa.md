# pBrain • mqa

Run `mqa-screen-17-mps` • seed 17 • MPS training • CPU FP32 evaluation

Measured stages took 57.95 s in total, including worker startup. PyTorch 2.16.0, 10,098,944 unique parameters. Weights occupy 40,395,776 bytes (38.524 MiB). The model-only file is 40,417,381 bytes.

Apple M6, 32 GiB, arm64, macOS 27.2.1 (26B7131), Python 3.12.16. Now drawing from 'Battery Power'. Energy unavailable.

## Training

One epoch over 24,000 unique rows, 718,352 non-pad inputs, 411,343 response labels including EOS. 375 AdamW updates, batch 64, microbatch [8]. Training including setup and saves took 38.88 s. Data loading, training and export together took 39.58 s. After five warmups, update time averaged 0.0988 s (648.1 examples/s, 19399 input and 11109 supervised tokens/s).

Final optimiser checkpoint 121,367,995 bytes. Maximum absolute logit error after CPU export 1.67e-06, cached CPU versus full 4.77e-06.

Training process peak RSS 769.5 MiB. Pressure readings ['1'] at step 1, every 10 updates and at completion.
Post-update MPS samples peaked at 175.9 MiB live tensors and 328.7 MiB driver allocations. These overlap and can miss within-step peaks.

| Update | LR | Response loss | Gradient norm before clip |
|---:|---:|---:|---:|
| 1 | 0.0000316 | 6.74981 | 22.4598 |
| 19 | 0.0006000 | 2.30691 | 2.4399 |
| 50 | 0.0005900 | 0.55303 | 1.0660 |
| 100 | 0.0005339 | 0.22164 | 0.7782 |
| 150 | 0.0004388 | 0.12375 | 0.6951 |
| 200 | 0.0003229 | 0.06707 | 0.3476 |
| 250 | 0.0002083 | 0.04101 | 0.2867 |
| 300 | 0.0001170 | 0.03455 | 0.1827 |
| 350 | 0.0000665 | 0.01887 | 0.1210 |
| 375 | 0.0000600 | 0.01104 | 0.0831 |

[All updates](../runs/mqa-screen-17-mps/history.jsonl) • [Training receipt](../runs/mqa-screen-17-mps/train.receipt.json)

## Validation

Teacher-forced loss on 1,000 rows and 17,121 labels was 0.21431 nats (perplexity 1.239) in 1.47 s.

Greedy generation stops at EOS or 64 tokens. Exact success requires EOS and strict parsed equality.

| Metric | Count | Rate |
|---|---:|---:|
| eos | 200/200 | 100.0% |
| exact | 76/200 | 38.0% |
| json valid | 191/200 | 95.5% |
| schema valid | 151/200 | 75.5% |
| tool correct | 139/200 | 69.5% |
| Six actionable tools | 66/150 | 44.0% |
| False calls on negatives | 23/50 | 46.0% |
| add_event | 0/25 | 0.0% |
| add_item | 7/25 | 28.0% |
| clarify | 0/25 | 0.0% |
| set_alarm | 17/25 | 68.0% |
| set_heat | 9/25 | 36.0% |
| set_light | 19/25 | 76.0% |
| set_timer | 14/25 | 56.0% |
| unsupported | 10/25 | 40.0% |

47 schema-valid predictions chose the right tool with wrong arguments. 0 continuations contained unexpected control tokens.

Number and time copying counts a field as correct only with the expected tool, type and value.

- degrees matched on 24/25 requests.
- minutes matched on 14/25 requests.
- percent matched on 25/25 requests.
- quantity matched on 18/25 requests.
- time matched on 27/50 requests.

### Error breakdown

Of 124 unsuccessful requests, 61 lacked the correct tool name and 63 named it but failed the complete answer check. 23 of the failures were actionable false calls. The tool and field breakdowns separate routing errors from copying errors. A single synthetic validation split cannot establish reliability on independently written requests.

## One-thread requests

End-to-end median 16.47 ms, p95 22.30 ms, mean 16.83 ms. 3,902 tokens emitted over 200 requests, 22.57 exact successes/s. Peak process RSS 329.6 MiB. Maximum live state 0.363 MiB, reserved 0.750 MiB.

Cold startup 437.3 ms including model load 77.8 ms. First call 12.11 ms. Three training warmups excluded. Each measured request includes tokenisation through parsing. Gold scoring and file I/O are excluded.

[Raw predictions](../runs/mqa-screen-17-mps/predictions.jsonl) • [Request timings](../runs/mqa-screen-17-mps/requests-1-0.json)

## Fixed work

Batch one. Three warmups per fresh CPU process. Each row uses the final prompt logits, first selection and 32 forced single-token steps. TTFT includes selection. Times are in ms and memory in MiB.

| Threads | Prefix | n | Load | Prefill p50/p95 | TTFT p50/p95 | Decode p50/p95 | Median tok/s | State prompt / reserved | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [32](../runs/mqa-screen-17-mps/fixed-1-32.json) | 10 | 80.5 | 1.78/2.13 | 1.79/2.14 | 25.24/25.53 | 1267.7 | 0.188 / 0.375 | 290.7 |
| 1 | [128](../runs/mqa-screen-17-mps/fixed-1-128.json) | 10 | 86.7 | 5.02/5.12 | 5.03/5.13 | 27.09/28.05 | 1181.1 | 0.750 / 0.938 | 291.1 |
| 1 | [512](../runs/mqa-screen-17-mps/fixed-1-512.json) | 10 | 77.9 | 24.07/24.35 | 24.07/24.35 | 31.22/32.64 | 1025.1 | 3.000 / 3.188 | 295.5 |
| 1 | [2048](../runs/mqa-screen-17-mps/fixed-1-2048.json) | 10 | 77.6 | 143.00/143.75 | 143.01/143.76 | 45.67/46.49 | 700.6 | 12.000 / 12.188 | 310.5 |
| 2 | [32](../runs/mqa-screen-17-mps/fixed-2-32.json) | 10 | 76.1 | 2.03/2.32 | 2.03/2.33 | 32.18/32.34 | 994.4 | 0.188 / 0.375 | 290.7 |
| 2 | [128](../runs/mqa-screen-17-mps/fixed-2-128.json) | 10 | 76.4 | 4.86/5.62 | 4.86/5.63 | 33.01/39.21 | 969.3 | 0.750 / 0.938 | 291.0 |
| 2 | [512](../runs/mqa-screen-17-mps/fixed-2-512.json) | 10 | 81.8 | 18.84/19.41 | 18.84/19.41 | 35.55/36.29 | 900.1 | 3.000 / 3.188 | 295.9 |
| 2 | [2048](../runs/mqa-screen-17-mps/fixed-2-2048.json) | 10 | 76.5 | 94.18/96.06 | 94.19/96.06 | 44.04/44.32 | 726.6 | 12.000 / 12.188 | 311.9 |

The final cache fills the reservation. Nearest-rank p95 is approximate at small sample sizes. Thread settings do not establish affinity. Lengths over 128 measure speed only. Python RSS includes framework and temporary storage. These synthetic requests cannot establish general or edge-device performance.

## Examples

- correct negative • please arrange a taxi at 21:45 on wednesday  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"unsupported","args":{}}` (EOS True)
- failure • would you set the heat to 24 C in the kitchen?  
  Expected `{"args":{"degrees":24,"room":"kitchen"},"tool":"set_heat"}`  
  Generated `{"tool":"set_heat","args":{"degrees":24,"room":"bathroom"}}` (EOS True)
- invalid • please wake me up on thursday at 16:00  
  Expected `{"args":{"day":"thursday","time":"16:00"},"tool":"set_alarm"}`  
  Generated `{"tool":"set_light","args":{"day":"friday","time":"16:00"}}` (EOS True)
- negative • use 56% volume, please  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"set_light","args":{"percent":56,"room":"bathroom"}}` (EOS True)
- number • can you let me know in 133 minutes?  
  Expected `{"args":{"minutes":133},"tool":"set_timer"}`  
  Generated `{"tool":"set_timer","args":{"minutes":13}}` (EOS True)
- success • include 15 plates on the shopping list  
  Expected `{"args":{"item":"plates","quantity":15},"tool":"add_item"}`  
  Generated `{"tool":"add_item","args":{"item":"plates","quantity":15}}` (EOS True)

## SHA-256 evidence

- Source `10e5d73a007880a442013d3df41fcf9c7bf16afdb88d366e611497aabbe48331`
- Configuration `067ed437a9bf2ff6aa5b26000ca13b3f035bab8659e4af5bdbebfcb09e0721c6`
- Model `28df36a0a7fae0074e74b8062e7f0062e165c93d6890cbd010f896cd9dd8c93b`
- Fixed work `2e8aae6245a0d3f765a11a5ee23bf0d020e95857faee04b033cc01662bb890de`
- train.jsonl `6349ee7479ba783e812f752fec18ff3d5555f6c0408ea3d8fbef2d2a7d9bf5f8`
- val.jsonl `b9fe9996eee49e826507f99a6fcce8b3a40588ddf67379cab584422901e97970`
- screen.jsonl `ac1f1fe5d1e26dfcee15415e83a7c32f820543ffc1fb711d593dbbedef3e5ac6`
- tokenizer.json `cca9b637c94af2114094f57c67fc833296d154e85054b210c83239d841e1e087`
- 17-0-order.json `02f7d11c42aaf4232b58d718aac401ecd003c01bc72ba369d4bd52ade8da7d79`
- 17-0-batches.json `3e3bff9eaa77410039d3b32da54b0446a66c89091d8a0ea72afcb5a9c0f62aa7`
- 17-0-labels.json `6b38df4ee7902782c6c2cde4a9f4581dba9547374717f7591253d7be1276c9f3`
- Final checkpoint `5a47018aca8881c39495430d05b9f493ffffe23c5dd515db7a8b5ea21d20531d`

## Paired validation and CPU comparison

Pattern `QQQQQQQQQQQQ`. Maximum cached/full logit error 1.64e-06 CPU and 1.82e-06 training device. [State checks](check-mqa.json).

Q uses one stored KV head and four queries. The expanded views have zero head stride and share storage. Backend workspace may include temporary copies. Q also widens the FFN from 960 to 1,152. The unchanged-width ablation is deferred.

Wrong or invalid arguments among correctly routed actionable requests occurred on 63/129. Mismatched fields by name were {'room': 21, 'title': 11, 'minutes': 10, 'time': 6, 'item': 15, 'quantity': 5, 'day': 1}.

### Against dense

On the same IDs, gained 17 exact and lost 37. The reference had 27/108 argument errors conditional on a correct actionable tool.

| Metric | Reference | Candidate | Difference | Relative |
|---|---:|---:|---:|---:|
| Exact (%) | 48.000 | 38.000 | -10.000 | -20.83% |
| False calls (%) | 62.000 | 46.000 | -16.000 | -25.81% |
| Peak request RSS (MiB) | 329.969 | 329.578 | -0.391 | -0.12% |
| Request median (ms) | 14.802 | 16.472 | +1.670 | +11.28% |

Rate differences are percentage points. One-thread timing pairs below show reference → candidate. Decode is mean ms per step within the median 32-step interval.

| Prefix | Prefill ms | First token ms | Step ms | Live bytes | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.806 → 1.782 | 1.811 → 1.787 | 0.780 → 0.789 | 786432.000 → 196608.000 | 290.922 → 290.719 |
| 128 | 4.835 → 5.025 | 4.839 → 5.030 | 0.771 → 0.847 | 3145728.000 → 786432.000 | 291.312 → 291.078 |
| 512 | 23.692 → 24.069 | 23.696 → 24.075 | 0.919 → 0.976 | 12582912.000 → 3145728.000 | 304.344 → 295.516 |
| 2048 | 140.725 → 143.000 | 140.730 → 143.006 | 1.370 → 1.427 | 50331648.000 → 12582912.000 | 361.672 → 310.547 |

Exact gains by ID — 04f91b27c459a58ebc13, 082a0b8513b0f23ea581, 08871230e762ee29b13c, 0d161af4480dd8be8df8, 1172ad4eabda19705748, 1299b589d342b9328e47, 197f33674bebc3ff58d2, 1aa3e31a7006afba6c66, 1ed3e6fc477498222591, 20b9b6b470ba081d321f, 217094bd4e9b735b6321, 231758dd925abf4c94ce, 239650aebfe1897fd25d, 28b0d9c8b23df8616849, 29de4c77006d5a81f936, 2a579503ec41108c9463, 2b0e39b6c33fa7f57353

Exact losses by ID — 01a7ec8e70616a301096, 02de749ccb29566b22e0, 054ae89a88faeef30981, 05869bf4914960a39b51, 06edcc0f28eec57b8dbb, 085b57563500221f1568, 08b03d80bb3c34d80d50, 0d1efff562fd2230af91, 0dc4364ddc80fdc306b2, 0ef4253114ace36b1f8a, 11c846a50d95c6d2b23d, 11d895b31726868aab0e, 12d2f603fc2d079f2963, 1372970509b792ed63b0, 14d1489a331529238bb0, 1508cdc65a564ef21fa9, 1a7193c1c549c9fd07db, 1c4d4abb48ef8908ce97, 1cadd0cb5027a1deee5d, 1d4cdcbf233a6a17f231, 1de0ab7e3d0e04560763, 213eab0e8a53e7da208f, 229f8463ab29f14cadd7, 2324860d75b88ed04445, 23351feaf57df9dcc929, 237ff01fb52767031ef2, 262197218191d48f506f, 2728be0f4d1d57b9deb4, 284273c5397b04de7416, 2853749bd6fee083fd9c, 2947111ce74d38d93727, 2a3232f8f7a348c31d68, 2badbca27a41a039898c, 2fe0932df28bf6abc00b, 34c803cf824322b19bdd, 35fc9add701ff597f3db, 3a2e7e8a93c6dad7e15b
