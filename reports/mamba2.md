# pBrain • mamba2

Run `mamba2-screen-17-mps` • seed 17 • MPS training • CPU FP32 evaluation

Measured stages took 93.41 s in total, including worker startup. PyTorch 2.16.0, 10,164,512 unique parameters. Weights occupy 40,658,048 bytes (38.775 MiB). The model-only file is 40,698,475 bytes.

Apple M6, 32 GiB, arm64, macOS 27.2.1 (26B7131), Python 3.12.16. Now drawing from 'Battery Power'. Energy unavailable.

## Training

One epoch over 24,000 unique rows, 718,352 non-pad inputs, 411,343 response labels including EOS. 375 AdamW updates, batch 64, microbatch [8]. Training including setup and saves took 71.62 s. Data loading, training and export together took 72.43 s. After five warmups, update time averaged 0.1830 s (349.6 examples/s, 10466 input and 5993 supervised tokens/s).

Final optimiser checkpoint 122,236,443 bytes. Maximum absolute logit error after CPU export 1.91e-06, cached CPU versus full 5.72e-06.

Training process peak RSS 784.8 MiB. Pressure readings ['1'] at step 1, every 10 updates and at completion.
Post-update MPS samples peaked at 166.8 MiB live tensors and 497.7 MiB driver allocations. These overlap and can miss within-step peaks.

| Update | LR | Response loss | Gradient norm before clip |
|---:|---:|---:|---:|
| 1 | 0.0000316 | 6.76508 | 17.9276 |
| 19 | 0.0006000 | 1.75621 | 2.2370 |
| 50 | 0.0005900 | 0.50337 | 0.3115 |
| 100 | 0.0005339 | 0.36625 | 0.5257 |
| 150 | 0.0004388 | 0.32733 | 0.2379 |
| 200 | 0.0003229 | 0.27987 | 0.2829 |
| 250 | 0.0002083 | 0.25227 | 0.1874 |
| 300 | 0.0001170 | 0.26084 | 0.2027 |
| 350 | 0.0000665 | 0.19882 | 0.2439 |
| 375 | 0.0000600 | 0.16435 | 0.3044 |

[All updates](../runs/mamba2-screen-17-mps/history.jsonl) • [Training receipt](../runs/mamba2-screen-17-mps/train.receipt.json)

## Validation

Teacher-forced loss on 1,000 rows and 17,121 labels was 0.34243 nats (perplexity 1.408) in 2.73 s.

Greedy generation stops at EOS or 64 tokens. Exact success requires EOS and strict parsed equality.

| Metric | Count | Rate |
|---|---:|---:|
| eos | 200/200 | 100.0% |
| exact | 28/200 | 14.0% |
| json valid | 200/200 | 100.0% |
| schema valid | 200/200 | 100.0% |
| tool correct | 136/200 | 68.0% |
| Six actionable tools | 11/150 | 7.3% |
| False calls on negatives | 32/50 | 64.0% |
| add_event | 0/25 | 0.0% |
| add_item | 0/25 | 0.0% |
| clarify | 12/25 | 48.0% |
| set_alarm | 1/25 | 4.0% |
| set_heat | 4/25 | 16.0% |
| set_light | 2/25 | 8.0% |
| set_timer | 4/25 | 16.0% |
| unsupported | 5/25 | 20.0% |

108 schema-valid predictions chose the right tool with wrong arguments. 0 continuations contained unexpected control tokens.

Number and time copying counts a field as correct only with the expected tool, type and value.

- degrees matched on 10/25 requests.
- minutes matched on 4/25 requests.
- percent matched on 5/25 requests.
- quantity matched on 3/25 requests.
- time matched on 16/50 requests.

### Error breakdown

Of 172 unsuccessful requests, 64 lacked the correct tool name and 108 named it but failed the complete answer check. 32 of the failures were actionable false calls. The tool and field breakdowns separate routing errors from copying errors. A single synthetic validation split cannot establish reliability on independently written requests.

## One-thread requests

End-to-end median 22.04 ms, p95 29.56 ms, mean 21.57 ms. 3,797 tokens emitted over 200 requests, 6.49 exact successes/s. Peak process RSS 331.6 MiB. Maximum live state 0.829 MiB, reserved 0.829 MiB.

Cold startup 478.4 ms including model load 89.4 ms. First call 12.80 ms. Three training warmups excluded. Each measured request includes tokenisation through parsing. Gold scoring and file I/O are excluded.

[Raw predictions](../runs/mamba2-screen-17-mps/predictions.jsonl) • [Request timings](../runs/mamba2-screen-17-mps/requests-1-0.json)

## Fixed work

Batch one. Three warmups per fresh CPU process. Each row uses the final prompt logits, first selection and 32 forced single-token steps. TTFT includes selection. Times are in ms and memory in MiB.

| Threads | Prefix | n | Load | Prefill p50/p95 | TTFT p50/p95 | Decode p50/p95 | Median tok/s | State prompt / reserved | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [32](../runs/mamba2-screen-17-mps/fixed-1-32.json) | 10 | 94.5 | 2.95/8.85 | 2.96/8.86 | 34.11/72.57 | 938.2 | 0.829 / 0.829 | 294.0 |
| 1 | [128](../runs/mamba2-screen-17-mps/fixed-1-128.json) | 10 | 84.3 | 7.87/9.12 | 7.88/9.13 | 32.73/39.10 | 977.7 | 0.829 / 0.829 | 292.9 |
| 1 | [512](../runs/mamba2-screen-17-mps/fixed-1-512.json) | 10 | 83.8 | 28.40/31.25 | 28.40/31.26 | 34.90/36.73 | 916.9 | 0.829 / 0.829 | 294.4 |
| 1 | [2048](../runs/mamba2-screen-17-mps/fixed-1-2048.json) | 10 | 94.4 | 110.79/114.00 | 110.80/114.00 | 32.43/33.55 | 986.8 | 0.829 / 0.829 | 334.5 |
| 2 | [32](../runs/mamba2-screen-17-mps/fixed-2-32.json) | 10 | 84.7 | 3.05/3.26 | 3.05/3.27 | 35.44/36.04 | 902.9 | 0.829 / 0.829 | 292.6 |
| 2 | [128](../runs/mamba2-screen-17-mps/fixed-2-128.json) | 10 | 86.9 | 9.00/9.62 | 9.00/9.63 | 38.56/39.19 | 829.8 | 0.829 / 0.829 | 293.0 |
| 2 | [512](../runs/mamba2-screen-17-mps/fixed-2-512.json) | 10 | 83.3 | 26.17/26.53 | 26.17/26.54 | 35.79/36.25 | 894.0 | 0.829 / 0.829 | 294.2 |
| 2 | [2048](../runs/mamba2-screen-17-mps/fixed-2-2048.json) | 10 | 84.9 | 101.03/119.70 | 101.03/119.71 | 37.33/39.63 | 857.4 | 0.829 / 0.829 | 336.2 |

The final cache fills the reservation. Nearest-rank p95 is approximate at small sample sizes. Thread settings do not establish affinity. Lengths over 128 measure speed only. Python RSS includes framework and temporary storage. These synthetic requests cannot establish general or edge-device performance.

## Examples

- correct negative • use 56% volume, please  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"unsupported","args":{}}` (EOS True)
- failure • include 15 plates on the shopping list  
  Expected `{"args":{"item":"plates","quantity":15},"tool":"add_item"}`  
  Generated `{"tool":"add_item","args":{"item":"lemons","quantity":15}}` (EOS True)
- negative • can you use 36% volume?  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"set_timer","args":{"minutes":35}}` (EOS True)
- number • make the office lights 94% bright  
  Expected `{"args":{"percent":94,"room":"office"},"tool":"set_light"}`  
  Generated `{"tool":"set_light","args":{"percent":53,"room":"guest room"}}` (EOS True)
- success • can you let me know in 133 minutes?  
  Expected `{"args":{"minutes":133},"tool":"set_timer"}`  
  Generated `{"tool":"set_timer","args":{"minutes":133}}` (EOS True)

## SHA-256 evidence

- Source `89fb012c8cb66f10c00717004e318fecb676446bbee146b1c8986574219f1936`
- Configuration `067ed437a9bf2ff6aa5b26000ca13b3f035bab8659e4af5bdbebfcb09e0721c6`
- Model `cf61dfb06de9f7af6f761ee7489db41814d2300aafd8779b1daff091ae879877`
- Fixed work `2e8aae6245a0d3f765a11a5ee23bf0d020e95857faee04b033cc01662bb890de`
- train.jsonl `6349ee7479ba783e812f752fec18ff3d5555f6c0408ea3d8fbef2d2a7d9bf5f8`
- val.jsonl `b9fe9996eee49e826507f99a6fcce8b3a40588ddf67379cab584422901e97970`
- screen.jsonl `ac1f1fe5d1e26dfcee15415e83a7c32f820543ffc1fb711d593dbbedef3e5ac6`
- tokenizer.json `cca9b637c94af2114094f57c67fc833296d154e85054b210c83239d841e1e087`
- 17-0-order.json `02f7d11c42aaf4232b58d718aac401ecd003c01bc72ba369d4bd52ade8da7d79`
- 17-0-batches.json `3e3bff9eaa77410039d3b32da54b0446a66c89091d8a0ea72afcb5a9c0f62aa7`
- 17-0-labels.json `6b38df4ee7902782c6c2cde4a9f4581dba9547374717f7591253d7be1276c9f3`
- Final checkpoint `bae37861578c569ecb1458d02893eebc72d9b15bea47022ab87fe2504fcfb68a`

## Paired validation and CPU comparison

Pattern `SSSSSSSSSSSS`. Maximum cached/full logit error 1.85e-06 CPU and 2.74e-06 training device. [State checks](check-mamba2.json).

S uses FP32 PyTorch chunks of 32 and direct single-step recurrence. Each S mixer uses an FFN of 672, so changes relative to C (960) also include the narrower FFN. Fixed recurrent state excludes activations and runtime allocations.

Depthwise filters use a uniform distribution on [−0.5, 0.5], the inverse square root of fan-in four. Live bytes by mixer at 128 and 2,048 tokens are {'S': 869376} and {'S': 869376}.

Despite 0.829 MiB of live recurrent state throughout, the one-thread process peaked at 294.0 MiB for 32 tokens and 334.5 MiB for 2,048. Peak RSS includes weights, PyTorch and temporary computation.

The sequential oracle is used only for correctness. [CPU numerical errors](oracle-cpu.json) and [MPS numerical errors](oracle-mps.json) cover outputs, carry, input and parameter gradients.

Wrong or invalid arguments among correctly routed actionable requests occurred on 108/119. Mismatched fields by name were {'item': 14, 'room': 29, 'day': 31, 'title': 23, 'percent': 20, 'quantity': 11, 'degrees': 11, 'time': 22, 'minutes': 17}.

### Against dense

On the same IDs, gained 14 exact and lost 82. The reference had 27/108 argument errors conditional on a correct actionable tool.

| Metric | Reference | Candidate | Difference | Relative |
|---|---:|---:|---:|---:|
| Exact (%) | 48.000 | 14.000 | -34.000 | -70.83% |
| False calls (%) | 62.000 | 64.000 | +2.000 | +3.23% |
| Peak request RSS (MiB) | 329.969 | 331.625 | +1.656 | +0.50% |
| Request median (ms) | 14.802 | 22.039 | +7.237 | +48.89% |

Rate differences are percentage points. One-thread timing pairs below show reference → candidate. Decode is mean ms per step within the median 32-step interval.

| Prefix | Prefill ms | First token ms | Step ms | Live bytes | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.806 → 2.953 | 1.811 → 2.959 | 0.780 → 1.066 | 786432.000 → 869376.000 | 290.922 → 294.031 |
| 128 | 4.835 → 7.870 | 4.839 → 7.875 | 0.771 → 1.023 | 3145728.000 → 869376.000 | 291.312 → 292.938 |
| 512 | 23.692 → 28.397 | 23.696 → 28.403 | 0.919 → 1.091 | 12582912.000 → 869376.000 | 304.344 → 294.359 |
| 2048 | 140.725 → 110.791 | 140.730 → 110.797 | 1.370 → 1.013 | 50331648.000 → 869376.000 | 361.672 → 334.453 |

| Field | Reference correct | Candidate correct |
|---|---:|---:|
| degrees | 15/25 | 10/25 |
| minutes | 20/25 | 4/25 |
| percent | 20/25 | 5/25 |
| quantity | 25/25 | 3/25 |
| time | 24/50 | 16/50 |

Exact gains by ID — 0267e32266813c6476fe, 0459e767d05c3ec0bb83, 04628c3d25424c1b3085, 04d6257585f6f766a6c1, 078bd12efb09f5d3df63, 1164ba86ef5d89de43c5, 1436fce897314d927a34, 14dddcdf5596d709636b, 284efe90312c6d177c58, 2986b38fef21853b79a0, 2bc239f1b3092e09205e, 2cab1dd475f7878b8f07, 36b5535204f612bfcf8c, 39068d8289d7c54a63ba

Exact losses by ID — 00950ca0de639a544c70, 01ca9de6458f5b4d2dfb, 0241c2487bb5a1ca7049, 02bbb95bfbdecbceb83c, 02de749ccb29566b22e0, 034049df2a619cdcc0cc, 051470440069d02e01a2, 054ae89a88faeef30981, 05869bf4914960a39b51, 06578c84d7916ac77240, 06edcc0f28eec57b8dbb, 078a5cc648e7b9f26c64, 085b57563500221f1568, 09c35222c2f0f5438fd8, 0a0b56fd72ceadd214f6, 0a6c0f6d28677f13c02c, 0cb05915f29cad8b9e19, 0cb2115f7eb972cb24d1, 0de8e7250ea461ec7b81, 0dfd4903b321a1b4709d, 0e874a6734e0f70f86fc, 0ea0ae5d80787180efb3, 0ef4253114ace36b1f8a, 106bf1dca418c2ecb013, 10eb3e751f3ed3990ae3, 118c9f8af06db7b29a98, 1197a30e4d055864c332, 11c846a50d95c6d2b23d, 11d895b31726868aab0e, 121b5ae22e02978a42b6, 12e3ca43964b7df25647, 12e5557267dc4a747541, 12f356a50989dd32f548, 1372970509b792ed63b0, 14d1489a331529238bb0, 1513ad33e5310e457932, 155189f12b3cfcb14ba1, 1557bac2649420c84402, 1595f64e11f45f1691ff, 163cf4ab3750c4ba1cda, 1846f2aac91a0adf87bd, 185e5370775d5952c309, 1869bcd7025945588b26, 18728df813471136f152, 1a29c0732528466b61ab, 1a7193c1c549c9fd07db, 1b56c86a22c63392b047, 1c1a8ead59ba0402fa4c, 1cadd0cb5027a1deee5d, 1d4cdcbf233a6a17f231, 1de0ab7e3d0e04560763, 1e6f3cba1ac0ad08cf7f, 1ecb74051e64260c04e7, 20cdc5a0b6ff06b7848f, 21382f06520680ea394b, 213eab0e8a53e7da208f, 21cabc4af372f5423eb8, 21e802f2e707a073de27, 229f8463ab29f14cadd7, 2324860d75b88ed04445, 23351feaf57df9dcc929, 237ff01fb52767031ef2, 240bce6ea15ecde6eedd, 24dbd5ba0fc9b0c11127, 2596357b79c62d40b5af, 262197218191d48f506f, 2728be0f4d1d57b9deb4, 2789746c889178214051, 2853749bd6fee083fd9c, 2947111ce74d38d93727, 2a3232f8f7a348c31d68, 2ae1a6ef2e8c56b8ee77, 2b2bb36d8ddf850086ca, 2badbca27a41a039898c, 2c98eee632f0d9e1ad75, 2fe0932df28bf6abc00b, 34c803cf824322b19bdd, 35fc9add701ff597f3db, 3a2e7e8a93c6dad7e15b, 3ed2c74bd70ac5808a8d, 4a7b480c25bec1c64d55, 4a952e9a89ea138949db

### Against mqa

On the same IDs, gained 22 exact and lost 70. The reference had 63/129 argument errors conditional on a correct actionable tool.

| Metric | Reference | Candidate | Difference | Relative |
|---|---:|---:|---:|---:|
| Exact (%) | 38.000 | 14.000 | -24.000 | -63.16% |
| False calls (%) | 46.000 | 64.000 | +18.000 | +39.13% |
| Peak request RSS (MiB) | 329.578 | 331.625 | +2.047 | +0.62% |
| Request median (ms) | 16.472 | 22.039 | +5.567 | +33.80% |

Rate differences are percentage points. One-thread timing pairs below show reference → candidate. Decode is mean ms per step within the median 32-step interval.

| Prefix | Prefill ms | First token ms | Step ms | Live bytes | Peak RSS MiB |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.782 → 2.953 | 1.787 → 2.959 | 0.789 → 1.066 | 196608.000 → 869376.000 | 290.719 → 294.031 |
| 128 | 5.025 → 7.870 | 5.030 → 7.875 | 0.847 → 1.023 | 786432.000 → 869376.000 | 291.078 → 292.938 |
| 512 | 24.069 → 28.397 | 24.075 → 28.403 | 0.976 → 1.091 | 3145728.000 → 869376.000 | 295.516 → 294.359 |
| 2048 | 143.000 → 110.791 | 143.006 → 110.797 | 1.427 → 1.013 | 12582912.000 → 869376.000 | 310.547 → 334.453 |

| Field | Reference correct | Candidate correct |
|---|---:|---:|
| degrees | 24/25 | 10/25 |
| minutes | 14/25 | 4/25 |
| percent | 25/25 | 5/25 |
| quantity | 18/25 | 3/25 |
| time | 27/50 | 16/50 |

Exact gains by ID — 01a7ec8e70616a301096, 0267e32266813c6476fe, 0459e767d05c3ec0bb83, 04628c3d25424c1b3085, 04d6257585f6f766a6c1, 078bd12efb09f5d3df63, 08b03d80bb3c34d80d50, 0d1efff562fd2230af91, 0dc4364ddc80fdc306b2, 1164ba86ef5d89de43c5, 12d2f603fc2d079f2963, 1436fce897314d927a34, 14dddcdf5596d709636b, 1508cdc65a564ef21fa9, 1c4d4abb48ef8908ce97, 284273c5397b04de7416, 284efe90312c6d177c58, 2986b38fef21853b79a0, 2bc239f1b3092e09205e, 2cab1dd475f7878b8f07, 36b5535204f612bfcf8c, 39068d8289d7c54a63ba

Exact losses by ID — 00950ca0de639a544c70, 01ca9de6458f5b4d2dfb, 0241c2487bb5a1ca7049, 02bbb95bfbdecbceb83c, 034049df2a619cdcc0cc, 04f91b27c459a58ebc13, 051470440069d02e01a2, 06578c84d7916ac77240, 078a5cc648e7b9f26c64, 082a0b8513b0f23ea581, 08871230e762ee29b13c, 09c35222c2f0f5438fd8, 0a0b56fd72ceadd214f6, 0a6c0f6d28677f13c02c, 0cb05915f29cad8b9e19, 0cb2115f7eb972cb24d1, 0d161af4480dd8be8df8, 0de8e7250ea461ec7b81, 0dfd4903b321a1b4709d, 0e874a6734e0f70f86fc, 0ea0ae5d80787180efb3, 106bf1dca418c2ecb013, 10eb3e751f3ed3990ae3, 1172ad4eabda19705748, 118c9f8af06db7b29a98, 1197a30e4d055864c332, 121b5ae22e02978a42b6, 1299b589d342b9328e47, 12e3ca43964b7df25647, 12e5557267dc4a747541, 12f356a50989dd32f548, 1513ad33e5310e457932, 155189f12b3cfcb14ba1, 1557bac2649420c84402, 1595f64e11f45f1691ff, 163cf4ab3750c4ba1cda, 1846f2aac91a0adf87bd, 185e5370775d5952c309, 1869bcd7025945588b26, 18728df813471136f152, 197f33674bebc3ff58d2, 1a29c0732528466b61ab, 1aa3e31a7006afba6c66, 1b56c86a22c63392b047, 1c1a8ead59ba0402fa4c, 1e6f3cba1ac0ad08cf7f, 1ecb74051e64260c04e7, 1ed3e6fc477498222591, 20b9b6b470ba081d321f, 20cdc5a0b6ff06b7848f, 21382f06520680ea394b, 217094bd4e9b735b6321, 21cabc4af372f5423eb8, 21e802f2e707a073de27, 231758dd925abf4c94ce, 239650aebfe1897fd25d, 240bce6ea15ecde6eedd, 24dbd5ba0fc9b0c11127, 2596357b79c62d40b5af, 2789746c889178214051, 28b0d9c8b23df8616849, 29de4c77006d5a81f936, 2a579503ec41108c9463, 2ae1a6ef2e8c56b8ee77, 2b0e39b6c33fa7f57353, 2b2bb36d8ddf850086ca, 2c98eee632f0d9e1ad75, 3ed2c74bd70ac5808a8d, 4a7b480c25bec1c64d55, 4a952e9a89ea138949db
