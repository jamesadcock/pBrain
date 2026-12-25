# pBrain • Dense Transformer control

Run `dense-screen-17-mps` • seed 17 • MPS training • CPU FP32 evaluation

Measured stages took 53.56 s in total, including worker startup. PyTorch 2.16.0, 10,098,944 unique parameters. Weights occupy 40,395,776 bytes (38.524 MiB). The model-only file is 40,416,613 bytes.

Apple M6, 32 GiB, arm64, macOS 27.2.1 (26B7131), Python 3.12.16. Now drawing from 'Battery Power'. Energy unavailable.

## Training

One epoch over 24,000 unique rows, 718,352 non-pad inputs, 411,343 response labels including EOS. 375 AdamW updates, batch 64, microbatch [8]. Training including setup and saves took 35.11 s. Data loading, training and export together took 35.78 s. After five warmups, update time averaged 0.0893 s (716.7 examples/s, 21455 input and 12286 supervised tokens/s).

Final optimiser checkpoint 121,367,227 bytes. Maximum absolute logit error after CPU export 1.19e-06, cached CPU versus full 2.62e-06.

Training process peak RSS 768.0 MiB. Pressure readings ['1'] at step 1, every 10 updates and at completion.
Post-update MPS samples peaked at 154.6 MiB live tensors and 320.7 MiB driver allocations. These overlap and can miss within-step peaks.

| Update | LR | Response loss | Gradient norm before clip |
|---:|---:|---:|---:|
| 1 | 0.0000316 | 6.68797 | 22.1332 |
| 19 | 0.0006000 | 2.33737 | 2.6407 |
| 50 | 0.0005900 | 0.52374 | 0.7179 |
| 100 | 0.0005339 | 0.17196 | 0.3816 |
| 150 | 0.0004388 | 0.08481 | 0.1953 |
| 200 | 0.0003229 | 0.05204 | 0.3751 |
| 250 | 0.0002083 | 0.03325 | 0.3378 |
| 300 | 0.0001170 | 0.02134 | 0.1234 |
| 350 | 0.0000665 | 0.00917 | 0.0612 |
| 375 | 0.0000600 | 0.00421 | 0.0363 |

[All updates](../runs/dense-screen-17-mps/history.jsonl) • [Training receipt](../runs/dense-screen-17-mps/train.receipt.json)

## Validation

Teacher-forced loss on 1,000 rows and 17,121 labels was 0.17651 nats (perplexity 1.193) in 1.40 s.

Greedy generation stops at EOS or 64 tokens. Exact success requires EOS and strict parsed equality.

| Metric | Count | Rate |
|---|---:|---:|
| eos | 200/200 | 100.0% |
| exact | 96/200 | 48.0% |
| json valid | 197/200 | 98.5% |
| schema valid | 189/200 | 94.5% |
| tool correct | 123/200 | 61.5% |
| Six actionable tools | 81/150 | 54.0% |
| False calls on negatives | 31/50 | 62.0% |
| add_event | 3/25 | 12.0% |
| add_item | 20/25 | 80.0% |
| clarify | 5/25 | 20.0% |
| set_alarm | 3/25 | 12.0% |
| set_heat | 15/25 | 60.0% |
| set_light | 20/25 | 80.0% |
| set_timer | 20/25 | 80.0% |
| unsupported | 10/25 | 40.0% |

27 schema-valid predictions chose the right tool with wrong arguments. 0 continuations contained unexpected control tokens.

Number and time copying counts a field as correct only with the expected tool, type and value.

- degrees matched on 15/25 requests.
- minutes matched on 20/25 requests.
- percent matched on 20/25 requests.
- quantity matched on 25/25 requests.
- time matched on 24/50 requests.

### Error breakdown

Of 104 unsuccessful requests, 77 lacked the correct tool name and 27 named it but failed the complete answer check. 31 of the failures were actionable false calls. The tool and field breakdowns separate routing errors from copying errors. A single synthetic validation split cannot establish reliability on independently written requests.

## One-thread requests

End-to-end median 14.80 ms, p95 21.35 ms, mean 14.94 ms. 3,780 tokens emitted over 200 requests, 32.14 exact successes/s. Peak process RSS 330.0 MiB. Maximum live KV 1.242 MiB, reserved 3.000 MiB.

Cold startup 414.6 ms including model load 74.3 ms. First call 8.78 ms. Three training warmups excluded. Each measured request includes tokenisation through parsing. Gold scoring and file I/O are excluded.

[Raw predictions](../runs/dense-screen-17-mps/predictions.jsonl) • [Request timings](../runs/dense-screen-17-mps/requests-1-0.json)

## Fixed work

Batch one. Three warmups per fresh CPU process. Each row uses the final prompt logits, first selection and 32 forced single-token steps. TTFT includes selection. Times are in ms and memory in MiB.

| Threads | Prefix | n | Load | Prefill p50/p95 | TTFT p50/p95 | Decode p50/p95 | Median tok/s | KV prompt / reserved | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [32](../runs/dense-screen-17-mps/fixed-1-32.json) | 10 | 75.7 | 1.81/2.02 | 1.81/2.02 | 24.96/25.80 | 1281.9 | 0.750 / 1.500 | 290.9 |
| 1 | [128](../runs/dense-screen-17-mps/fixed-1-128.json) | 10 | 75.5 | 4.84/4.91 | 4.84/4.91 | 24.68/24.76 | 1296.4 | 3.000 / 3.750 | 291.3 |
| 1 | [512](../runs/dense-screen-17-mps/fixed-1-512.json) | 10 | 73.5 | 23.69/24.22 | 23.70/24.22 | 29.41/30.38 | 1087.9 | 12.000 / 12.750 | 304.3 |
| 1 | [2048](../runs/dense-screen-17-mps/fixed-1-2048.json) | 10 | 74.9 | 140.72/141.77 | 140.73/141.77 | 43.83/44.04 | 730.0 | 48.000 / 48.750 | 361.7 |
| 2 | [32](../runs/dense-screen-17-mps/fixed-2-32.json) | 10 | 74.8 | 1.95/1.97 | 1.96/1.98 | 28.57/28.82 | 1120.1 | 0.750 / 1.500 | 290.9 |
| 2 | [128](../runs/dense-screen-17-mps/fixed-2-128.json) | 10 | 91.1 | 5.59/6.70 | 5.60/6.70 | 37.38/40.43 | 856.1 | 3.000 / 3.750 | 291.7 |
| 2 | [512](../runs/dense-screen-17-mps/fixed-2-512.json) | 10 | 80.2 | 19.50/19.67 | 19.51/19.67 | 33.79/37.65 | 947.2 | 12.000 / 12.750 | 304.4 |
| 2 | [2048](../runs/dense-screen-17-mps/fixed-2-2048.json) | 10 | 78.3 | 99.31/101.28 | 99.32/101.29 | 45.44/53.99 | 704.3 | 48.000 / 48.750 | 361.7 |

The final cache fills the reservation. Nearest-rank p95 is approximate at small sample sizes. Thread settings do not establish affinity. Lengths over 128 measure speed only. Python RSS includes framework and temporary storage. These synthetic requests cannot establish general or edge-device performance.

## Examples

- correct negative • pencil in team meeting for monday  
  Expected `{"args":{},"tool":"clarify"}`  
  Generated `{"tool":"clarify","args":{}}` (EOS True)
- failure • please wake me up on thursday at 16:00  
  Expected `{"args":{"day":"thursday","time":"16:00"},"tool":"set_alarm"}`  
  Generated `{"tool":"add_event","args":{"day":"thursday","time":"16:00","title":"planning"}}` (EOS True)
- invalid • wake me up on saturday at 12:15  
  Expected `{"args":{"day":"saturday","time":"12:15"},"tool":"set_alarm"}`  
  Generated `{"tool":"add_event","args":{"day":"saturday","time":"12:15","title":"oranges","time":"01:15","title":"planning"}}` (EOS True)
- negative • use 56% volume, please  
  Expected `{"args":{},"tool":"unsupported"}`  
  Generated `{"tool":"add_item","args":{"item":"oranges","quantity":56}}` (EOS True)
- number • let me know in 90 minutes  
  Expected `{"args":{"minutes":90},"tool":"set_timer"}`  
  Generated `{"tool":"set_timer","args":{"minutes":9}}` (EOS True)
- success • include 15 plates on the shopping list  
  Expected `{"args":{"item":"plates","quantity":15},"tool":"add_item"}`  
  Generated `{"tool":"add_item","args":{"item":"plates","quantity":15}}` (EOS True)

## SHA-256 evidence

- Source `b536ef96d5e187c381d1982756687ea2b37e3ba7156700c9643e61c44ca94497`
- Configuration `067ed437a9bf2ff6aa5b26000ca13b3f035bab8659e4af5bdbebfcb09e0721c6`
- Model `71e6ef827ab6e02175fed9a8c87479a5904da0ff3f56725398919c5f90b7ae8e`
- Fixed work `2e8aae6245a0d3f765a11a5ee23bf0d020e95857faee04b033cc01662bb890de`
- train.jsonl `6349ee7479ba783e812f752fec18ff3d5555f6c0408ea3d8fbef2d2a7d9bf5f8`
- val.jsonl `b9fe9996eee49e826507f99a6fcce8b3a40588ddf67379cab584422901e97970`
- screen.jsonl `ac1f1fe5d1e26dfcee15415e83a7c32f820543ffc1fb711d593dbbedef3e5ac6`
- tokenizer.json `cca9b637c94af2114094f57c67fc833296d154e85054b210c83239d841e1e087`
- 17-0-order.json `02f7d11c42aaf4232b58d718aac401ecd003c01bc72ba369d4bd52ade8da7d79`
- 17-0-batches.json `3e3bff9eaa77410039d3b32da54b0446a66c89091d8a0ea72afcb5a9c0f62aa7`
- 17-0-labels.json `6b38df4ee7902782c6c2cde4a9f4581dba9547374717f7591253d7be1276c9f3`
- Final checkpoint `dd7de1b8fba01317d560a9515c19350e356ace620cc14e427530a4ce57167ca3`
