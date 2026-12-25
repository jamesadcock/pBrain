# pBrain • Debug benchmark only

Run `bench-smoke` • seed 17 • CPU training • CPU FP32 evaluation

Measured stages took 1.34 s in total, including worker startup. PyTorch 2.16.0, 651,936 unique parameters. Weights occupy 2,607,744 bytes (2.487 MiB). The model-only file is 2,613,811 bytes.

## Validation

Teacher-forced loss on 8 rows and 160 labels was 2.28852 nats (perplexity 9.860) in 0.00 s.

Greedy generation stops at EOS or 64 tokens. Exact success requires EOS and strict parsed equality.

| Metric | Count | Rate |
|---|---:|---:|
| eos | 4/4 | 100.0% |
| exact | 0/4 | 0.0% |
| json valid | 2/4 | 50.0% |
| schema valid | 0/4 | 0.0% |
| tool correct | 1/4 | 25.0% |
| Six actionable tools | 0/4 | 0.0% |
| add_event | 0/1 | 0.0% |
| add_item | 0/1 | 0.0% |
| set_alarm | 0/1 | 0.0% |
| set_heat | 0/1 | 0.0% |

0 schema-valid predictions chose the right tool with wrong arguments. 0 continuations contained unexpected control tokens.

Number and time copying counts a field as correct only with the expected tool, type and value.

- degrees matched on 0/1 requests.
- quantity matched on 0/1 requests.
- time matched on 0/2 requests.

## One-thread requests

End-to-end median 3.93 ms, p95 4.52 ms, mean 3.77 ms. 90 tokens emitted over 4 requests, 0.00 exact successes/s. Peak process RSS 256.3 MiB. Maximum live KV 0.099 MiB, reserved 0.281 MiB.

Cold startup 331.0 ms including model load 5.6 ms. First call 2.31 ms. Three training warmups excluded. Each measured request includes tokenisation through parsing. Gold scoring and file I/O are excluded.

[Raw predictions](../runs/bench-smoke/predictions.jsonl) • [Request timings](../runs/bench-smoke/requests-1-0.json)

## Fixed work

Batch one. Three warmups per fresh CPU process. Each row uses the final prompt logits, first selection and 32 forced single-token steps. TTFT includes selection. Times are in ms and memory in MiB.

| Threads | Prefix | n | Load | Prefill p50/p95 | TTFT p50/p95 | Decode p50/p95 | Median tok/s | KV prompt / reserved | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [32](../runs/bench-smoke/fixed-1-32.json) | 2 | 5.8 | 0.23/0.24 | 0.24/0.24 | 4.25/4.27 | 7527.2 | 0.070 / 0.141 | 216.8 |

The final cache fills the reservation. Nearest-rank p95 is approximate at small sample sizes. Thread settings do not establish affinity. Lengths over 128 measure speed only. Python RSS includes framework and temporary storage. These synthetic requests cannot establish general or edge-device performance.

## Examples

- invalid • include 15 plates on the shopping list  
  Expected `{"args":{"item":"plates","quantity":15},"tool":"add_item"}`  
  Generated `{"tool":"add_light","args":{"day":"saturday","time":"10:30","title":"dinner"}}` (EOS True)

## SHA-256 evidence

- Source `b536ef96d5e187c381d1982756687ea2b37e3ba7156700c9643e61c44ca94497`
- Configuration `067ed437a9bf2ff6aa5b26000ca13b3f035bab8659e4af5bdbebfcb09e0721c6`
- Model `a3d3d3381aa146cb6211d0a74091c79652d797d3f8710d7126387e0137885001`
- Fixed work `2e8aae6245a0d3f765a11a5ee23bf0d020e95857faee04b033cc01662bb890de`
- train.jsonl `6349ee7479ba783e812f752fec18ff3d5555f6c0408ea3d8fbef2d2a7d9bf5f8`
- val.jsonl `b9fe9996eee49e826507f99a6fcce8b3a40588ddf67379cab584422901e97970`
- screen.jsonl `ac1f1fe5d1e26dfcee15415e83a7c32f820543ffc1fb711d593dbbedef3e5ac6`
- tokenizer.json `cca9b637c94af2114094f57c67fc833296d154e85054b210c83239d841e1e087`
- 17-0-order.json `02f7d11c42aaf4232b58d718aac401ecd003c01bc72ba369d4bd52ade8da7d79`
- 17-0-batches.json `3e3bff9eaa77410039d3b32da54b0446a66c89091d8a0ea72afcb5a9c0f62aa7`
- 17-0-labels.json `6b38df4ee7902782c6c2cde4a9f4581dba9547374717f7591253d7be1276c9f3`
