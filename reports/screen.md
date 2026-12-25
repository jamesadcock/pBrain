# pBrain · Five-model screen

**Dense leads this screen.** It answered 96/200 requests exactly at 32.14 correct requests/s. Median latency was 14.80 ms and peak request RSS was 329.97 MiB. It emitted actionable calls on 31/50 requests needing clarification or refusal. **None is reliable enough for unattended use.**

One seed (17), MPS FP32 training on an Apple M6 with 32 GiB. Power at preflight was Battery Power. CPU FP32 deployment proxy. All five trained from scratch for 375 updates each on the same 24,000 rows and 411,343 supervised labels. The full validation loss covers 1,000 rows. Free generation uses 25 fixed requests per expected tool. Test remains sealed.

[CSV](screen.csv) · [Raw comparison and paired IDs](screen.json) · [Hardware](doctor.json) · [Dataset](dataset.json) · [Registered rule](../LAB.md)

## One-thread commands

| Model | Parameters | File MiB | Peak RSS MiB | Exact /200 | False /50 | JSON /200 | Correct/s | p50 ms | p95 ms | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [dense](control.md) | 10,098,944 | 38.544 | 329.97 | 96 | 31 | 197 | 32.14 | 14.80 | 21.35 | 35.11 |
| [mqa](mqa.md) | 10,098,944 | 38.545 | 329.58 | 76 | 23 | 191 | 22.57 | 16.47 | 22.30 | 38.88 |
| [mamba2](mamba2.md) | 10,164,512 | 38.813 | 331.62 | 28 | 32 | 200 | 6.49 | 22.04 | 29.56 | 71.62 |
| [conv_mqa](conv_mqa.md) | 10,108,160 | 38.583 | 330.14 | 62 | 22 | 199 | 21.14 | 15.48 | 20.84 | 38.72 |
| [hybrid](hybrid.md) | 10,121,480 | 38.637 | 331.06 | 87 | 33 | 198 | 25.84 | 17.04 | 23.66 | 47.13 |

File size includes only exported model weights and serialization. RSS is the lifetime process peak including framework and temporary tensors. Warm timings include tokenisation, greedy generation, detokenisation and strict parsing. Three training warmups and disk I/O are excluded. Correct/s divides exact successes by total measured request time. Each request was timed once.

![Validation quality versus one-thread median latency](screen-quality.svg)

The registered rule keeps models within 2 percentage points of the highest exact rate (48.0%) and at most 1 point above that leader's false-call rate. Eligible models included dense. Median latency decides, then peak RSS. Using higher exact count, lower median latency and lower peak RSS as the three Pareto objectives, mamba2, conv_mqa, hybrid were dominated. False calls are a separate safety concern. The lowest rate was still 44%.

## What changed

- **MQA** cut live state at 128 tokens from 3 to 0.75 MiB. The request process used only 0.39 MiB less peak RSS (0.12%), a small single-run difference. It lost 20 net successes and took 1.67 ms longer at the median. Its FFN also widened from 960 to 1,152.
- **Mamba-2** kept state constant at 869,376 bytes. 200/200 outputs were schema-valid, yet only 28 were exact. Incorrect arguments accounted for 108 failures on correctly identified actionable tools. The chunked path uses 32 steps per chunk and a direct recurrence during decode. No sequential oracle timings enter the table.
- **Convolution plus MQA** shortened median latency by 0.99 ms relative to MQA but lost 14 net successes. It had the fewest false calls.
- **Hybrid** gained 36 and lost 11 exact requests versus conv_mqa. Correct throughput rose from 21.14 to 25.84/s, but median latency rose by 1.56 ms and false calls increased from 22 to 33. The accuracy gain was useful, but the safety and latency trade-off missed the selection rule. Layers 2, 6 and 10 also changed FFN width from 960 to 672, so recurrence alone cannot explain the difference.

## Where answers failed

Dense missed or misidentified the tool on 77 requests. Among correctly routed requests it missed 18 event titles, 5 item names and 4 timer values. Hybrid copied 25/25 timer lengths, yet got only 1/25 complete events and 1/25 alarms right.

| Model | Loss (nats) | Correct tool /200 | Exact actions /150 | Wrong arguments / correctly routed actions | Minutes /25 | Time /50 |
|---|---:|---:|---:|---:|---:|---:|
| dense | 0.1765 | 123 | 81 | 27/108 | 20 | 24 |
| mqa | 0.2143 | 139 | 66 | 63/129 | 14 | 27 |
| mamba2 | 0.3424 | 136 | 11 | 108/119 | 4 | 16 |
| conv_mqa | 0.4554 | 102 | 52 | 40/92 | 25 | 11 |
| hybrid | 0.1937 | 136 | 73 | 49/122 | 25 | 27 |

Wrong arguments include schema failures on a correctly named action. Field matches require the expected tool, value and type. Paired differences below are from identical IDs. Gains and losses refer to the model on the right.

| Pair | Gained | Lost | Both correct | Neither correct |
|---|---:|---:|---:|---:|
| dense → mqa | 17 | 37 | 59 | 87 |
| dense → mamba2 | 14 | 82 | 14 | 90 |
| dense → conv_mqa | 8 | 42 | 54 | 96 |
| dense → hybrid | 18 | 27 | 69 | 86 |
| mqa → mamba2 | 22 | 70 | 6 | 102 |
| mqa → conv_mqa | 27 | 41 | 35 | 97 |
| mqa → hybrid | 35 | 24 | 52 | 89 |
| mamba2 → conv_mqa | 52 | 18 | 10 | 120 |
| mamba2 → hybrid | 72 | 13 | 15 | 100 |
| conv_mqa → hybrid | 36 | 11 | 51 | 102 |

## Fixed work

Each setting used a fresh process, batch one, three complete warmups and ten measured trials. Prefill ends at final prompt logits. Decode feeds 32 fixed tokens after the first selection. Models used identical stored training IDs. Prefixes over 128 are speed stress tests only. Thread counts do not establish core affinity. Per-run reports link to all trials, startup costs and nearest-rank p95 estimates.

![Live FP32 state versus context length](screen-cache.svg)

### Live state at prompt end (MiB)

| Model | Threads | 32 | 128 | 512 | 2,048 |
|---|---:|---:|---:|---:|---:|
| dense | Both | 0.750 | 3.000 | 12.000 | 48.000 |
| mqa | Both | 0.188 | 0.750 | 3.000 | 12.000 |
| mamba2 | Both | 0.829 | 0.829 | 0.829 | 0.829 |
| conv_mqa | Both | 0.073 | 0.214 | 0.776 | 3.026 |
| hybrid | Both | 0.272 | 0.412 | 0.975 | 3.225 |

### Median prefill (ms)

| Model | Threads | 32 | 128 | 512 | 2,048 |
|---|---:|---:|---:|---:|---:|
| dense | 1 | 1.81 | 4.84 | 23.69 | 140.72 |
| dense | 2 | 1.95 | 5.59 | 19.50 | 99.31 |
| mqa | 1 | 1.78 | 5.02 | 24.07 | 143.00 |
| mqa | 2 | 2.03 | 4.86 | 18.84 | 94.18 |
| mamba2 | 1 | 2.95 | 7.87 | 28.40 | 110.79 |
| mamba2 | 2 | 3.05 | 9.00 | 26.17 | 101.03 |
| conv_mqa | 1 | 1.66 | 4.13 | 15.78 | 75.63 |
| conv_mqa | 2 | 1.82 | 4.29 | 13.57 | 53.78 |
| hybrid | 1 | 1.96 | 5.42 | 20.37 | 85.86 |
| hybrid | 2 | 2.04 | 5.17 | 16.52 | 65.03 |

### Median decode (tokens/s)

| Model | Threads | 32 | 128 | 512 | 2,048 |
|---|---:|---:|---:|---:|---:|
| dense | 1 | 1281.87 | 1296.44 | 1087.92 | 730.01 |
| dense | 2 | 1120.09 | 856.11 | 947.16 | 704.30 |
| mqa | 1 | 1267.67 | 1181.09 | 1025.11 | 700.60 |
| mqa | 2 | 994.43 | 969.34 | 900.06 | 726.63 |
| mamba2 | 1 | 938.22 | 977.66 | 916.89 | 986.75 |
| mamba2 | 2 | 902.88 | 829.81 | 893.98 | 857.42 |
| conv_mqa | 1 | 1411.65 | 1391.94 | 1236.32 | 1161.37 |
| conv_mqa | 2 | 1207.81 | 1123.58 | 1162.48 | 1080.20 |
| hybrid | 1 | 1258.04 | 1041.39 | 1011.57 | 1103.25 |
| hybrid | 2 | 1186.02 | 1182.91 | 1134.54 | 1048.18 |

### Peak process RSS (MiB)

| Model | Threads | 32 | 128 | 512 | 2,048 |
|---|---:|---:|---:|---:|---:|
| dense | 1 | 290.92 | 291.31 | 304.34 | 361.67 |
| dense | 2 | 290.94 | 291.69 | 304.36 | 361.72 |
| mqa | 1 | 290.72 | 291.08 | 295.52 | 310.55 |
| mqa | 2 | 290.72 | 290.95 | 295.86 | 311.89 |
| mamba2 | 1 | 294.03 | 292.94 | 294.36 | 334.45 |
| mamba2 | 2 | 292.64 | 292.95 | 294.16 | 336.23 |
| conv_mqa | 1 | 291.58 | 291.72 | 295.50 | 331.22 |
| conv_mqa | 2 | 291.77 | 291.69 | 296.08 | 333.27 |
| hybrid | 1 | 293.19 | 293.41 | 299.69 | 349.95 |
| hybrid | 2 | 293.11 | 293.22 | 296.83 | 351.70 |

State totals were measured from allocated tensors and checked against the independent analytical budget. Reserved sizes include another 32 positions for attention. At 2,048 tokens MQA used 12 MiB for KV versus 48 for dense. The one-thread process peaks were 310.55 and 361.67 MiB respectively. The same large difference did not appear on short commands.

A second [rotating-order pass](repeat-mps.json) remeasured all 40 settings. Median decode speed changed by +6.9% across settings (range -3.1% to +25.6%). The tables retain the original pass. Timing variation can change close rankings. Temperature was not measured, so its contribution is unknown.

## Confirmation estimate

Allow **about 45 minutes** for 15 fresh runs at these speeds, including 34.7 minutes for training and 10.3 for validation and one CPU sweep per run. Retaining latest and final checkpoints plus the model files scales to 3.96 GiB. Allow at least 5 GiB of free space for logs and temporary saves.

This estimate triples each measured training duration for three epochs, then multiplies by three seeds. Evaluation keeps measured process overhead and loss work, scales request work from 200 to 1,000 and fixed trials from 10 to 30. It excludes a second timing pass, final test scoring and interruptions. A single seed and synthetic wording cannot establish deployment reliability. Confirmation has not been launched.

## Reproduction

Run `python -m pBrain compare --profile screen` inside the environment. The [comparison JSON](screen.json) records source and checkpoint hashes, paired IDs, the common schedule digest and both timing passes. Each receipt hashes the stage receipts and their raw outputs. The original control was reused after regression checks. The other four models used the same update, scoring and timing code with model-specific construction and state accounting.

- **dense** · [receipt](../runs/dense-screen-17-mps/status.json) · [updates](../runs/dense-screen-17-mps/history.jsonl) · [requests](../runs/dense-screen-17-mps/requests-1-0.json) · [predictions](../runs/dense-screen-17-mps/predictions.jsonl) · [fixed work](../runs/dense-screen-17-mps/fixed-1-128.json) · [repeat](../runs/repeat-dense-screen-17-mps/fixed-1-128.json)
- **mqa** · [receipt](../runs/mqa-screen-17-mps/status.json) · [updates](../runs/mqa-screen-17-mps/history.jsonl) · [requests](../runs/mqa-screen-17-mps/requests-1-0.json) · [predictions](../runs/mqa-screen-17-mps/predictions.jsonl) · [fixed work](../runs/mqa-screen-17-mps/fixed-1-128.json) · [repeat](../runs/repeat-mqa-screen-17-mps/fixed-1-128.json)
- **mamba2** · [receipt](../runs/mamba2-screen-17-mps/status.json) · [updates](../runs/mamba2-screen-17-mps/history.jsonl) · [requests](../runs/mamba2-screen-17-mps/requests-1-0.json) · [predictions](../runs/mamba2-screen-17-mps/predictions.jsonl) · [fixed work](../runs/mamba2-screen-17-mps/fixed-1-128.json) · [repeat](../runs/repeat-mamba2-screen-17-mps/fixed-1-128.json)
- **conv_mqa** · [receipt](../runs/conv_mqa-screen-17-mps/status.json) · [updates](../runs/conv_mqa-screen-17-mps/history.jsonl) · [requests](../runs/conv_mqa-screen-17-mps/requests-1-0.json) · [predictions](../runs/conv_mqa-screen-17-mps/predictions.jsonl) · [fixed work](../runs/conv_mqa-screen-17-mps/fixed-1-128.json) · [repeat](../runs/repeat-conv_mqa-screen-17-mps/fixed-1-128.json)
- **hybrid** · [receipt](../runs/hybrid-screen-17-mps/status.json) · [updates](../runs/hybrid-screen-17-mps/history.jsonl) · [requests](../runs/hybrid-screen-17-mps/requests-1-0.json) · [predictions](../runs/hybrid-screen-17-mps/predictions.jsonl) · [fixed work](../runs/hybrid-screen-17-mps/fixed-1-128.json) · [repeat](../runs/repeat-hybrid-screen-17-mps/fixed-1-128.json)
