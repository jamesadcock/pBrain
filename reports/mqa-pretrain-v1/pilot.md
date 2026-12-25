# pBrain MQA pretraining · MacBook pilot

**Pilot passed on 25 December 2026.** The Mac processed **34,871 training targets/s** during 50 timed updates. At that rate the prepared 200M run would take approximately **1 hour 37 minutes** including evaluation and checkpoint overhead. The pilot finished and exited. The full run is unstarted at zero updates. There is no trained 200M base model yet.

[Measured results](../../runs/mqa-pretrain-v1-pilot/result.json) · [Step log](../../runs/mqa-pretrain-v1-pilot/steps.jsonl) · [Validation and completions](../../runs/mqa-pretrain-v1-pilot/validation.json) · [Data manifest](../../data/pretrain-v1/manifest.json) · [All commands](../../LOCAL.md#mqa-pretraining)

## Start the full run

```sh
cd ~/src/pBrain && .venv/bin/python -B -m pBrain pretrain start
```

This launches a local background worker. Its run ID is `mqa-pretrain-v1`. It checks for existing compatible work, then starts at seed 17 from random weights if none exists. The pilot's 768,000 targets and optimiser state are separate. Use `pretrain status` to check the live worker and `pretrain stop` to save at an update boundary. The [operating guide](../../LOCAL.md#monitor-and-recover) has exact commands for stopping and resuming.

## Measured training performance

The [environment record](../../runs/mqa-pretrain-v1-pilot/environment.json) identifies an Apple M6, 32 GiB unified memory, macOS 27.2.1 build 26B7131, native arm64 Python 3.12.16 and PyTorch 2.16.0. The Mac reported battery power with Low Power Mode off. All model updates used native FP32 MPS with CPU fallback disabled. PyTorch used one intra-op and one inter-op thread.

| Measurement | Result |
|---|---:|
| Pilot updates | 60 |
| Warm-up, first 10 updates | 128,000 targets in 3.680 s |
| Timed, next 50 updates | 640,000 targets in 18.353 s |
| Throughput including in-loop monitoring | 34,871 targets/s |
| Mean time per timed update | 367.1 ms |
| Training loss, timed mean / last | 7.6198 / 7.2003 nats |
| Global gradient norm before clipping, mean / maximum | 2.132 / 3.898 |
| Last learning rate | 0.00004604 |
| Process peak resident memory during timing | 533.2 MiB |
| Maximum sampled live Metal tensors | 163.9 MiB |
| Maximum sampled Metal driver allocation | 1,136.7 MiB |
| Pilot wall time including setup, validation, checkpoint and verified export | 26.607 s |

Both ends of the timed region and every complete update were synchronised with MPS. The timed region includes data assembly, 5 microbatches of 10 blocks, gradient clipping, AdamW, logging and monitoring. Each update has 35 TinyStories and 15 FineWeb-Edu blocks. The 50 timed updates account for 448,000 and 192,000 targets respectively. Summed update times were 18.300 s. The remaining 0.053 s was loop and monitoring overhead.

Metal samples were taken immediately after each synchronised update. They can miss transient peaks inside the update. RSS, live tensors and driver allocations overlap on unified memory and must not be added. Memory pressure stayed normal at all eight checks. System swap stayed at its pre-existing 6,866.12 MiB.

## Held-out next-token performance

| Corpus | Targets | Initial loss | Step 60 loss | Step 60 perplexity |
|---|---:|---:|---:|---:|
| TinyStories V2 | 100,096 | 8.3540 | 6.9792 | 1,074.03 |
| FineWeb-Edu | 100,096 | 8.3664 | 7.7742 | 2,378.47 |
| Weighted 70/30 | 200,192 | 8.3577 | **7.2177** | **1,363.33** |

Loss is cross-entropy in nats per target. Combined perplexity is the exponential of the weighted loss. Step 60 was the better of the two pilot measurements. Re-evaluating the saved checkpoint reproduced the same losses. Generated text remained repetitive. This short run covers only the beginning of the 782-update learning-rate warm-up and does not establish sustained learning, fluent generation or calendar accuracy. Full-run best and final validation scores remain unmeasured.

## Duration estimates

| Target budget | Training at measured rate | With estimated overhead | Prepared |
|---|---:|---:|---|
| 200M | 1 h 35 min 35 s | 1 h 36 min 41 s | Yes |
| 500M | 3 h 58 min 59 s | About 4 h 2 min | No |
| 1B | 7 h 57 min 57 s | About 8 h 3 min | No |

Divide the target count by 34,871.12 to estimate training seconds. For 200M the overhead model adds 35 validation and sample passes averaging 1.669 s, 66 checkpoint writes at 0.102 s and one verified export at 0.711 s. The larger projections scale the same overhead fraction. Only the 200M schedule is implemented and provisioned. Larger runs would require additional unique data and a new schedule. No source download or preparation time is included in these duration estimates. The timing window lasted 18.35 seconds, so sustained temperature, power, sleep and other workloads could change actual performance.

| Separate overhead | Measured time |
|---|---:|
| Initial source acquisition, overlapping downloads, approximately | 3 min 22 s |
| Document split, validation reservation and BPE fitting | 3.62 s |
| Shard packing, duplicate and integrity audit | 43.15 s |
| Initial / final validation without generation | 1.627 / 1.570 s |
| Initial / final fixed completions | 0.078 / 0.063 s |

The source acquisition interval is estimated from first local metadata creation to publication of the last raw source manifest. The complete first preparation window, including transfer, orchestration and processing, was about 4 min 18 s. Existing packed data is reusable.

## Data and model

| Stream | Training documents used | Training targets | Held-out documents used | Held-out targets |
|---|---:|---:|---:|---:|
| TinyStories V2 GPT-4 | 670,838 | 140,000,000 | 482 | 100,096 |
| FineWeb-Edu | 39,914 | 60,000,000 | 72 | 100,096 |

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) was pinned to `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. The dataset card identifies CDLA-Sharing 1.0. Only `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` were used. The separator is a standalone `<|endoftext|>` line. The entire official validation file was excluded from training, including its first incomplete fragment.
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) was pinned to `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. The dataset card identifies ODC-By. Only the `sample-10BT` training split’s text column was streamed. The cache contains 44,405 documents from 45 bounded, deterministically shuffled row groups. Each group uses seed 17 plus its index. Validation takes normalised hashes whose first 64 bits modulo 128 equal zero. The [range manifest](../../data/pretrain-v1/raw/fine/manifest.json) contains the exact source and downloaded range hashes.

Both corpora were processed incrementally. Empty, invalid, oversized, control-token and duplicate records were excluded. Validation hashes were reserved before tokenizer fitting and packing. The four document indexes passed a cross-stream and cross-split duplicate check. The final document of each stream is clipped to the exact token budget. Each little-endian uint16 shard starts with an EOS context token and uses EOS between documents. Each 257-ID span advances 256 IDs, giving exactly 256 next-token labels with no duplicated target.

The [new tokenizer](../../data/pretrain-v1/tokenizer.json) has 4,096 entries including all byte values and individual digits, with PAD, BOS, SEP and EOS at 0–3. Its bounded fitting sample used 10.50 MB of TinyStories, 4.50 MB of FineWeb-Edu and 512 training-only command/JSON pairs. Command examples were excluded from gradient updates. No instruction validation or test data was used. The tokenizer SHA-256 is `eff9ab7e926e26ddebdd238b92b1a209765419d78df6dea2c70650ed12a64932`.

The [profile](../../pretrain-v1.json) uses the existing tied 10,098,944-parameter MQA with 12 Q blocks, four queries per shared KV head, width 256 and FFN width 1,152. Full 256-position rows start independently, with caches disabled and one next-token shift. AdamW uses betas 0.9/0.95, epsilon 1e-8, matrix weight decay 0.1 and clipping at 1.0. The 200M schedule has 15,625 updates, linear warm-up to 0.0006 by step 782 and cosine decay to 0.00006.

## Recovery and handoff

The [MPS probe](../../runs/mqa-pretrain-v1-pilot/probe/result.json) compared a second update with and without saving and restoring the first. Loss was identical. Maximum absolute weight difference was 1.86 × 10⁻⁹. The [portable pilot export](../../runs/mqa-pretrain-v1-pilot/export/) passed [independent CPU verification](../../runs/mqa-pretrain-v1-pilot/export/verification.json) on two fixed prompts with zero maximum logit difference and identical greedy token IDs. All 24 pretraining tests passed. The temporary controller fixture initially lacked the required configuration metadata. That test fixture was corrected and rerun. No pilot update failed or required a microbatch change.

The full worker alternates recovery files, tracks source cursors and random states, keeps independent best and final checkpoints, and freezes milestones at exactly 50,009,600, 100,006,400 and 200,000,000 targets. Completion requires the independent CPU reload. Follow [later instruction tuning](../../LOCAL.md#later-instruction-tuning) only after a completed base export. No instruction tuning was run.
