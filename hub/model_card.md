---
language:
  - en
library_name: pytorch
tags:
  - pbrain
  - multi-query-attention
  - function-calling
  - structured-output
  - safetensors
datasets:
  - roneneldan/TinyStories
  - HuggingFaceFW/fineweb-edu
---

# pBrain · MQA Instruction v3b

This experimental **10,098,944-parameter** decoder translates a short English request into one JSON object. It can propose a new calendar event, timer, alarm, shopping-list addition, light setting or heating setting. It can also request clarification or decline an unsupported operation. The supplied preview runs locally on CPU and never executes an action.

**Review every proposal.** An edit or lookup can still become an unintended booking. The model has no access to a calendar, the current date or previous messages.

## Try it locally

Download this public model with the Hugging Face CLI. No sign-in is required. The bundle includes the native pBrain PyTorch implementation, so you can run the preview without a training checkout. Review the downloaded Python files before running them. The commands below target Python 3.12 on macOS or Linux.

```sh
hf download jamesadcock/pBrain --local-dir pbrain-mqa
cd pbrain-mqa
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B predict.py --verify
.venv/bin/python -B predict.py --ask \
  "Schedule book club on Monday at 19:00." \
  "Move training on Saturday at 10:30 to 11:00." \
  "Schedule training on Saturday."
```

Expected standard output

```jsonl
{"tool":"add_event","args":{"day":"monday","time":"19:00","title":"book club"}}
{"tool":"unsupported","args":{}}
{"tool":"clarify","args":{}}
```

The optional `--ask` display helper prints “What time should I use?” to standard error for the third request. That question comes from a rule-based helper. The model emits only the JSON. Its command format is `<BOS>request<SEP>response<EOS>`. The preview uses greedy decoding, allows up to 63 prompt tokens plus two control tokens, and predicts up to 64 tokens with a 128-position cache. It rejects incomplete or schema-invalid replies.

## Results and selection

Seed 29 had the fewest false calls and the most exact responses among the three v3b checkpoints on a comparison of 600 synthetic requests. **This checkpoint was chosen after viewing those results.** They describe observed behaviour on that set and should not be treated as an independent estimate for the selected seed.

| Measure | v2 seed 29 | v3b seed 29 |
|---|---:|---:|
| Exact responses | 497/600 | 550/600 (91.67%) |
| Exact new bookings | 167/180 | 167/180 (92.78%) |
| Unwanted actions on edits | 41/180 | 5/180 (2.78%) |
| Unwanted actions on all no-action requests | 43/360 | 7/360 (1.94%) |

Across all three v3b seeds, exact responses totalled 1,638/1,800 and false calls totalled 40/1,080. These totals repeat the same 600 requests three times. An exact match requires the intended tool and arguments plus an end token. A false call is a schema-valid proposed action where no action was appropriate.

The original development rule retained Instruction v2. V3b failed one of nine checks when seed 43 rejected a valid heating request. Seed 29 scored 1,000/1,000 on the separate structured validation set. This experimental release leaves the project's defaults unchanged.

## Training and limitations

The decoder has 12 layers, width 256, four query heads sharing one key/value head per layer, a 1,152-wide GELU feed-forward network, RoPE, RMSNorm and tied embeddings. The 4,096-entry tokenizer matches the 200M-token base run on TinyStories V2 and FineWeb-Edu. The base model was instruction-tuned on synthetic commands. The final v3b pass continued from Instruction v2 seed 29 for 512 updates on 32,768 examples with response-only loss.

The schema has a closed set of arguments, including 24 event titles, weekdays and quarter-hour times. Existing-event edits, cancellations and lookups should return `unsupported`. Missing details should return `clarify`. Title changes and indirect calendar questions remain risky. There is no open-ended chat or reliable support for arbitrary names, dates or event titles.

The bundle contains FP32 inference weights in SafeTensors, the tokenizer, native model code, an example check and a SHA-256 manifest. It excludes optimiser state and training data. The loader uses `experiment.json` for architecture dimensions. `config.json` summarises the custom architecture for inspection.

[Project source](https://github.com/jamesadcock/pBrain/tree/9bc1a53a22658790d1097c688fb6636e1dec7c30) · [Three-seed comparison and limitations](https://github.com/jamesadcock/pBrain/blob/9bc1a53a22658790d1097c688fb6636e1dec7c30/reports/mqa-instruction-v3b/comparison.md)
