# pBrain on Hugging Face

[Public model](https://huggingface.co/jamesadcock/pBrain) · [Verified revision](https://huggingface.co/jamesadcock/pBrain/tree/430237d3fbc441ba080441c69bf8d305717c1674) · [Model card](model_card.md)

The release is **MQA Instruction v3b, seed 29**. We chose it after reviewing the [booking and edit comparison](../reports/mqa-instruction-v3b/comparison.md). The original development criteria retained Instruction v2, and the local preview still defaults to MQA v5.

## Download and run

Follow the [standalone CPU instructions](model_card.md#try-it-locally) to run a request with Python 3.12 and the Hugging Face CLI. The public download includes the runtime, tokenizer and weights. No sign-in or training data is required.

To reproduce the verified release, replace the download command in the model card with this one.

```sh
hf download jamesadcock/pBrain --revision 430237d3fbc441ba080441c69bf8d305717c1674 --local-dir pbrain-mqa
```

The 74 FP32 tensors contain 10,098,944 parameters. The SHA-256 checksum of `model.safetensors` is `0109d267ac2a66bc5da0f274b540fe0620d12b98ef64c289d25af1ca5a2f4674`.

## Rebuild and check the release

These maintainer commands require the original training environment, local runs and evaluation receipts. Run them from the project root with a new output directory. The [exporter](export.py) checks the training and benchmark records, compares every tensor after conversion and tests four examples. It performs no network operations.

```sh
uv pip install --python .venv/bin/python --target runs/huggingface/deps --no-deps safetensors==0.8.0
export PYTHONPATH="$PWD/runs/huggingface/deps"
.venv/bin/python -B hub/export.py runs/huggingface/rebuild
hf download jamesadcock/pBrain --revision 430237d3fbc441ba080441c69bf8d305717c1674 --local-dir runs/huggingface/verify-430237d
.venv/bin/python -B hub/replay.py runs/huggingface/rebuild runs/huggingface/verify-430237d
```

The [replay check](replay.py) verifies the download against the trusted local manifest before importing the downloaded code. It then compares every decoded string and end-token flag with the original benchmark journal.

The anonymous download matched all 19 release files and reproduced all 600 responses, including errors. The model answered 550 requests exactly and proposed unwanted actions on 7 of the 360 requests requiring no action. The preview never executes a proposal.
