# Technical starting points

Use the documentation for the installed dependency version. The experiment's sizes, budgets, architecture combinations and quality rules are design choices. The papers do not predict performance on this Mac.

## Architecture

- [Multi-query attention · Shazeer](https://arxiv.org/abs/1911.02150) explains why multiple query heads can share one set of keys and values.
- [Transformers are SSMs · Dao and Gu](https://arxiv.org/abs/2405.21060) describes Mamba-2 and state space duality. The [chunk algorithm walkthrough](https://tridao.me/blog/2024/mamba2-part3-algorithm/) explains the intra-chunk and inter-chunk contributions.
- [Mamba-2 reference module](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py) documents the projection split, state shape and decode update. Use this as a reference when testing portable PyTorch code. Record a commit if comparing with upstream. Mac training should not require Triton.
- [LFM2 technical report, section 2](https://arxiv.org/html/2511.23404v1) discusses gated short convolutions, attention and hardware profiling. The C variants in this pack are controlled experiments inspired by those observations.
- [Falcon-H1 technical report](https://arxiv.org/abs/2507.22448) gives a useful comparison with a parallel hybrid. [TII’s tiny tool caller](https://huggingface.co/tiiuae/Falcon-H1-Tiny-Tool-Calling-90M) and [TACT](https://huggingface.co/Glimmer-X/TACT-tiny-function-calling-model) illustrate the task at two scales. External published scores are not comparable to this fixture.

## Implementation

- [Apple · PyTorch on Metal](https://developer.apple.com/metal/pytorch/) and [PyTorch · MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html) cover installation and device checks.
- [MPS functions](https://docs.pytorch.org/docs/stable/mps.html) and [MPS environment variables](https://docs.pytorch.org/docs/stable/mps_environment_variables.html) cover allocation counters, timing synchronisation and fallback.
- [Intra-op threads](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html), [inter-op threads](https://docs.pytorch.org/docs/stable/generated/torch.set_num_interop_threads.html) and [benchmark utilities](https://docs.pytorch.org/docs/stable/utils/benchmark.html) help isolate CPU measurements.
- [Scaled dot product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) documents masking and backend limitations. Test non-square query and key shapes explicitly.
- [Hugging Face Tokenizers pre-tokenizers](https://huggingface.co/docs/tokenizers/api/pre-tokenizers) documents digit isolation and byte-level processing.
