# Models and environment

Every result in the manuscript comes from the checkpoints below, loaded from a local Hugging Face
cache at the commit shown. The commit is the `main` ref of each repository at the time of the runs,
recorded from the cache rather than from the repository's moving head.

| key in the code | repository | revision |
|---|---|---|
| `qwen3b` | Qwen/Qwen2.5-3B-Instruct | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| `qwen7b` | Qwen/Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` |
| `qwen14b` | Qwen/Qwen2.5-14B-Instruct | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |
| `qwen32b` | Qwen/Qwen2.5-32B-Instruct | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` |
| `mistral7b` | mistralai/Mistral-7B-Instruct-v0.3 | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| `phi35` | microsoft/Phi-3.5-mini-instruct | `2fe192450127e6a83f7441aef6e3ca586c338b77` |
| `olmo7b` | allenai/OLMo-2-1124-7B-Instruct | `470b1fba1ae01581f270116362ee4aa1b97f4c84` |

## Software

| package | version |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.8.0+cu128 |
| Transformers | 4.57.6 |
| PEFT | 0.22.0 |
| CUDA runtime | 12.8 |
| NumPy / SciPy | as pinned by the environment above |

Hardware: NVIDIA L40 (48 GB), one model per GPU, two for the 32B checkpoint. All inference in
bfloat16; fine-tuning as LoRA (r=16, alpha=32, dropout 0.05) on the attention and feed-forward
projections, AdamW at 1e-4, batch 8, three epochs.

## Seeds

`torch.manual_seed(0)` is fixed for every run. The `--seed` argument controls the data draw and the
order in which training examples are presented, not a second source of parameter randomness; the seed
replicates reported in the paper are therefore three data draws, not three initialisations.
