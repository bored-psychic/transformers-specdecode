# Speculative decoding on Apple Silicon with MLX

Speculative decoding experiments for a 4-bit Qwen3-4B target (`mlx-community/Qwen3-4B-4bit`) running on MLX. Instead of a separate draft model, small draft heads are trained on the frozen target's own hidden states and propose several tokens at a time, which the target then checks in one forward pass. The repo contains a parallel head that predicts K = 5 tokens in a single pass, a chained recurrent head that drafts up to K = 7 tokens one after another, verification of an 8-node draft tree, and an FR-Spec style output layer reduced to the 16,384 most frequent tokens. Decoding is greedy throughout.

## How it works

1. **Draft.** A head takes the target's hidden state at the last verified position and the embedding of the last confirmed token, and proposes the tokens that follow.
2. **Verify.** The target runs once over the confirmed token plus the drafts. The longest prefix matching the target's own greedy choices is kept, along with one further token from the target.
3. **Roll back.** Key/value cache entries for rejected drafts are trimmed. For the tree, only the winning branch is kept.

Verification batches are capped at 8 tokens (1 confirmed + at most 7 drafted).

| Component | Design |
|---|---|
| Parallel head | About 19.4M parameters. Fuses the hidden state and token embedding through a 1024-wide bottleneck. The output projection starts at zero, so each head starts from the target's own hidden state. |
| Chained head | About 23.1M parameters. Fuses hidden states from an early layer, a middle layer and the final output, then updates a GRU-style state at each draft step. Trained with KL, cross-entropy and feature losses, with scheduled use of its own predictions. |
| Tree verification | 8 nodes including the root, up to depth 3, using the first three parallel heads. Uses an ancestor attention mask and rotary positions based on depth, so sibling nodes share a position. |
| FR-Spec vocabulary | Drafts are scored over 16,384 tokens instead of the full vocabulary. Verification always uses the full vocabulary. |
| N-gram lookup | Optional for the chained head. Drafts from repeated 3- and 4-token sequences when one is found, and otherwise uses the head. |

## Files

| File | Purpose |
|---|---|
| `generate_distill_data.py` | Generates training sequences with the target from CodeAlpaca, GSM8K and Alpaca prompts |
| `draft_head_model.py` | Trained parallel head, plus baseline and speculative generation loops |
| `train_parallel_head.py` | Trains the parallel head, then runs a one-prompt speed test |
| `chained_head_model.py` | Chained head, layer taps, reduced output layer, n-gram lookup and generation loop |
| `train_chained_head.py` | Trains the chained head, then benchmarks several values of K on six prompts |
| `step1_tree_frspec.py` | Compares the baseline, the parallel head, FR-Spec and tree verification on six prompts |
| `parallel_head.py` | Earlier, simpler parallel head with a draft latency test and an untrained correctness check |
| `diagnose_spec.py` | Draft-model reference: Qwen3-0.6B drafting for Qwen3-4B, with standalone speeds |
| `sweep_k.py` | Sweeps K = 4 to 8 for the same 0.6B/4B pair |
| `sweep_14b.py` | Sweeps K = 3, 5, 7 with Qwen3-14B as the target |
| `distill_qwen3_4b.jsonl` | 450 generated sequences: 150 each of code, math and general |
| `frspec_vocab_16k.npy` | Reduced vocabulary written by `train_chained_head.py` |
| `*_config.json` | Head settings and validation metrics from the saved checkpoints |

## Setup

Requires a Mac with Apple Silicon.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mlx mlx-lm numpy datasets
```

Developed with Python 3.15, mlx 0.32.5, mlx-lm 0.32.2, numpy 2.5.5 and datasets 5.2.0. Models and datasets are downloaded from Hugging Face on first use.

**Not in the repo:** trained head weights (`*.safetensors`) and the Hugging Face cache (`hf_cache/`). Train a head before running `step1_tree_frspec.py`.

**Absolute paths:** the default paths in `generate_distill_data.py`, `train_parallel_head.py` and `train_chained_head.py` point to the original machine, so pass the path flags shown below. `step1_tree_frspec.py` has no flags; edit `data_path` and `weights_path` at the top of its `main()`.

## Usage

Run everything from the repo root.

### 1. Generate training data (optional)

A 450-sequence dataset is already included. To generate a new one:

```bash
python generate_distill_data.py --out distill_new.jsonl --per-domain 500 --max-tokens 256
```

If the output file already exists, the script resumes and appends to it. One sequence in five is sampled at temperature 0.6; the rest are greedy.

### 2. Train a draft head

```bash
python train_parallel_head.py --data distill_qwen3_4b.jsonl --out parallel_head_k5.safetensors
```

```bash
python train_chained_head.py --data distill_qwen3_4b.jsonl --out chained_head_k7.safetensors --vocab-out frspec_vocab_16k.npy
```

| Flag | Parallel default | Chained default |
|---|---|---|
| `--k` | 5 | 7 |
| `--epochs` | 8 | 10 |
| `--batch-size` | 128 | 128 |
| `--lr` | 1e-3 | 1e-3 |
| `--bottleneck` | 1024 | n/a |
| `--state-dim` | n/a | 1024 |
| `--vocab-k` | n/a | 16384 |

Both scripts hold out the last 10% of sequences for validation, save the checkpoint with the best validation tau, and write a matching `_config.json`. Hidden states for the whole dataset are cached in memory.

### 3. Benchmark

`step1_tree_frspec.py` expects a parallel head trained with the default `--k` and `--bottleneck`.

```bash
python step1_tree_frspec.py
```

The draft-model references take no flags:

```bash
python diagnose_spec.py
python sweep_k.py
python sweep_14b.py
```

## Results

These are the validation metrics stored in the config files. **Tau** is the expected number of tokens produced per target pass, where 1.0 means no draft is ever accepted.

| Head | Validation tau | Accuracy by draft position (%) |
|---|---|---|
| Parallel, K = 5 | 1.918 | 53.94, 27.97, 16.70, 10.89, 7.95 |
| Chained, K = 7 | 1.663 | 39.38, 18.05, 10.88, 7.36, 5.78, 4.42, 3.77 |

The two rows are not a like-for-like comparison: the parallel head is scored over the full vocabulary, while the chained head is limited to the 16,384-token vocabulary, which covers 96.06% of validation tokens. Each row comes from a single training run and 45 held-out sequences.

No speed measurements are included, because no benchmark logs have been saved yet.

## Limitations

- The training set is small, and the built-in benchmarks use at most six prompts with one timed run each.
- Greedy speculative decoding should reproduce the target's greedy output, but batched and single-token passes can round differently and flip near-ties. Check the match output for each run. The "100% Exact Match" text in the `step1_tree_frspec.py` summary heading is fixed text, not a measured result; mismatches are reported in the `[Diag prompt ...]` lines above it.
- `step1_tree_frspec.py` builds its reduced vocabulary from the full dataset, including the validation sequences. `train_chained_head.py` uses only the training split.
