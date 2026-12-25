# Pug

Pug is an experimental, code-focused language model built with PyTorch.

The initial goal is deliberately small: train a compact decoder-only Transformer
that can complete code in C++, Rust, and Python. The first model is a base
completion model, not an instruction-following assistant.

## Model

| Setting | Value |
| --- | ---: |
| Parameters | ~15.7M |
| Vocabulary | 16,384 |
| Hidden size | 384 |
| Transformer layers | 4 |
| Attention heads | 6 |
| Intermediate size | 1,536 |
| Context length | 1,024 |
| Architecture | Decoder-only Transformer |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| MLP activation | SwiGLU |

The parameter estimate assumes bias-free attention and MLP projections,
tied token embeddings, two RMSNorms per block, and one final RMSNorm.

## Installation

Pug requires Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

Installing the package also registers the `pug` command.

## Collecting a code corpus

Prepare a plain-text file containing one public GitHub repository per line
(`owner/repository`). Lines beginning with `#` are ignored:

```text
# Curated repositories
owner/cpp-project
owner/rust-project
owner/python-project
```

The repository includes a curated starter list in `data/repositories.txt`
(6 C++, 6 Rust, and 5 Python projects). Collect only repositories whose
GitHub metadata reports an explicitly allowlisted SPDX license. Repositories
without a recognized license, archived/disabled repositories, and repositories
over the size limit are skipped. The collector does not infer a license from
repository contents. It performs shallow Git clones and writes a
`collection-manifest.json` with each result.

```bash
pug collect --repositories data/repositories.txt --output data/raw
```

The GitHub API allows unauthenticated requests with a lower rate limit. Set
`GITHUB_TOKEN` in the environment to use an existing token and increase the
available rate limit. The token is never written to the manifest.

The allowlist is a conservative project policy, not legal advice. Review each
repository and its files before using the code. A repository-level license
does not guarantee that every file or dependency has the same license.

## Repository-level dataset splitting

Split whole repository roots instead of individual files. This keeps files from
the same project in exactly one partition and reduces train/test leakage. With
the starter corpus, shell-expand the collected repository directories:

```bash
pug split \
  --repositories data/raw/*/ \
  --validation-fraction 0.15 \
  --test-fraction 0.15 \
  --seed 1 \
  --output data/splits.json
```

The JSON manifest records repository roots assigned to `train`,
`validation`, and `test`. Splitting is deterministic for the same inputs and
seed. With very small corpora, a requested partition may be empty so at least
one repository remains in training.

Use the manifest to build separate token files with the same tokenizer.
Train the tokenizer on training repositories only; do not train it on
validation or test source code. Then prepare all three partitions:

```bash
pug prepare \
  --split-manifest data/splits.json \
  --tokenizer artifacts/tokenizer.json \
  --output-dir data/processed \
  --sequence-length 1024
```

This creates `train.bin`, `validation.bin`, `test.bin`, and a
`dataset-manifest.json` with repository, unique-file, token, and block counts.
Exact duplicate files are assigned to the earliest partition
(train -> validation -> test), so identical files cannot leak across splits.
The source split manifest is validated for overlapping repository roots.

## Training the tokenizer

After splitting repositories, train the tokenizer using only the training
repositories. Passing the split manifest is safest: Pug reads only its
`train` partition, so validation and test roots cannot accidentally leak into
tokenizer training.

```bash
pug tokenizer-train \
  --split-manifest data/splits.json \
  --output artifacts/tokenizer.json \
  --vocab-size 16384
```

You can also pass explicit training roots with `--repositories`.

Files are filtered by supported source extensions, maximum size, UTF-8
validity, and exact-content SHA-256 deduplication before BPE training. The
tokenizer training iterator streams source files instead of loading the full
corpus into memory.

## CLI

Train from a prepared token dataset:

```bash
pug train --train-data data/processed/train.bin
```

### Local CPU training profile

For a first run on a machine without a CUDA GPU, Pug includes a conservative
15M-parameter profile with a 256-token context, batch size 1, gradient
accumulation, one epoch, and no mixed precision. It reduces activation memory,
but CPU training will still be slow; start with a small corpus before attempting
a longer run.

Prepare the datasets with the same context length as the model:

```bash
pug prepare \
  --split-manifest data/splits.json \
  --tokenizer artifacts/tokenizer.json \
  --output-dir data/processed-local \
  --sequence-length 256

pug train \
  --model-config configs/pug_15m_local.yaml \
  --training-config configs/training_local.yaml \
  --train-data data/processed-local/train.bin \
  --validation-data data/processed-local/validation.bin \
  --batch-size 1 \
  --device cpu
```

The default training batch size is 1 to avoid unexpectedly large CPU memory
usage. Increase it explicitly only after checking available memory.

Optionally provide validation data, choose a batch size/device, or resume a
checkpoint:

```bash
pug train \
  --train-data data/processed/train.bin \
  --validation-data data/processed/validation.bin \
  --batch-size 4 \
  --device cuda \
  --resume checkpoints/latest.pt
```

Generate code from a prompt:

```bash
pug generate \
  --checkpoint checkpoints/best.pt \
  --tokenizer artifacts/tokenizer.json \
  --prompt "int main() {" \
  --max-new-tokens 128
```

Use `--greedy` for deterministic greedy decoding. Sampling options include
`--temperature`, `--top-k`, `--top-p`, and `--repetition-penalty`.
The `--device` option accepts `auto`, `cpu`, or `cuda`.

Evaluate a checkpoint on a held-out token dataset:

```bash
pug evaluate --checkpoint checkpoints/best.pt --data data/processed/test.bin
```

Evaluation reports token-weighted cross-entropy loss, perplexity, and token count.

Inspect the model configuration and checkpoint metadata:

```bash
pug info --checkpoint checkpoints/latest.pt
```

Every command accepts `--help` for its full options. Model and training
configuration paths default to `configs/pug_15m.yaml` and
`configs/training.yaml`.

## Python API

```python
import torch

from pug import ModelConfig, PugModel, PugTokenizer

config = ModelConfig.from_yaml("configs/pug_15m.yaml")
model = PugModel(config)
tokenizer = PugTokenizer.from_file("artifacts/tokenizer.json")

prompt = tokenizer.encode("int main() {")
input_ids = torch.tensor([prompt], device=next(model.parameters()).device)
output_ids = model.generate(
    input_ids,
    max_new_tokens=128,
    temperature=0.8,
    top_k=40,
    top_p=0.95,
    repetition_penalty=1.05,
    eos_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True))
```

The model returns `(logits, loss)` from `forward`. When targets are omitted,
loss is `None`. Inputs and targets are integer token-ID tensors with shape
`(batch, sequence)`.

## Generation

`generate` returns the prompt concatenated with generated tokens.
`generate_stream` yields each new token as a `(batch, 1)` tensor. Both
support temperature, top-k, nucleus (top-p) sampling, repetition penalty, and
optional EOS stopping. Generation switches to evaluation mode and restores the
previous training mode afterward.

Generation currently recomputes the full context at every step; KV caching is
a future optimization.

## Training

Training settings live separately from model architecture settings:

```yaml
training:
  epochs: 3
  learning_rate: 0.0003
  min_learning_rate: 0.00003
  warmup_steps: 100
  gradient_accumulation_steps: 1
  max_gradient_norm: 1.0
  mixed_precision: none
  checkpoint_dir: checkpoints
  log_dir: runs/pug
```

Python training API:

```python
from torch.utils.data import DataLoader

from pug import ModelConfig, PugModel
from pug.data import TokenBlockDataset
from pug.trainer import Trainer
from pug.training_config import TrainingConfig

model = PugModel(ModelConfig.from_yaml("configs/pug_15m.yaml"))
dataset = TokenBlockDataset("data/processed/train.bin", sequence_length=1024)
loader = DataLoader(dataset, batch_size=4, shuffle=True)
trainer = Trainer(
    model,
    loader,
    TrainingConfig.from_yaml("configs/training.yaml"),
)
history = trainer.train()
```

The trainer supports AdamW, linear warmup with cosine decay, gradient
accumulation and clipping, BF16/FP16 autocast, validation, TensorBoard metrics,
and atomic checkpoints. Checkpoints include model, optimizer, scheduler, scaler,
training counters, and RNG state. Resume with
`trainer.load_checkpoint("checkpoints/latest.pt")` before calling
`trainer.train()`.

Choose `mixed_precision: bf16` when the selected device supports it.
FP16 requires CUDA. CPU training remains available with `mixed_precision: none`.

## Preparing a token dataset

The preparation command discovers supported source files, skips common
generated/vendor directories, ignores binary and non-UTF-8 files, removes
exact-content duplicates across partitions, and packs token IDs into three
memory-mapped `uint16` streams. Each source file receives an EOS boundary.

`TokenBlockDataset` returns `(input_ids, target_ids)` tensors for causal
next-token prediction. The target sequence is the input sequence shifted by one.

## Evaluation API

```python
from pug.evaluation import evaluate_model

metrics = evaluate_model(model, test_loader, device="cpu")
print(metrics["loss"], metrics["perplexity"], metrics["tokens"])
```

Evaluation weights every target token equally, including a smaller final batch,
and restores the model's previous train/eval mode.

## Project principles

- Implement the Transformer architecture directly in PyTorch.
- Keep local development and CPU testing possible.
- Use cloud GPU compute for substantial training runs.
- Use properly licensed, filtered, and deduplicated code datasets.
- Keep training configuration explicit and reproducible.

## License

Pug is released under the MIT License. See [LICENSE](LICENSE).
