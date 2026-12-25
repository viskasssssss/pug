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

## Development

Pug requires Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

## Model usage

```python
import torch

from pug import ModelConfig, PugModel

config = ModelConfig.from_yaml("configs/pug_15m.yaml")
model = PugModel(config)

input_ids = torch.randint(0, config.vocab_size, (1, 32))
logits, loss = model(input_ids, targets=input_ids)

print(logits.shape)
print(loss)
```

The model returns `(logits, loss)`. When targets are omitted, loss is
`None`. Inputs and targets are integer token-ID tensors with shape
`(batch, sequence)`.

## Preparing a token dataset

The data pipeline discovers supported source files, skips common generated or
vendor directories, ignores binary/non-UTF-8 files, and packs token IDs into a
memory-mapped `uint16` stream. Each source file receives an EOS boundary.

```python
from pug import PugTokenizer
from pug.data import build_token_dataset, iter_code_files

files = list(iter_code_files("data/raw"))
tokenizer = PugTokenizer.from_file("artifacts/tokenizer.json")
dataset = build_token_dataset(
    files,
    tokenizer,
    "data/processed/train.bin",
    sequence_length=1024,
)
print(f"{len(dataset)} training blocks")
```

`TokenBlockDataset` returns `(input_ids, target_ids)` tensors for causal
next-token prediction. The target sequence is the input sequence shifted by one.

## Project principles

- Implement the Transformer architecture directly in PyTorch.
- Keep local development and CPU testing possible.
- Use cloud GPU compute for substantial training runs.
- Use properly licensed, filtered, and deduplicated code datasets.
- Keep training configuration explicit and reproducible.

## License

Pug is released under the MIT License. See [LICENSE](LICENSE).
