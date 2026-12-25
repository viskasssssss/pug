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

model_config = ModelConfig.from_yaml("configs/pug_15m.yaml")
model = PugModel(model_config)
input_ids = torch.randint(0, model_config.vocab_size, (1, 32))
logits, loss = model(input_ids, targets=input_ids)
print(logits.shape, loss)
```

The model returns `(logits, loss)`. When targets are omitted, loss is
`None`. Inputs and targets are integer token-ID tensors with shape
`(batch, sequence)`.

## Generation

Generation methods accept a batch of prompt token IDs. The returned tensor from
`generate` includes the prompt followed by generated tokens:

```python
prompt = tokenizer.encode("int main() {").ids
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
```

Use `generate_stream` to receive each newly generated token as a
`(batch, 1)` tensor:

```python
for next_token in model.generate_stream(input_ids, max_new_tokens=128, top_k=40):
    print(tokenizer.decode(next_token[0].tolist()), end="", flush=True)
```

Both methods support temperature, top-k, nucleus (top-p) sampling,
repetition penalty, and optional EOS stopping. The model automatically switches
to evaluation mode during generation and restores its previous training mode
afterward. Generation currently recomputes the full context at every step;
KV caching is a future optimization.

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
