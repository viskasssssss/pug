# Pug

Pug is an experimental, code-focused language model built with PyTorch.

The initial goal is deliberately small: train a compact decoder-only Transformer
that can complete code in C++, Rust, and Python. The first model is a base
completion model, not an instruction-following assistant.

## Planned model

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

The current milestone establishes the project foundation and model
configuration. Tokenization, model implementation, dataset preparation,
training, and inference will be added incrementally.

## Project principles

- Implement the Transformer architecture directly in PyTorch.
- Keep local development and CPU testing possible.
- Use cloud GPU compute for substantial training runs.
- Use properly licensed, filtered, and deduplicated code datasets.
- Keep training configuration explicit and reproducible.

## License

Pug is released under the MIT License. See [LICENSE](LICENSE).
