"""Command-line interface for training and using Pug."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader

from pug import ModelConfig, PugModel, PugTokenizer


def _load_model(
    model_config_path: str,
    checkpoint_path: str,
    device: torch.device,
) -> tuple[ModelConfig, PugModel, dict]:
    config = ModelConfig.from_yaml(model_config_path)
    model = PugModel(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain a model state dictionary")
    model.load_state_dict(state_dict)
    model.eval()
    return config, model, checkpoint if isinstance(checkpoint, dict) else {}


def _add_device_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to use: auto, cpu, cuda, or another torch device (default: auto)",
    )


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return device


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pug",
        description="Train and run the Pug code language model.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train Pug")
    train_parser.add_argument(
        "--model-config", default="configs/pug_15m.yaml",
        help="Path to model YAML configuration",
    )
    train_parser.add_argument(
        "--training-config", default="configs/training.yaml",
        help="Path to training YAML configuration",
    )
    train_parser.add_argument("--train-data", required=True, help="Training token file")
    train_parser.add_argument("--validation-data", help="Optional validation token file")
    train_parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Batch size (default: 1 to keep CPU and low-memory runs manageable)",
    )
    train_parser.add_argument("--num-workers", type=int, default=0)
    train_parser.add_argument("--resume", help="Checkpoint to resume from")
    _add_device_argument(train_parser)

    generate_parser = subparsers.add_parser("generate", help="Generate code")
    generate_parser.add_argument("--model-config", default="configs/pug_15m.yaml")
    generate_parser.add_argument("--checkpoint", required=True, help="Model checkpoint")
    generate_parser.add_argument("--tokenizer", required=True, help="Tokenizer JSON file")
    generate_parser.add_argument("--prompt", required=True, help="Prompt text")
    generate_parser.add_argument("--max-new-tokens", type=int, default=128)
    generate_parser.add_argument("--temperature", type=float, default=0.8)
    generate_parser.add_argument("--top-k", type=int, default=40)
    generate_parser.add_argument("--top-p", type=float, default=0.95)
    generate_parser.add_argument("--repetition-penalty", type=float, default=1.0)
    generate_parser.add_argument(
        "--greedy", action="store_true", help="Use greedy decoding instead of sampling"
    )
    generate_parser.add_argument(
        "--keep-special-tokens", action="store_true",
        help="Do not remove special tokens from decoded output",
    )
    _add_device_argument(generate_parser)

    split_parser = subparsers.add_parser("split", help="Split repository roots into train/validation/test sets")
    split_parser.add_argument("--repositories", nargs="+", required=True)
    split_parser.add_argument("--output", default="data/splits.json")
    split_parser.add_argument("--validation-fraction", type=float, default=0.1)
    split_parser.add_argument("--test-fraction", type=float, default=0.1)
    split_parser.add_argument("--seed", type=int, default=42)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a checkpoint on a token dataset")
    evaluate_parser.add_argument("--model-config", default="configs/pug_15m.yaml")
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument("--data", required=True)
    evaluate_parser.add_argument("--batch-size", type=int, default=4)
    evaluate_parser.add_argument("--num-workers", type=int, default=0)
    _add_device_argument(evaluate_parser)

    collect_parser = subparsers.add_parser(
        "collect", help="Collect GitHub repositories with approved licenses"
    )
    collect_parser.add_argument("--repositories", required=True, help="Text file: one owner/repository per line")
    collect_parser.add_argument("--output", default="data/raw")
    collect_parser.add_argument("--max-repository-size-mb", type=int, default=100)
    collect_parser.add_argument(
        "--allowed-licenses", nargs="+",
        default=["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC",
                 "0BSD", "Zlib", "BSL-1.0", "CC0-1.0", "Unlicense"],
    )

    tokenizer_parser = subparsers.add_parser(
        "tokenizer-train", help="Train the byte-level BPE tokenizer"
    )
    tokenizer_sources = tokenizer_parser.add_mutually_exclusive_group(required=True)
    tokenizer_sources.add_argument(
        "--repositories", nargs="+", help="Training repository roots only"
    )
    tokenizer_sources.add_argument(
        "--split-manifest", help="Split manifest; only its train partition is used"
    )
    tokenizer_parser.add_argument("--output", default="artifacts/tokenizer.json")
    tokenizer_parser.add_argument("--vocab-size", type=int, default=16384)
    tokenizer_parser.add_argument("--min-frequency", type=int, default=2)
    tokenizer_parser.add_argument("--max-file-size", type=int, default=1_000_000)
    tokenizer_parser.add_argument("--no-progress", action="store_true")

    prepare_parser = subparsers.add_parser(
        "prepare", help="Build train/validation/test token datasets from a split manifest"
    )
    prepare_parser.add_argument("--split-manifest", default="data/splits.json")
    prepare_parser.add_argument("--tokenizer", required=True, help="Trained tokenizer JSON file")
    prepare_parser.add_argument("--output-dir", default="data/processed")
    prepare_parser.add_argument("--sequence-length", type=int, default=1024)
    prepare_parser.add_argument("--min-characters", type=int, default=1)
    prepare_parser.add_argument("--max-file-size", type=int, default=1_000_000)

    info_parser = subparsers.add_parser("info", help="Show model and checkpoint information")
    info_parser.add_argument("--model-config", default="configs/pug_15m.yaml")
    info_parser.add_argument("--checkpoint", help="Optional checkpoint to inspect")
    _add_device_argument(info_parser)

    return parser


def _train(args: argparse.Namespace) -> int:
    from pug.data import TokenBlockDataset
    from pug.trainer import Trainer
    from pug.training_config import TrainingConfig

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")
    if args.num_workers < 0:
        raise ValueError("--num-workers must not be negative")

    config = ModelConfig.from_yaml(args.model_config)
    training_config = TrainingConfig.from_yaml(args.training_config)
    train_dataset = TokenBlockDataset(
        args.train_data, sequence_length=config.max_seq_len
    )
    if len(train_dataset) == 0:
        raise ValueError("Training dataset contains no complete sequence blocks")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.device in {"auto", "cuda"} and torch.cuda.is_available(),
    )

    validation_loader = None
    if args.validation_data:
        validation_dataset = TokenBlockDataset(
            args.validation_data, sequence_length=config.max_seq_len
        )
        if len(validation_dataset) == 0:
            raise ValueError("Validation dataset contains no complete sequence blocks")
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.device in {"auto", "cuda"} and torch.cuda.is_available(),
        )

    trainer = Trainer(
        PugModel(config),
        train_loader,
        training_config,
        validation_dataloader=validation_loader,
        device=_resolve_device(args.device),
    )
    if args.resume:
        trainer.load_checkpoint(args.resume)

    print(f"Training {config.name} on {trainer.device}")
    print(f"Parameters: {config.num_parameters:,}")
    for metrics in trainer.train():
        fields = [f"epoch {int(metrics['epoch'])}", f"train loss {metrics['train_loss']:.4f}"]
        if "validation_loss" in metrics:
            fields.append(f"validation loss {metrics['validation_loss']:.4f}")
        print(" | ".join(fields))
    print(f"Training complete. Checkpoints: {training_config.checkpoint_dir}")
    return 0


def _generate(args: argparse.Namespace) -> int:
    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens must not be negative")
    device = _resolve_device(args.device)
    config, model, _ = _load_model(args.model_config, args.checkpoint, device)
    tokenizer = PugTokenizer.from_file(args.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({tokenizer.vocab_size}) does not match "
            f"model vocabulary ({config.vocab_size})"
        )

    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise ValueError("Prompt produced no tokens")
    prompt_ids = prompt_ids[-config.max_seq_len :]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    generation_options = {
        "max_new_tokens": args.max_new_tokens,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if not args.greedy:
        generation_options.update(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )

    output_ids = model.generate(input_ids, **generation_options)
    generated_ids = output_ids[0, input_ids.shape[1] :].tolist()
    print(
        tokenizer.decode(
            generated_ids,
            skip_special_tokens=not args.keep_special_tokens,
        ),
        end="",
    )
    return 0


def _split(args: argparse.Namespace) -> int:
    from pug.splitting import split_repositories

    result = split_repositories(
        args.repositories,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    result.save(args.output)
    print(f"Train: {len(result.train)} repositories")
    print(f"Validation: {len(result.validation)} repositories")
    print(f"Test: {len(result.test)} repositories")
    print(f"Manifest: {args.output}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from pug.data import TokenBlockDataset
    from pug.evaluation import evaluate_model

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")
    if args.num_workers < 0:
        raise ValueError("--num-workers must not be negative")
    device = _resolve_device(args.device)
    config, model, _ = _load_model(args.model_config, args.checkpoint, device)
    dataset = TokenBlockDataset(args.data, sequence_length=config.max_seq_len)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    metrics = evaluate_model(model, loader, device=device)
    print(f"Loss: {metrics['loss']:.6f}")
    print(f"Perplexity: {metrics['perplexity']:.4f}")
    print(f"Tokens: {metrics['tokens']:,}")
    return 0


def _collect(args: argparse.Namespace) -> int:
    import os
    from pug.corpus import collect_repositories

    if args.max_repository_size_mb <= 0:
        raise ValueError("--max-repository-size-mb must be greater than zero")
    repository_file = Path(args.repositories)
    repositories = [
        line.strip() for line in repository_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not repositories:
        raise ValueError("Repository list is empty")
    results = collect_repositories(
        repositories, args.output, allowed_licenses=args.allowed_licenses,
        max_repository_size_kb=args.max_repository_size_mb * 1024,
        token=os.environ.get("GITHUB_TOKEN"),
    )
    for result in results:
        license_label = result.license or "no license"
        message = f" — {result.message}" if result.message else ""
        print(f"{result.status:>8}  {result.repository} [{license_label}]{message}")
    print(f"Manifest: {Path(args.output) / 'collection-manifest.json'}")
    return 1 if any(result.status == "error" for result in results) else 0


def _tokenizer_training_repositories(args: argparse.Namespace) -> list[str]:
    """Resolve tokenizer inputs, restricting split-manifest mode to train roots."""
    if args.split_manifest:
        import json

        manifest_path = Path(args.split_manifest)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Could not read split manifest {manifest_path}: {error}"
            ) from error
        if not isinstance(manifest, dict) or set(manifest) != {
            "train", "validation", "test"
        }:
            raise ValueError(
                "Split manifest must contain exactly train, validation, and test"
            )
        repositories = manifest["train"]
        if (
            not isinstance(repositories, list)
            or any(not isinstance(root, str) or not root for root in repositories)
        ):
            raise ValueError("Split manifest train partition must be a list of paths")
        if not repositories:
            raise ValueError("Split manifest train partition is empty")
        return repositories

    repositories = args.repositories
    if not repositories:
        raise ValueError("At least one training repository is required")
    return repositories


def _train_tokenizer(args: argparse.Namespace) -> int:
    from pug.data import iter_code_files, iter_code_texts, iter_unique_code_files

    if args.max_file_size <= 0:
        raise ValueError("--max-file-size must be greater than zero")
    repositories = _tokenizer_training_repositories(args)
    paths = iter_unique_code_files(iter_code_files(
        repositories, max_file_size=args.max_file_size
    ))
    texts = iter_code_texts(paths, max_file_size=args.max_file_size)
    tokenizer = PugTokenizer.train_from_iterator(
        texts, vocab_size=args.vocab_size, min_frequency=args.min_frequency,
        show_progress=not args.no_progress,
    )
    tokenizer.save(args.output)
    print(f"Saved tokenizer: {args.output}")
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    from pug.data import prepare_token_datasets

    if args.sequence_length <= 0:
        raise ValueError("--sequence-length must be greater than zero")
    if args.min_characters < 0:
        raise ValueError("--min-characters must not be negative")
    if args.max_file_size <= 0:
        raise ValueError("--max-file-size must be greater than zero")
    tokenizer = PugTokenizer.from_file(args.tokenizer)
    summary = prepare_token_datasets(
        args.split_manifest,
        tokenizer,
        args.output_dir,
        sequence_length=args.sequence_length,
        min_characters=args.min_characters,
        max_file_size=args.max_file_size,
    )
    for partition, metrics in summary.items():
        print(
            f"{partition:>10}: {metrics['repositories']} repositories, "
            f"{metrics['files']} unique files, {metrics['tokens']:,} tokens, "
            f"{metrics['blocks']:,} blocks"
        )
    print(f"Datasets: {args.output_dir}")
    return 0


def _info(args: argparse.Namespace) -> int:
    config = ModelConfig.from_yaml(args.model_config)
    print(f"Model: {config.name}")
    print(f"Parameters: {config.num_parameters:,}")
    print(f"Vocabulary: {config.vocab_size:,}")
    print(f"Context length: {config.max_seq_len:,}")
    print(f"Layers / heads: {config.num_layers} / {config.num_heads}")
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            print(f"Checkpoint: {args.checkpoint}")
            if "epoch" in checkpoint:
                print(f"Epoch: {checkpoint['epoch']}")
            if "global_step" in checkpoint:
                print(f"Training steps: {checkpoint['global_step']}")
            if "best_validation_loss" in checkpoint:
                loss = checkpoint["best_validation_loss"]
                print(f"Best validation loss: {loss:.6f}")
        else:
            print(f"Checkpoint: {args.checkpoint} (model weights only)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            return _train(args)
        if args.command == "generate":
            return _generate(args)
        if args.command == "split":
            return _split(args)
        if args.command == "evaluate":
            return _evaluate(args)
        if args.command == "collect":
            return _collect(args)
        if args.command == "tokenizer-train":
            return _train_tokenizer(args)
        if args.command == "prepare":
            return _prepare(args)
        if args.command == "info":
            return _info(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"pug: error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
