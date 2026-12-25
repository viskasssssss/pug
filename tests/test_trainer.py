import torch
from torch.utils.data import DataLoader, TensorDataset

from pug import ModelConfig, PugModel
from pug.trainer import Trainer, build_scheduler
from pug.training_config import TrainingConfig


def make_model() -> PugModel:
    return PugModel(
        ModelConfig(
            name="trainer-test",
            vocab_size=32,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            intermediate_size=32,
            max_seq_len=8,
        )
    )


def make_loader() -> DataLoader:
    inputs = torch.randint(0, 32, (4, 8))
    return DataLoader(TensorDataset(inputs, inputs), batch_size=2)


def test_training_config_validation() -> None:
    try:
        TrainingConfig(gradient_accumulation_steps=0)
    except ValueError as error:
        assert "gradient_accumulation_steps" in str(error)
    else:
        raise AssertionError("Expected invalid configuration to fail")


def test_scheduler_warms_up_and_decays() -> None:
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    scheduler = build_scheduler(
        optimizer, warmup_steps=2, total_steps=6, min_lr_ratio=0.1
    )
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(6):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert rates[0] == 0.5
    assert rates[1] == 1.0
    assert rates[-1] == 0.1


def test_trainer_runs_one_epoch_without_tensorboard(tmp_path) -> None:
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        warmup_steps=0,
        checkpoint_dir=str(tmp_path),
        log_dir=None,
    )
    trainer = Trainer(
        make_model(),
        make_loader(),
        config,
        validation_dataloader=make_loader(),
        device="cpu",
    )
    history = trainer.train()
    assert len(history) == 1
    assert history[0]["train_loss"] > 0
    assert history[0]["validation_loss"] > 0
    assert (tmp_path / "latest.pt").exists()
    assert (tmp_path / "best.pt").exists()


def test_checkpoint_restores_model_and_counters(tmp_path) -> None:
    config = TrainingConfig(
        epochs=1, warmup_steps=0, checkpoint_dir=str(tmp_path), log_dir=None
    )
    trainer = Trainer(make_model(), make_loader(), config, device="cpu")
    trainer.global_step = 7
    trainer.epoch = 1
    path = tmp_path / "resume.pt"
    trainer.save_checkpoint(path)

    restored = Trainer(make_model(), make_loader(), config, device="cpu")
    restored.load_checkpoint(path)
    assert restored.global_step == 7
    assert restored.epoch == 1
    for left, right in zip(trainer.model.parameters(), restored.model.parameters()):
        torch.testing.assert_close(left, right)
