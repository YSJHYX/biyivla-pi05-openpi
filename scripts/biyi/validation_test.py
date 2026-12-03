import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi.training.data_loader import TorchDataLoader
from scripts.biyi.validation import EarlyStoppingState
from scripts.biyi.validation import evaluate_full_dataset
from scripts.biyi.validation import publish_best
from scripts.biyi.validation import validate_schedule


class IndexDataset:
    def __len__(self):
        return 50

    def __getitem__(self, index):
        return {"index": np.asarray(index)}


def test_single_gpu_repeats_and_reshuffles_across_epochs():
    def passes():
        loader = TorchDataLoader(IndexDataset(), 8, shuffle=True, seed=42, framework="pytorch")
        iterator = iter(loader)
        return [[int(i) for _ in range(len(loader)) for i in next(iterator)["index"]] for _ in range(3)]

    epochs = passes()
    assert all(len(epoch) == len(set(epoch)) == 48 for epoch in epochs)
    assert all(set(epoch) <= set(range(50)) for epoch in epochs)
    assert len({tuple(epoch) for epoch in epochs}) == 3
    assert set(epochs[0]) & set(epochs[1])
    assert epochs == passes()


class ValidationModel(torch.nn.Module):
    def __init__(self, *, stochastic=False):
        super().__init__()
        self.stochastic = stochastic

    def forward(self, observation, actions):
        assert not self.training
        noise = torch.rand_like(actions)
        return observation.reshape(-1, 1).float() + noise * int(self.stochastic)


def test_full_validation_keeps_all_77816_samples_and_partial_final_batch():
    count = 77816
    dataset = torch.utils.data.TensorDataset(torch.arange(count), torch.zeros(count, 1))
    loader = torch.utils.data.DataLoader(dataset, batch_size=16, drop_last=False)
    metrics = evaluate_full_dataset(ValidationModel(), loader, "cpu", expected_samples=count, seed=42)
    assert metrics["samples"] == count
    assert metrics["batches"] == 4864
    assert metrics["loss"] == (count - 1) / 2


def test_validation_is_repeatable_and_preserves_training_rng_and_mode():
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.arange(10), torch.zeros(10, 1)), batch_size=4
    )
    model = ValidationModel(stochastic=True)
    model.train()
    before = torch.get_rng_state().clone()
    one = evaluate_full_dataset(model, loader, "cpu", expected_samples=10, seed=123)
    assert model.training
    assert torch.equal(before, torch.get_rng_state())
    two = evaluate_full_dataset(model, loader, "cpu", expected_samples=10, seed=123)
    assert one["loss"] == two["loss"]


def test_incomplete_validation_is_rejected():
    loader = [(torch.arange(4), torch.zeros(4, 1))]
    with pytest.raises(ValueError, match="Incomplete validation"):
        evaluate_full_dataset(ValidationModel(), loader, "cpu", expected_samples=5, seed=42)


def test_early_stopping_retains_true_minimum_and_resumes_patience():
    state = EarlyStoppingState()
    assert state.update({"loss": 1.0}, 1, patience=3, min_delta=0.01)
    state.update({"loss": 1.1}, 2, patience=3, min_delta=0.01)
    state = EarlyStoppingState(**json.loads(json.dumps(state.to_dict())))
    assert state.update({"loss": 0.999}, 3, patience=3, min_delta=0.01)
    assert not state.stopped
    state.update({"loss": 1.2}, 4, patience=3, min_delta=0.01)
    assert state.stopped
    assert state.best_step == 3
    assert state.best_loss == 0.999


def test_five_epoch_schedule():
    steps = tuple(step for e in range(5) for step in (e * 24971 + 12486, (e + 1) * 24971))
    config = SimpleNamespace(
        max_epochs=5,
        num_train_steps=124855,
        validation_steps=steps,
        validation_batch_size=16,
        validation_frame_stride=1,
        validation_checkpoint_keep=None,
        early_stopping_patience=3,
        early_stopping_min_delta=1e-4,
    )
    assert len(validate_schedule(config, 24971)) == 10
    config.num_train_steps = 30000
    with pytest.raises(ValueError, match="Epoch budget"):
        validate_schedule(config, 24971)


def test_checkpoint_round_trip_preserves_early_stopping_and_best(tmp_path, monkeypatch):
    from openpi.training.config import DataConfig
    from openpi.training.config import get_config
    from scripts import train_pytorch

    monkeypatch.delenv("BIYI_CHECKPOINT_IO", raising=False)
    monkeypatch.setattr(train_pytorch, "log_memory_usage", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = dataclasses.replace(
        get_config("debug"),
        exp_name="roundtrip",
        checkpoint_base_dir=str(tmp_path),
        num_train_steps=2,
        save_interval=1,
        wandb_enabled=False,
    )
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    state = EarlyStoppingState()
    state.update({"loss": 0.25}, 1, patience=3, min_delta=1e-4)
    config.checkpoint_dir.mkdir(parents=True)
    train_pytorch.save_checkpoint(
        model,
        optimizer,
        1,
        config,
        is_main=True,
        data_config=DataConfig(),
        validation_state=state.to_dict(),
        force=True,
    )
    publish_best(config.checkpoint_dir, state)
    restored = torch.nn.Linear(2, 2)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    payload = {}
    step = train_pytorch.load_checkpoint(
        restored, restored_optimizer, config.checkpoint_dir, torch.device("cpu"), validation_state=payload
    )
    assert step == 1
    assert payload == state.to_dict()
    assert (config.checkpoint_dir / "best").resolve() == config.checkpoint_dir / "1"
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters(), strict=True))


def test_eval_forward_disables_training_augmentation(monkeypatch):
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    model = PI0Pytorch.__new__(PI0Pytorch)
    torch.nn.Module.__init__(model)
    seen = []

    def preprocess(observation, *, train):
        seen.append(train)
        raise StopIteration

    monkeypatch.setattr(model, "_preprocess_observation", preprocess)
    for train in (True, False):
        model.train(train)
        with pytest.raises(StopIteration):
            model(None, None)
    assert seen == [True, False]


def test_actual_training_loop_stops_and_publishes_best(tmp_path, monkeypatch):
    from openpi.training import optimizer as schedules
    from openpi.training.config import DataConfig
    from openpi.training.config import get_config
    from scripts import train_pytorch
    from scripts.biyi import validation

    class TinyModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, observation, actions):
            return (self.weight * observation["x"] - actions).square()

    class RepeatingLoader:
        def __len__(self):
            return 2

        def __iter__(self):
            while True:
                yield {"x": torch.ones(2, 1)}, torch.zeros(2, 1)

    scores = iter((1.0, 1.1, 1.2, 1.3))
    monkeypatch.delenv("BIYI_MEMORY_SMOKE", raising=False)
    monkeypatch.delenv("BIYI_CHECKPOINT_IO", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_pytorch, "setup_ddp", lambda: (False, 0, torch.device("cpu")))
    monkeypatch.setattr(train_pytorch, "log_memory_usage", lambda *args: None)
    monkeypatch.setattr(train_pytorch, "build_datasets", lambda config: (RepeatingLoader(), DataConfig()))
    monkeypatch.setattr(train_pytorch.openpi.models_pytorch.pi0_pytorch, "PI0Pytorch", TinyModel)
    monkeypatch.setattr(validation, "build_validation_loader", lambda *args: ([], {"samples": 10, "episodes": 100}))
    monkeypatch.setattr(
        validation, "evaluate_full_dataset", lambda *args, **kwargs: {"loss": next(scores), "samples": 10}
    )
    config = dataclasses.replace(
        get_config("debug"),
        exp_name="earlystop",
        checkpoint_base_dir=str(tmp_path),
        num_train_steps=10,
        max_epochs=5,
        validation_data_root=str(tmp_path / "val"),
        validation_steps=(2, 4, 6, 8, 10),
        batch_size=2,
        num_workers=0,
        pytorch_weight_path=None,
        wandb_enabled=False,
        log_interval=1,
        lr_schedule=schedules.CosineDecaySchedule(warmup_steps=1, decay_steps=10),
    )
    train_pytorch.train_loop(config)
    assert train_pytorch.get_latest_checkpoint_step(config.checkpoint_dir) == 8
    best = json.loads((config.checkpoint_dir / "best_checkpoint.json").read_text())
    assert best["step"] == 2
    metadata = torch.load(config.checkpoint_dir / "8/metadata.pt", weights_only=False)
    assert metadata["validation_state"]["stopped"]
    assert metadata["validation_state"]["bad_checks"] == 3
    assert len(metadata["validation_state"]["history"]) == 4
