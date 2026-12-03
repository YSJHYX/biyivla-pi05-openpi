"""Synthetic early-stop control-flow smoke; independent of pi05 memory sizing."""

import argparse
import contextlib
import dataclasses
import json
import os
from pathlib import Path
import tempfile
from unittest import mock

import torch

from openpi.training import config as training_config
from openpi.training import optimizer as schedules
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
        return 4

    def __iter__(self):
        while True:
            yield {"x": torch.ones(2, 1)}, torch.zeros(2, 1)


def run_smoke(device, work_dir, *, patience=3):
    if type(patience) is not int or patience < 1:
        raise ValueError("Early-stop smoke patience must be a positive integer")
    budget_steps = max(8, ((patience + 5) // 4) * 4)
    expected_stop = patience + 1
    expected_retained = list(range(1, min(3, expected_stop) + 1))
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA early-stopping smoke requires an available GPU")
    # Zero LR creates an exact plateau; the production evaluator computes loss.
    config = dataclasses.replace(
        training_config.get_config("debug"),
        exp_name="early_stopping_fixture",
        overwrite=False,
        checkpoint_base_dir=str(work_dir),
        num_train_steps=budget_steps,
        max_epochs=budget_steps // 4,
        validation_data_root=str(Path(work_dir) / "fixture_val"),
        validation_steps=tuple(range(1, budget_steps + 1)),
        validation_checkpoint_keep=3,
        early_stopping_patience=patience,
        early_stopping_min_delta=1e-4,
        batch_size=2,
        num_workers=0,
        pytorch_weight_path=None,
        wandb_enabled=False,
        log_interval=1,
        lr_schedule=schedules.CosineDecaySchedule(warmup_steps=1, peak_lr=0.0, decay_steps=budget_steps, decay_lr=0.0),
    )
    batches = [({"x": torch.ones(n, 1)}, torch.zeros(n, 1)) for n in (2, 1)]
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.dict(os.environ, {"BIYI_MEMORY_SMOKE": "0", "BIYI_CHECKPOINT_IO": "0"}))
        stack.enter_context(mock.patch.object(train_pytorch, "setup_ddp", return_value=(False, 0, device)))
        stack.enter_context(mock.patch.object(train_pytorch, "log_memory_usage", return_value=None))
        stack.enter_context(
            mock.patch.object(
                train_pytorch, "build_datasets", return_value=(RepeatingLoader(), training_config.DataConfig())
            )
        )
        stack.enter_context(mock.patch.object(train_pytorch.openpi.models_pytorch.pi0_pytorch, "PI0Pytorch", TinyModel))
        stack.enter_context(
            mock.patch.object(
                validation, "build_validation_loader", return_value=(batches, {"samples": 3, "episodes": 2})
            )
        )
        if device.type == "cpu":
            stack.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=False))
        train_pytorch.train_loop(config)
        record = json.loads((config.checkpoint_dir / "checkpoint_selection.json").read_text())
        best = json.loads((config.checkpoint_dir / "best_checkpoint.json").read_text())
        assert record["finished"]
        assert record["early_stopped"]
        assert record["last_step"] == expected_stop < config.num_train_steps
        assert record["validation_state"]["bad_checks"] == patience
        assert len(record["validation_state"]["history"]) == expected_stop
        assert best["step"] == 1
        assert best["validation_loss"] == 1.0
        assert record["selected_steps"] == record["retained_steps"] == expected_retained
        assert (
            sorted(int(p.name) for p in config.checkpoint_dir.iterdir() if p.is_dir() and p.name.isdigit())
            == expected_retained
        )
        assert (config.checkpoint_dir / "best").resolve() == config.checkpoint_dir / "1"
        for step in record["retained_steps"]:
            folder = config.checkpoint_dir / str(step)
            assert all((folder / name).is_file() for name in ("model.safetensors", "optimizer.pt", "metadata.pt"))
        # The stop checkpoint may be pruned; completion status must block resume.
        try:
            train_pytorch.train_loop(dataclasses.replace(config, resume=True))
        except ValueError as error:
            if "has finished" not in str(error):
                raise AssertionError("Unexpected resume failure") from error
        else:
            raise AssertionError("Finished early-stopped run was allowed to resume")
    return {
        "passed": True,
        "kind": "synthetic_early_stopping_control_flow",
        "device": str(device),
        "fixture_model": "one-parameter model; actual train_loop, evaluator and checkpoint I/O",
        "fixture_validation_samples": 3,
        "patience": patience,
        "min_delta": 1e-4,
        "max_steps": budget_steps,
        "stopped_step": record["last_step"],
        "best_step": best["step"],
        "retained_steps": record["retained_steps"],
        "finished_resume_rejected": True,
        "pi05_batch16_memory_test": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patience", type=int, default=int(os.environ.get("BIYI_EARLY_STOP_PATIENCE", "3")))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="earlystop-fixture-", dir=args.report.parent) as work_dir:
        report = run_smoke(args.device, work_dir, patience=args.patience)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(temporary, args.report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
