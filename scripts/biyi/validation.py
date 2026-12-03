"""Held-out validation and resumable early stopping for single-GPU PyTorch."""

import dataclasses
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time


@dataclasses.dataclass
class EarlyStoppingState:
    best_loss: float | None = None
    best_step: int | None = None
    reference_loss: float | None = None
    bad_checks: int = 0
    stopped: bool = False
    history: list[dict] = dataclasses.field(default_factory=list)

    def update(self, metrics, step, *, patience, min_delta):
        score = float(metrics["loss"])
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation loss")
        improved = self.best_loss is None or score < self.best_loss
        if improved:
            self.best_loss, self.best_step = score, step
        if self.reference_loss is None or self.reference_loss - score >= min_delta:
            self.reference_loss, self.bad_checks = score, 0
        else:
            self.bad_checks += 1
        self.stopped = self.bad_checks >= patience
        self.history.append({"step": step, **metrics, "bad_checks": self.bad_checks})
        return improved

    def to_dict(self):
        return dataclasses.asdict(self)


def validation_sample_indices(episodes, stride):
    """Restart the starting-frame grid at frame zero in every episode."""
    if type(stride) is not int or stride < 1:
        raise ValueError("Validation frame stride must be a positive integer")
    indices, offset = [], 0
    for episode in episodes:
        length = episode["length"]
        if type(length) is not int or length < 1:
            raise ValueError("Validation episode lengths must be positive integers")
        indices.extend(range(offset, offset + length, stride))
        offset += length
    return indices


def validation_identity(config, train_root):
    root = Path(config.validation_data_root).resolve()
    train_root = Path(train_root).resolve()
    if root == train_root:
        raise ValueError("Validation and training roots must differ")
    manifests = [json.loads((p / "split_manifest.json").read_text()) for p in (train_root, root)]
    sources = [{r["source_episode_index"] for r in m["episodes"]} for m in manifests]
    if sources[0] & sources[1]:
        raise ValueError("Training and validation source episodes overlap")
    for manifest, ids in zip(manifests, sources, strict=True):
        if len(ids) != len(manifest["episodes"]):
            raise ValueError("Duplicate source episode in split manifest")
    info = json.loads((root / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    if (
        len(episodes) != info["total_episodes"]
        or len(manifests[1]["episodes"]) != len(episodes)
        or [episode["episode_index"] for episode in episodes] != list(range(len(episodes)))
        or sum(episode["length"] for episode in episodes) != info["total_frames"]
    ):
        raise ValueError("Validation episode metadata is inconsistent")
    if config.validation_expected_episodes is not None and len(episodes) != config.validation_expected_episodes:
        raise ValueError("Validation episode count differs from the declared full split")
    indices = validation_sample_indices(episodes, config.validation_frame_stride)
    names = ("info.json", "episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl")
    return {
        "root": str(root),
        "episodes": len(episodes),
        "total_frames": info["total_frames"],
        "frame_stride": config.validation_frame_stride,
        "samples": len(indices),
        "sampling": "per-episode starting frames 0,stride,2*stride,...; all episodes",
        "metadata_sha256": {name: hashlib.sha256((root / "meta" / name).read_bytes()).hexdigest() for name in names},
        "split_sha256": hashlib.sha256((root / "split_manifest.json").read_bytes()).hexdigest(),
        "steps": list(config.validation_steps or ()),
        "batch_size": config.validation_batch_size,
        "seed": config.validation_seed,
        "patience": config.early_stopping_patience,
        "min_delta": config.early_stopping_min_delta,
        "max_epochs": config.max_epochs,
        "checkpoint_keep": config.validation_checkpoint_keep,
        "metric": "sample-weighted mean flow-matching loss, fixed RNG, model.eval()",
    }


def build_validation_loader(config, train_data):
    from torch.utils.data import Subset

    from openpi.training import data_loader as data

    identity = validation_identity(config, train_data.local_root)
    if train_data.norm_stats is None:
        raise ValueError("Validation must reuse normalization fitted on the training split")
    val_data = dataclasses.replace(train_data, local_root=identity["root"], episode_indices=None)
    dataset = data.create_torch_dataset(val_data, config.model.action_horizon, config.model)
    dataset = data.transform_dataset(dataset, val_data)
    if len(dataset) != identity["total_frames"]:
        raise ValueError("Validation dataset must contain every episode frame")
    if config.validation_frame_stride != 1:
        episodes = [
            json.loads(line) for line in (Path(identity["root"]) / "meta/episodes.jsonl").read_text().splitlines()
        ]
        dataset = Subset(dataset, validation_sample_indices(episodes, config.validation_frame_stride))
    if len(dataset) != identity["samples"]:
        raise ValueError("Validation loader does not match the declared sampling grid")
    loader = data.TorchDataLoader(
        dataset,
        local_batch_size=config.validation_batch_size,
        shuffle=False,
        num_batches=math.ceil(len(dataset) / config.validation_batch_size),
        num_workers=config.num_workers,
        seed=config.validation_seed,
        framework="pytorch",
        drop_last=False,
    )
    return data.DataLoaderImpl(val_data, loader), identity


def validate_schedule(config, steps_per_epoch):
    if config.max_epochs is not None and config.num_train_steps != config.max_epochs * steps_per_epoch:
        raise ValueError("Epoch budget does not match the actual dataloader length")
    steps = tuple(config.validation_steps or ())
    keep = config.validation_checkpoint_keep
    if (
        not steps
        or steps != tuple(sorted(set(steps)))
        or steps[0] < 1
        or steps[-1] != config.num_train_steps
        or config.validation_batch_size < 1
        or type(config.validation_frame_stride) is not int
        or config.validation_frame_stride < 1
        or (keep is not None and (type(keep) is not int or keep < 1 or keep % 2 != 1))
        or config.early_stopping_patience < 1
        or not math.isfinite(config.early_stopping_min_delta)
        or config.early_stopping_min_delta <= 0
    ):
        raise ValueError("Declare positive validation settings and ordered steps including the final step")
    return set(steps)


def evaluate_full_dataset(model, loader, device, *, expected_samples, seed):
    import jax
    import torch

    was_training = model.training
    device = torch.device(device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    )
    started = time.monotonic()
    samples, batches, total = 0, 0, 0.0
    model.eval()
    try:
        with torch.inference_mode(), torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            for raw_observation, raw_actions in loader:
                observation = jax.tree.map(lambda x: x.to(device), raw_observation)
                actions = raw_actions.to(device=device, dtype=torch.float32)
                losses = model(observation, actions)
                if not isinstance(losses, torch.Tensor) or losses.ndim < 1 or losses.shape[0] != len(actions):
                    raise ValueError("Validation requires a loss for each sample")
                means = losses.float().reshape(len(actions), -1).mean(dim=1)
                if not torch.isfinite(means).all():
                    raise ValueError("Nonfinite validation loss")
                total += means.sum().item()
                samples += len(actions)
                batches += 1
                if samples > expected_samples:
                    raise ValueError("Validation loader repeated samples")
                if batches % 250 == 0:
                    logging.info(
                        "Full validation grid: %d/%d samples; loss=%.8f", samples, expected_samples, total / samples
                    )
    finally:
        model.train(was_training)
    if samples != expected_samples:
        raise ValueError(f"Incomplete validation: {samples}/{expected_samples} samples")
    return {"loss": total / samples, "samples": samples, "batches": batches, "seconds": time.monotonic() - started}


def publish_best(run_dir, state):
    run_dir = Path(run_dir)
    checkpoint = run_dir / str(state.best_step)
    if not all((checkpoint / name).is_file() for name in ("model.safetensors", "optimizer.pt", "metadata.pt")):
        raise ValueError("Cannot publish best before a complete checkpoint is saved")
    link = run_dir / "best"
    if link.exists() and not link.is_symlink():
        raise ValueError("Refusing to replace a real best directory")
    temporary = run_dir / ".best.tmp"
    if temporary.is_symlink():
        temporary.unlink()
    temporary.symlink_to(checkpoint.name, target_is_directory=True)
    os.replace(temporary, link)
    record = {"step": state.best_step, "validation_loss": state.best_loss, "checkpoint": str(checkpoint)}
    temporary = run_dir / ".best_checkpoint.json.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temporary, run_dir / "best_checkpoint.json")


def checkpoint_window(steps, best_step, keep):
    """Center on best; fill from the available side at either boundary."""
    steps = sorted(set(steps))
    if type(keep) is not int or keep < 1 or keep % 2 != 1:
        raise ValueError("Checkpoint keep count must be a positive odd integer")
    index = steps.index(best_step)
    start = min(max(index - keep // 2, 0), max(len(steps) - keep, 0))
    return steps[start : start + keep]


def ensure_validation_run_can_resume(run_dir):
    record = Path(run_dir) / "checkpoint_selection.json"
    if record.exists() and json.loads(record.read_text())["finished"]:
        raise ValueError("This validation run has finished; start a new experiment to change its policy")


def retain_validation_checkpoints(run_dir, state, *, keep, final):
    """Keep best's neighbors and, while running, two latest resume candidates."""
    run_dir = Path(run_dir).resolve(strict=True)
    selected = checkpoint_window([item["step"] for item in state.history], state.best_step, keep)
    saved = sorted(int(path.name) for path in run_dir.iterdir() if path.is_dir() and path.name.isdigit())
    retained = set(selected) | (set(saved[-2:]) if not final else set())
    for step in saved:
        path = run_dir / str(step)
        if path.is_symlink() or path.resolve().parent != run_dir:
            raise ValueError("Checkpoint pruning must stay within the experiment directory")
    for step in retained:
        path = run_dir / str(step)
        if not all((path / name).is_file() for name in ("model.safetensors", "optimizer.pt", "metadata.pt")):
            raise ValueError("Cannot prune before all selected checkpoints are complete")
    record = {
        "finished": final,
        "early_stopped": state.stopped,
        "last_step": state.history[-1]["step"],
        "best_step": state.best_step,
        "selected_steps": selected,
        "retained_steps": sorted(retained),
        "validation_state": state.to_dict(),
    }
    temporary = run_dir / ".checkpoint_selection.json.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temporary, run_dir / "checkpoint_selection.json")
    for step in saved:
        if step not in retained:
            shutil.rmtree(run_dir / str(step))
            logging.info("Pruned evaluated checkpoint %d", step)
    return record
