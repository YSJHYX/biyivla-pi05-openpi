"""Episode sampling, online checkpoint retention and the early-stop smoke."""

import dataclasses
import json

import numpy as np
import pytest

from openpi.training import config as training_config
from openpi.training import data_loader
from scripts.biyi import validation
from scripts.biyi.early_stopping_smoke import run_smoke


@pytest.mark.parametrize(("batch_size", "expected_batch_sizes"), [(3, [3, 1]), (16, [4])])
def test_episode_stride_and_tail_flow_through_actual_loader(monkeypatch, tmp_path, batch_size, expected_batch_sizes):
    train = tmp_path / "train"
    val = tmp_path / "val"
    train.mkdir()
    (val / "meta").mkdir(parents=True)
    (train / "split_manifest.json").write_text(json.dumps({"episodes": [{"source_episode_index": 100}]}))
    (val / "split_manifest.json").write_text(
        json.dumps({"episodes": [{"source_episode_index": 200}, {"source_episode_index": 201}]})
    )
    episodes = [{"episode_index": 0, "length": 18}, {"episode_index": 1, "length": 19}]
    (val / "meta/info.json").write_text(json.dumps({"total_episodes": 2, "total_frames": 37}))
    (val / "meta/episodes.jsonl").write_text("\n".join(map(json.dumps, episodes)) + "\n")
    for name in ("tasks.jsonl", "episodes_stats.jsonl"):
        (val / "meta" / name).write_text("{}\n")

    class NumericDataset:
        def __len__(self):
            return 37

        def __getitem__(self, index):
            return {"index": np.int64(index)}

    config = dataclasses.replace(
        training_config.get_config("debug"),
        validation_data_root=str(val),
        validation_frame_stride=16,
        validation_batch_size=batch_size,
        validation_expected_episodes=2,
        num_workers=0,
    )
    # Verify the builder reuses the exact train stats object, without fitting val.
    train_stats = {"state": object()}
    train_data = training_config.DataConfig(local_root=str(train), norm_stats=train_stats)
    captured = []

    def dataset_factory(val_data, *args):
        captured.append(val_data)
        return NumericDataset()

    monkeypatch.setattr(data_loader, "create_torch_dataset", dataset_factory)
    monkeypatch.setattr(data_loader, "transform_dataset", lambda dataset, config: dataset)
    loader, identity = validation.build_validation_loader(config, train_data)
    batches = list(loader._data_loader)  # noqa: SLF001 -- inspect selected indices before observation conversion
    assert [int(x) for batch in batches for x in batch["index"]] == [0, 16, 18, 34]
    assert [len(batch["index"]) for batch in batches] == expected_batch_sizes
    assert len(loader) == len(expected_batch_sizes)
    assert identity["total_frames"] == 37
    assert identity["samples"] == 4
    assert identity["episodes"] == 2
    assert captured[0].norm_stats is train_stats
    assert captured[0].episode_indices is None
    with pytest.raises(ValueError, match="reuse normalization"):
        validation.build_validation_loader(config, dataclasses.replace(train_data, norm_stats=None))
    (train / "split_manifest.json").write_text(json.dumps({"episodes": [{"source_episode_index": 200}]}))
    with pytest.raises(ValueError, match="overlap"):
        validation.validation_identity(config, train)


def complete_checkpoint(root, step):
    path = root / str(step)
    path.mkdir()
    for name in ("model.safetensors", "optimizer.pt", "metadata.pt"):
        (path / name).write_bytes(b"retention fixture; not a model")


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([7, 6, 1, 4, 5, 6], [2, 3, 4]), ([1, 2, 3, 4, 5, 6], [1, 2, 3]), ([1, 2, 3, 4, 5, 0.1], [4, 5, 6])],
)
def test_online_pruning_keeps_neighbors_of_a_later_best(tmp_path, scores, expected):
    state = validation.EarlyStoppingState()
    for step, score in enumerate(scores, 1):
        complete_checkpoint(tmp_path, step)
        if state.update({"loss": score}, step, patience=100, min_delta=1e-4):
            validation.publish_best(tmp_path, state)
        record = validation.retain_validation_checkpoints(tmp_path, state, keep=3, final=step == len(scores))
        assert len(record["retained_steps"]) <= 5
        if step < len(scores):
            assert step in record["retained_steps"]
            if step > 1:
                assert step - 1 in record["retained_steps"]
            validation.ensure_validation_run_can_resume(tmp_path)
    assert record["selected_steps"] == record["retained_steps"] == expected
    assert sorted(int(path.name) for path in tmp_path.iterdir() if path.name.isdigit()) == expected
    assert (tmp_path / "best").resolve() == tmp_path / str(state.best_step)
    with pytest.raises(ValueError, match="has finished"):
        validation.ensure_validation_run_can_resume(tmp_path)


def test_pruning_rejects_a_checkpoint_symlink_outside_the_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (run / "1").symlink_to(outside, target_is_directory=True)
    state = validation.EarlyStoppingState()
    state.update({"loss": 1.0}, 1, patience=4, min_delta=1e-4)
    with pytest.raises(ValueError, match="within the experiment"):
        validation.retain_validation_checkpoints(run, state, keep=3, final=True)
    assert (outside / "keep.txt").read_text() == "keep"


@pytest.mark.parametrize("patience", [3, 4])
def test_production_training_loop_smoke_uses_configured_patience_and_retains_three(tmp_path, patience):
    report = run_smoke("cpu", tmp_path, patience=patience)
    assert report["passed"]
    assert report["patience"] == patience
    assert report["stopped_step"] == patience + 1
    assert report["best_step"] == 1
    assert report["retained_steps"] == [1, 2, 3]
    assert report["finished_resume_rejected"]
