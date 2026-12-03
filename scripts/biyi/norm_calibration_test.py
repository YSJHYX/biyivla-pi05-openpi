"""Reversible real-transform calibration and complete checkpoint asset lifecycle."""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from openpi import transforms
from openpi.shared import norm_calibration as calibration
from openpi.shared import normalization_assets as assets
from openpi.shared import normalize
from scripts.biyi import checkpoint_store as store
from scripts.biyi import checkpoint_store_test as lifecycle_fixture
from scripts.biyi import training_runtime as runtime
from scripts.biyi.compute_stage1_parquet_norm_stats import numeric_batches


def inputs():
    # Distinct state/actions, a true constant, a degenerate nonzero quantile,
    # asymmetric tails, and a normal unchanged channel.
    low, high = np.full(17, -1.0), np.full(17, 1.0)
    low[[9, 12, 13, 14, 16]] = [-0.67478, 0, 0, 0, 0]
    high[[9, 12, 13, 14, 16]] = [0, 2.18, 1.569, 2.60159, 1.57]
    low[4] = high[4] = 0.75
    data = np.stack([low, np.zeros(17), high]).astype(np.float32)
    data[:, 4] = 0.75
    qlo, qhi = np.full(17, -1.0), np.full(17, 1.0)
    qlo[9] = qhi[9] = -0.000134956
    qlo[4] = qhi[4] = 0.75
    qlo[[13, 14, 16]] = 0
    qhi[[13, 14, 16]] = [0.002824, 0, 0.027318]
    raw = {
        k: normalize.NormStats(mean=np.zeros(17), std=np.ones(17), q01=qlo.copy(), q99=qhi.copy())
        for k in ("state", "actions")
    }
    extrema = calibration.Extrema()
    extrema.update("actions", data)
    extrema.update("state", data * 0.5)
    return raw, extrema, data


def asset_fixture(path):
    raw, extrema, _ = inputs()
    extrema.counts["actions"] *= 50
    return calibration.write(path, raw, extrema, None, {"source_commit": "a" * 40, "action_horizon": 50})


def test_full_trajectory_extremes_roundtrip_and_padding():
    raw, extrema, data = inputs()
    effective, report, _ = calibration.calibrate(raw, extrema)
    rng = np.random.default_rng(42)
    samples = np.concatenate([data, rng.uniform(data.min(0), data.max(0), (100, 17)).astype(np.float32)])
    for key, x in [("actions", samples), ("state", samples * 0.5)]:
        selected = {key: effective[key]}
        normalized = transforms.Normalize(selected, use_quantiles=True)({key: x})[key]
        restored = transforms.Unnormalize(selected, use_quantiles=True)({key: normalized})[key]
        np.testing.assert_allclose(restored, x, atol=5e-7, rtol=1e-6)
        assert np.max(np.abs(normalized)) <= 3
        assert effective[key].q01[0] == raw[key].q01[0]
        assert effective[key].q99[0] == raw[key].q99[0]
        np.testing.assert_array_equal(effective[key].mean, raw[key].mean)
        assert report[key][9]["calibrated"]
    assert effective["state"].q01[9] != effective["actions"].q01[9]
    data_dict = {"state": data[0], "actions": data}
    z = transforms.Normalize(effective, use_quantiles=True)(data_dict)
    padded = transforms.PadStatesAndActions(32)(z)
    assert padded["actions"].shape == (3, 32)
    assert not padded["actions"][:, 17:].any()
    out = transforms.Unnormalize(effective, use_quantiles=True)(padded)
    np.testing.assert_allclose(out["actions"][:, :17], data, atol=5e-7, rtol=1e-6)
    again, _, _ = calibration.calibrate(raw, extrema)
    np.testing.assert_array_equal(again["actions"].q01, effective["actions"].q01)


@pytest.mark.parametrize(
    "config",
    [
        {"min_span": 0},
        {"min_span": -1},
        {"min_span": float("nan")},
        {"min_span": True},
        {"min_span": [1] * 16},
        {"min_span": {"state": 0.2}},
        {"max_raw_normalized_abs": 0.9},
        {"max_raw_normalized_abs": float("inf")},
        {"unknown": 1},
    ],
)
def test_invalid_parameters(config):
    with pytest.raises(ValueError, match=".+"):
        calibration.settings(config)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_vectors_rejected(value):
    x = np.zeros((2, 17))
    x[0, 0] = value
    with pytest.raises(ValueError, match=".+"):
        calibration.Extrema().update("actions", x)


def test_reversed_quantiles_and_wrong_schema_rejected():
    raw, extrema, _ = inputs()
    raw["actions"].q99[0] = -2
    with pytest.raises(ValueError, match="Reversed"):
        calibration.calibrate(raw, extrema)
    with pytest.raises(ValueError, match="physical"):
        calibration.Extrema().update("actions", np.zeros((50, 32)))


def test_asset_marker_roundtrip_and_fail_closed(tmp_path):
    path = tmp_path / "assets"
    marker = asset_fixture(path)
    loaded = normalize.load(path)
    target = tmp_path / "checkpoint/assets/biyi_stage1"
    normalize.save(target, loaded)  # Actual checkpoint serializer discards extension fields.
    assets.copy(path, target, expected_policy=assets.POLICY)
    assert assets.digest(path / "norm_stats.json") == assets.digest(target / "norm_stats.json")
    assert assets.validate(target) == marker
    with pytest.raises(FileExistsError):
        asset_fixture(path)
    (target / "raw_norm_stats.json").unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        normalize.load(target)
    data = json.loads((path / "norm_stats.json").read_text())
    data.pop(assets.MARKER)
    (path / "norm_stats.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="marker"):
        normalize.load(path)


def test_legacy_defaults_and_explicit_policy(tmp_path, monkeypatch):
    monkeypatch.delenv("BIYI_NORM_CALIBRATION", raising=False)
    monkeypatch.delenv("BIYI_NORM_CALIBRATION_CONFIG", raising=False)
    assert calibration.requested() is None
    raw, _, _ = inputs()
    normalize.save(tmp_path, raw)
    assert assets.validate(tmp_path) is None
    with pytest.raises(ValueError, match="marker"):
        assets.validate(tmp_path, expected_policy=assets.POLICY)
    monkeypatch.setenv("BIYI_NORM_CALIBRATION", "typo")
    with pytest.raises(ValueError, match=".+"):
        calibration.requested()


def test_resume_cannot_inject_new_coordinates(tmp_path):
    legacy, calibrated = tmp_path / "legacy", tmp_path / "calibrated"
    raw, _, _ = inputs()
    normalize.save(legacy, raw)
    asset_fixture(calibrated)
    with pytest.raises(ValueError, match="new experiment"):
        assets.check_resume(legacy, calibrated)
    with pytest.raises(ValueError, match="new experiment"):
        assets.check_resume(calibrated, legacy)
    assets.check_resume(calibrated, calibrated, expected_policy=assets.POLICY)


def test_actual_cpu_checkpoint_save_carries_calibration(tmp_path, monkeypatch):
    import torch

    from scripts import train_pytorch

    base = tmp_path / "assets"
    source = base / "biyi_stage1"
    marker = asset_fixture(source)

    @dataclasses.dataclass
    class SaveConfig:
        checkpoint_dir: Path
        assets_dirs: Path
        num_train_steps: int = 2
        save_interval: int = 2
        wandb_enabled: bool = False

    monkeypatch.delenv("BIYI_CHECKPOINT_IO", raising=False)
    config = SaveConfig(tmp_path / "run", base)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    data = SimpleNamespace(
        norm_stats=normalize.load(source), asset_id="biyi_stage1", normalization_policy=assets.POLICY
    )
    train_pytorch.save_checkpoint(model, optimizer, 2, config, is_main=True, data_config=data)
    checkpoint_assets = config.checkpoint_dir / "2/assets/biyi_stage1"
    assert assets.validate(checkpoint_assets) == marker
    assert assets.digest(checkpoint_assets / "norm_stats.json") == assets.digest(source / "norm_stats.json")


def test_policy_validates_calibration_before_loading_weights(tmp_path, monkeypatch):
    from openpi.policies import policy_config

    path = tmp_path / "assets/biyi_stage1"
    asset_fixture(path)
    (tmp_path / "model.safetensors").write_bytes(b"not loaded by this control-plane test")
    loads = []
    model = SimpleNamespace(paligemma_with_expert=SimpleNamespace(to_bfloat16_for_selected_params=lambda *_: None))

    def load(*args):
        loads.append(True)
        return model

    data = SimpleNamespace(
        asset_id="biyi_stage1",
        use_quantile_norm=True,
        data_transforms=transforms.Group(),
        model_transforms=transforms.Group(),
    )
    config = SimpleNamespace(
        model=SimpleNamespace(load_pytorch=load),
        policy_metadata={},
        assets_dirs=tmp_path,
        data=SimpleNamespace(
            assets=SimpleNamespace(asset_id="biyi_stage1"),
            repo_id="local/test",
            base_config=SimpleNamespace(normalization_policy=assets.POLICY),
            create=lambda *_: data,
        ),
    )
    monkeypatch.setattr(policy_config.download, "maybe_download", lambda *_: tmp_path)
    monkeypatch.setattr(policy_config._policy, "Policy", lambda model, **kwargs: kwargs)  # noqa: SLF001
    raw, _, _ = inputs()
    with pytest.raises(ValueError, match="override"):
        policy_config.create_trained_policy(config, tmp_path, norm_stats=raw, pytorch_device="cpu")
    assert not loads
    policy = policy_config.create_trained_policy(config, tmp_path, pytorch_device="cpu")
    assert len(loads) == 1
    assert any(isinstance(t, transforms.Unnormalize) for t in policy["output_transforms"])
    (path / "normalization_calibration.json").unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        policy_config.create_trained_policy(config, tmp_path, pytorch_device="cpu")
    assert len(loads) == 1


def test_numeric_windows_and_individual_loader_samples_share_calibration():
    _, _, data = inputs()
    # Include a complete batch crossing an episode and the incomplete tail.
    episodes = [(data[:2] * 0.5, data[:2]), (data[2:] * 0.5, data[2:])]
    outputs = []
    batches = list(numeric_batches(episodes, 2))
    # Independent samples assembled with the actual LeRobot query function.
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    import torch

    loader = object.__new__(LeRobotDataset)
    loader.episode_data_index = {"from": torch.tensor([0, 2]), "to": torch.tensor([2, 3])}
    loader.delta_indices = {"action": list(range(50))}
    samples = []
    for i in range(3):
        indices, _ = loader._get_query_indices(i, int(i >= 2))  # noqa: SLF001 -- actual loader boundary contract
        samples.append({"state": data[i] * 0.5, "actions": data[indices["action"]]})
    loader_batches = [{k: np.stack([s[k] for s in samples[:2]]) for k in samples[0]}, samples[2]]
    for route in [batches, loader_batches]:
        ext = calibration.Extrema()
        running = {k: normalize.RunningStats() for k in ("state", "actions")}
        for batch in route:
            for key, accumulator in running.items():
                accumulator.update(batch[key])
                ext.update(key, batch[key])
        assert ext.counts == {"state": 3, "actions": 150}
        result, _, _ = calibration.calibrate({k: v.get_statistics() for k, v in running.items()}, ext)
        outputs.append(result)
    for key in outputs[0]:
        np.testing.assert_array_equal(outputs[0][key].q01, outputs[1][key].q01)
        np.testing.assert_array_equal(outputs[0][key].q99, outputs[1][key].q99)


def test_calibrated_pack_backup_restore_and_tamper(tmp_path, monkeypatch):
    fixture = lifecycle_fixture.LifecycleTest()
    fixture.setUp()
    try:
        source = tmp_path / "source"
        marker = asset_fixture(source)
        normdir = fixture.ckpt / Path(store.NORM).parent
        # Replace only this synthetic fixture's incompatible legacy statistics.
        (normdir / "norm_stats.json").unlink()
        assets.copy(source, normdir)
        fixture.record[assets.MARKER] = marker
        fixture.record["norm_stats_sha256"] = assets.digest(normdir / "norm_stats.json")
        store.write_json(fixture.run / "run_manifest.json", fixture.record)
        provenance = store.read_json(fixture.run / "train_stats_manifest.json")
        provenance.update({assets.MARKER: marker, "norm_stats_sha256": fixture.record["norm_stats_sha256"]})
        store.write_json(fixture.run / "train_stats_manifest.json", provenance)
        fixture.pack(resume=True)
        assert assets.validate(fixture.bundle / Path(store.NORM).parent) == marker
        monkeypatch.setattr(
            runtime,
            "storage_policy",
            lambda *args, **kwargs: {"mode": "backup", "destination": str(tmp_path / "backups")},
        )
        backup = runtime.backup_checkpoint(fixture.run, 1000)
        restored = tmp_path / "restore" / fixture.run.name
        runtime.restore_backup(backup, restored)
        store.inspect_checkpoint(restored, 1000)
        assert assets.digest(restored / "1000" / store.NORM) == fixture.record["norm_stats_sha256"]
        with (
            mock.patch.object(store, "git", side_effect=lambda *a: "a" * 40 if a[0] == "rev-parse" else ""),
            mock.patch.object(store, "dataset_identity", return_value=fixture.record["dataset"]),
        ):
            destination = tmp_path / "bundle-restore"
            store.restore(fixture.bundle, destination)
            assert assets.validate(destination / "assets/pi05_biyi_stage1/biyi_stage1") == marker
        (fixture.bundle / Path(store.NORM).parent / assets.SIDECARS[1]).write_text("{}")
        with pytest.raises(ValueError, match=".+"):
            store.verify_bundle(fixture.bundle)
    finally:
        fixture.doCleanups()
