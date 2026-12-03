"""Exercise the actual shell launch and recipe gate with explicit native warmup."""

import dataclasses
import json
import os
import subprocess
import sys

import pytest

from openpi.training import config as training_config
from scripts.biyi import checkpoint_store as store
from scripts.biyi import preflight_pi05_stage1 as preflight


def shell_plan(tmp_path, *, formal, warmup=None):
    env = {key: value for key, value in os.environ.items() if not key.startswith("BIYI_")}
    env.update(
        {
            "BIYI_PYTHON": sys.executable,
            "BIYI_BASE_CHECKPOINT_DIR": "/persistent/base",
            "BIYI_STORAGE_MODE": "backup",
            "BIYI_BACKUP_ROOT": str(tmp_path / "backup"),
            "BIYI_DATASET_REPO_ID": store.DATASET_REPO,
            "BIYI_DATASET_REVISION": store.recipe(store.RECIPE_117)["dataset_revision"],
            "BIYI_DATASET_LOCAL_ROOT": str(tmp_path / "unresolved_dataset"),
            "BIYI_ASSETS_BASE_DIR": str(tmp_path / "assets"),
            "BIYI_CHECKPOINT_BASE_DIR": str(tmp_path / "checkpoints"),
            "BIYI_EXP_NAME": "pi05_biyi_warmup_test_v1",
            "BIYI_NUM_TRAIN_STEPS": "124855",
            "BIYI_NUM_GPUS": "1",
            "BIYI_BATCH_SIZE": "16",
        }
    )
    if formal:
        env["BIYI_CHECKPOINT_STEPS"] = "124855"
    if warmup is not None:
        env["BIYI_WARMUP_STEPS"] = warmup
    return subprocess.run(
        ["bash", "scripts/biyi/train_pi05_stage1.sh", "train", "--dry-run"],
        cwd=store.REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("formal", [False, True])
@pytest.mark.parametrize(("warmup", "expected"), [(None, "12486"), ("1000", "1000")])
def test_native_override_reaches_both_launch_paths(tmp_path, formal, warmup, expected):
    result = shell_plan(tmp_path, formal=formal, warmup=warmup)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    command = plan["train"]
    assert command[command.index("--lr-schedule.warmup-steps") + 1] == expected
    if formal:
        assert plan["environment"]["BIYI_WARMUP_STEPS"] == expected
        gate = plan["preflight"]
        assert gate[gate.index("--warmup-steps") + 1] == expected
        if warmup is not None:
            assert plan["recipe"]["warmup_steps"] == 1000
            assert plan["environment"]["BIYI_WARMUP_STEPS"] == "1000"
    assert not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize("formal", [False, True])
@pytest.mark.parametrize("value", ["0", "124855", "invalid"])
def test_invalid_warmup_is_rejected_before_training(tmp_path, formal, value):
    result = shell_plan(tmp_path, formal=formal, warmup=value)
    assert result.returncode != 0
    assert not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize(("explicit", "expected", "wrong"), [(None, 12486, 1000), ("1000", 1000, 12486)])
def test_formal_preflight_accepts_declared_warmup_and_rejects_mismatch(monkeypatch, explicit, expected, wrong):
    if explicit is None:
        monkeypatch.delenv("BIYI_WARMUP_STEPS", raising=False)
    else:
        monkeypatch.setenv("BIYI_WARMUP_STEPS", explicit)
    base = training_config.get_config("pi05_biyi_stage1")
    config = dataclasses.replace(
        base,
        num_train_steps=124855,
        model=dataclasses.replace(base.model, dtype="bfloat16"),
        lr_schedule=dataclasses.replace(base.lr_schedule, warmup_steps=expected, decay_steps=124855),
    )
    assert preflight.check_formal_recipe(config)
    config = dataclasses.replace(config, lr_schedule=dataclasses.replace(config.lr_schedule, warmup_steps=wrong))
    assert not preflight.check_formal_recipe(config)
