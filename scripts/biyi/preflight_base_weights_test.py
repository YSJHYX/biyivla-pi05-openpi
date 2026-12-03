"""Baseline selection must preserve actual size and content integrity checks."""

import hashlib

import pytest

from scripts.biyi import preflight_pi05_stage1 as preflight


@pytest.fixture
def baseline(monkeypatch, tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"verified historical baseline")
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(preflight, "BASE_WEIGHTS_SIZE", path.stat().st_size)
    monkeypatch.setattr(preflight, "BASE_WEIGHTS_SHA256", sha256)
    monkeypatch.delenv("BIYI_BASE_WEIGHTS_SHA256", raising=False)
    return path, sha256


def test_unset_override_keeps_historical_baseline(baseline):
    path, sha256 = baseline
    assert preflight.validate_base_weights(path) == sha256
    path.write_bytes(b"corrupted historical baseline"[: path.stat().st_size])
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        preflight.validate_base_weights(path)


def test_declared_new_baseline_rejects_subsequent_corruption(monkeypatch, baseline):
    path, _ = baseline
    path.write_bytes(b"verified new model baseline!")
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv("BIYI_BASE_WEIGHTS_SHA256", sha256)
    assert preflight.validate_base_weights(path) == sha256
    path.write_bytes(b"X" + path.read_bytes()[1:])
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        preflight.validate_base_weights(path)


@pytest.mark.parametrize("value", ["", "skip", "g" * 64, "a" * 63])
def test_invalid_declared_hash_is_rejected(monkeypatch, baseline, value):
    monkeypatch.setenv("BIYI_BASE_WEIGHTS_SHA256", value)
    with pytest.raises(ValueError, match="64 hexadecimal"):
        preflight.validate_base_weights(baseline[0])


def test_declared_hash_does_not_disable_size_check(monkeypatch, baseline):
    path, _ = baseline
    path.write_bytes(b"short")
    monkeypatch.setenv("BIYI_BASE_WEIGHTS_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="size mismatch"):
        preflight.validate_base_weights(path)
