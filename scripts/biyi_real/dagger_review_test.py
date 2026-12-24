"""Offline checks of the review process and the operator's keep boundary."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

from scripts.biyi_real.offline_dagger import RECORDING_FORMAT


@pytest.fixture
def review(tmp_path, monkeypatch):
    pytest.importorskip("sg100_teleop")
    from scripts.biyi_real import dagger_review

    # As with --avp-root, the parent knows the checkout but the shell need not export it.
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "work copy"
    directory.mkdir()
    manifest = {"recording_format": RECORDING_FORMAT, "simulation": True, "language_instruction": "test"}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    rows = []
    for i in range(2):
        stamp = 1_000_000_000 + i * 33_333_333
        row = {
            "stamp": stamp,
            "hand_state_stamp": stamp,
            "arm_publish_stamp": stamp,
            "action_stamp": stamp,
            "action": [0] * 17,
            "observation": [0] * 17,
            "policy_state": [0] * 17,
            "hand": [0] * 11,
            "expert_mask": [False] * 6 + [True] * 11,
            "generation": 0,
            "camera_role": ["head", "right_wrist"],
            "camera_stamp": [stamp, stamp],
            "camera_frame": i,
            "camera_frame_number": [i, i],
            "camera_device_ms": [stamp / 1e6] * 2,
            "camera_clock": ["simulated"] * 2,
        }
        rows.append(json.dumps(row))
        for role in row["camera_role"]:
            rgb = directory / "media" / role / "rgb"
            rgb.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8)).save(rgb / f"{i:06d}.jpg")

    def drain():
        (directory / "frames.jsonl").write_text("\n".join(rows))
        (directory / "status.json").write_text(json.dumps({"complete": True, "finish_basis": "manual_recording_end"}))
        return "ok"

    return dagger_review.RecordingReview(SimpleNamespace(directory=directory, finalize=drain, write_status=Mock()))


def test_review_and_keep_parse_only_in_children(review, tmp_path, monkeypatch):
    from scripts.biyi_real import dagger_raw

    # A fresh interpreter imports its own parser. A thread or a fork of this process would fail.
    monkeypatch.setattr(dagger_raw, "load_recording", Mock(side_effect=AssertionError("parsed in runner")))
    review.start()
    review.thread.join(timeout=10)
    assert review.state == "review", review.error
    assert review.facts["frames"] == 2
    assert review.facts["end"]["basis"] == "manual_recording_end"
    assert not (tmp_path / "raw").exists()
    media = review.hook.directory / "media"
    assert media.is_dir()
    review.keep(tmp_path)
    assert review.state == "kept", review.error
    assert review.raw_episode == tmp_path / "raw" / "episode_000000.npz"
    assert review.raw_episode.is_file()
    review.hook.write_status.assert_called_once_with(decision="kept", raw_episode=str(review.raw_episode))
    assert not media.exists()


def test_failed_validation_keeps_summary_and_working_copy(review):
    media = review.hook.directory / "media"
    (media / "right_wrist/rgb/000001.jpg").unlink()
    review.finalize()
    assert review.state == "unkeepable"
    assert review.facts["frames"] == 2
    assert "right_wrist/rgb" in review.error
    assert media.is_dir()
    review.hook.write_status.assert_not_called()


def test_incomplete_media_never_starts_a_worker(review, monkeypatch):
    from scripts.biyi_real import dagger_review

    worker = Mock()
    monkeypatch.setattr(dagger_review, "_run_worker", worker)
    review.hook.finalize = lambda: "media writer failed"
    review.finalize()
    assert review.state == "unkeepable"
    assert "media writer failed" in review.error
    worker.assert_not_called()


def test_failed_keep_preserves_recording_for_retry(review, tmp_path):
    review.finalize()
    assert review.state == "review", review.error
    # Damage after review must be detected by the separate keep process.
    frames = review.hook.directory / "frames.jsonl"
    original = frames.read_text()
    frames.write_text("")
    review.keep(tmp_path)
    assert review.state == "keep_failed"
    assert "no row" in review.error
    assert (review.hook.directory / "media").is_dir()
    review.hook.write_status.assert_not_called()
    frames.write_text(original)
    review.keep(tmp_path)
    assert review.state == "kept", review.error


def test_review_worker_timeout_preserves_recording(review, monkeypatch):
    from scripts.biyi_real import dagger_review

    monkeypatch.setattr(dagger_review, "REVIEW_TIMEOUT_S", 0)
    review.finalize()
    assert review.state == "unkeepable"
    assert "TimeoutExpired" in review.error
    assert (review.hook.directory / "media").is_dir()
