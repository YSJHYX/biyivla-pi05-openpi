import json
import socket
import sys
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from scripts.biyi_real import run_pi05_real
from scripts.biyi_real import runtime
from scripts.biyi_web import model_catalog
from scripts.biyi_web.serve_g05 import G05Policy
from scripts.biyi_web.serve_g05 import g05_observation
from scripts.biyi_web.serve_g05 import physical_actions
from scripts.biyi_web.server import ControlApp
from scripts.biyi_web.server import ControlServer
from scripts.biyi_web.server import ManagedProcess
from scripts.biyi_web.server import Settings
from scripts.biyi_web.server import discover_checkpoints


def make_g05_checkpoint(root, *, compatible=True, horizon=32, nested_stats=True):
    run = root / "g05-run"
    weights = run / "checkpoints" / "step_6000.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"fake test weights; never deserialized")
    config = {
        "model": {
            "processor": {
                "_target_": "g05.data_processor.processor.rm65_sg100_processor.RM65SG100Processor"
                if compatible
                else "g05.data_processor.processor.galaxea_cot_processor.GalaxeaCoTProcessor"
            }
        },
        "data": {"action_size": horizon},
    }
    (run / ".hydra").mkdir()
    (run / ".hydra" / "config.yaml").write_text(json.dumps(config))
    stats = {domain: {key: {} for key, _, _ in model_catalog.G05_PARTS} for domain in ("state", "action")}
    (run / "dataset_stats.json").write_text(json.dumps({"rm65_sg100": stats} if nested_stats else stats))
    return weights


@pytest.fixture
def settings(tmp_path):
    source = tmp_path / "TestVLA"
    source.mkdir()
    return Settings(
        checkpoint_root=tmp_path / "pi05_checkpoints",
        g05_root=source,
        g05_python=sys.executable,
        policy_python=sys.executable,
        emergency_snapshot_dir=tmp_path / "snapshots",
    )


def test_g05_prefers_requested_checkpoint_and_recognizes_existing_plural(settings):
    plural = settings.g05_root / "checkpoints"
    plural.mkdir()
    assert model_catalog.checkpoint_root(settings, "g05") == plural
    requested = settings.g05_root / "checkpoint"
    requested.mkdir()
    assert model_catalog.checkpoint_root(settings, "g05") == requested
    settings.g05_checkpoint_root = settings.g05_root / "custom"
    assert model_catalog.checkpoint_root(settings, "g05") == settings.g05_checkpoint_root
    assert model_catalog.checkpoint_root(settings, "pi05") == settings.checkpoint_root


@pytest.mark.parametrize("nested_stats", [False, True])
def test_g05_discovery_and_resolution_use_its_own_format(settings, nested_stats):
    root = settings.g05_root / "checkpoint"
    weights = make_g05_checkpoint(root, nested_stats=nested_stats)
    (root / "action_tokenizer.pt").write_bytes(b"not a policy")
    entries = discover_checkpoints(root, "g05")
    assert len(entries) == 1
    assert entries[0]["ready"]
    assert entries[0]["compatible"]
    assert entries[0]["action_horizon"] == 32
    assert entries[0]["id"] == "g05-run/checkpoints/step_6000.pt"
    assert model_catalog.resolve_g05_checkpoint(root, entries[0]["id"])[0] == weights


def test_g05_base_checkpoint_is_visible_but_cannot_drive_rm65(settings):
    root = settings.g05_root / "checkpoint"
    weights = make_g05_checkpoint(root, compatible=False)
    entry = discover_checkpoints(root, "g05")[0]
    assert entry["ready"]
    assert not entry["compatible"]
    with pytest.raises(ValueError, match="基座"):
        model_catalog.resolve_g05_checkpoint(root, str(weights.relative_to(root)))


def test_g05_rejects_escape_and_external_sidecars(settings, tmp_path):
    root = settings.g05_root / "checkpoint"
    weights = make_g05_checkpoint(root)
    with pytest.raises(ValueError, match="目录内"):
        model_catalog.resolve_g05_checkpoint(root, "../../outside.pt")
    config = weights.parent.parent / ".hydra" / "config.yaml"
    outside = tmp_path / "external_config.yaml"
    outside.write_bytes(config.read_bytes())
    config.unlink()
    config.symlink_to(outside)
    assert not discover_checkpoints(root, "g05")[0]["ready"]


def test_catalog_does_not_mix_pi05_and_g05_http_routes(settings):
    root = settings.g05_root / "checkpoint"
    make_g05_checkpoint(root)
    pi = settings.checkpoint_root / "pi-run" / "9747"
    pi.mkdir(parents=True)
    (pi / "model.safetensors").write_bytes(b"pi05")
    (pi / "assets/biyi_stage1").mkdir(parents=True)
    (pi / "assets/biyi_stage1/norm_stats.json").write_text("{}")
    app = ControlApp(settings)
    server = ControlServer(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/models") as response:
            models = json.load(response)["models"]
        assert [model["id"] for model in models] == ["pi05", "g05"]
        for family, extension in (("pi05", "pi-run/9747"), ("g05", "step_6000.pt")):
            with urlopen(base + f"/api/checkpoints?model_family={family}") as response:
                data = json.load(response)
            assert data["model_family"] == family
            assert len(data["checkpoints"]) == 1
            assert data["checkpoints"][0]["id"].endswith(extension)
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/api/checkpoints?model_family=invalid")
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        app.close()


@pytest.mark.parametrize("mode", ["standard", "rtc"])
def test_g05_launches_adapter_in_testvla_environment(settings, monkeypatch, mode):
    root = settings.g05_root / "checkpoint"
    weights = make_g05_checkpoint(root)
    app = ControlApp(settings)
    observed = {}
    monkeypatch.setattr(
        app.model, "start", lambda command, config, env: observed.update(command=command, config=config, env=env)
    )
    monkeypatch.setattr(app, "_watch_model", lambda process: None)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        settings.policy_port = probe.getsockname()[1]
    app.start_model({"model_family": "g05", "checkpoint": str(weights.relative_to(root)), "mode": mode})
    command = observed["command"]
    assert command[:4] == [sys.executable, "-u", "-m", "scripts.biyi_web.serve_g05"]
    assert command[command.index("--checkpoint") + 1] == str(weights)
    assert command[command.index("--mode") + 1] == mode
    assert "--max-guidance-weight" not in command
    assert observed["config"]["working_directory"] == str(settings.g05_root)
    assert observed["config"]["action_horizon"] == 32
    assert str(settings.g05_root / "src") in observed["env"]["PYTHONPATH"]
    assert observed["config"]["model_family"] == "g05"
    app.close()


def test_missing_g05_environment_fails_explicitly(settings):
    root = settings.g05_root / "checkpoint"
    weights = make_g05_checkpoint(root)
    settings.g05_python = str(settings.g05_root / "not_installed" / "python")
    app = ControlApp(settings)
    with pytest.raises(ValueError, match="g05 的 Python 环境不存在"):
        app.start_model({"model_family": "g05", "checkpoint": str(weights.relative_to(root))})
    assert app.model.process is None
    app.close()


def test_stale_family_cannot_infer_enable_or_stop_another_model(settings, monkeypatch):
    app = ControlApp(settings)
    app.model.config = {"model_family": "g05"}
    app.model.state = "running"
    monkeypatch.setattr(ManagedProcess, "active", property(lambda self: self.name == "model"))
    for route in ("/api/model/stop", "/api/robot/enable", "/api/robot/prepare", "/api/inference"):
        with pytest.raises(ValueError, match="当前服务运行的是 g05"):
            app.mutate(route, {"model_family": "pi05"})
    observed = []
    monkeypatch.setattr(app.robot, "emergency_stop", lambda: observed.append("emergency"))
    app.mutate("/api/robot/emergency-stop", {"model_family": "pi05"})
    assert observed == ["emergency"]  # Model selection must never block emergency stop.
    app.close()


def test_g05_action_chunk_alignment_keeps_real_32_step_horizon():
    first = np.arange(32 * 17).reshape(32, 17)
    second = first + 1000
    buffer = runtime.ActionChunkBuffer(32)
    buffer.install_initial(first)
    for _ in range(8):
        buffer.next_action()
    tick = buffer.executed_total
    for _ in range(3):
        buffer.next_action()
    assert buffer.install_response(second, request_tick=tick) == 3
    np.testing.assert_array_equal(buffer.next_action(), second[3])
    with pytest.raises(ValueError, match="Expected policy action shape"):
        buffer.install_initial(np.zeros((50, 17)))


def test_g05_metadata_and_prefix_rtc_are_distinct():
    metadata = {"model_family": "g05", "action_horizon": 32, "physical_action_dim": 17, "rtc": False}
    assert run_pi05_real.validate_server_metadata(metadata) is False
    with pytest.raises(ValueError, match="prefix-guidance"):
        run_pi05_real.validate_server_metadata({**metadata, "rtc": True})


def test_g05_observation_preserves_raw_rgb_and_physical_channel_order():
    state = np.linspace(-1, 1, 17, dtype=np.float32)
    images = {key: np.full((480, 640, 3), color, np.uint8) for key, color in (("head", 10), ("wrist", 20))}
    meta = {
        "images": [
            {"key": "head"},
            {"key": "wrist"},
            {"key": "missing_right_wrist", "dummy": True, "shape": [3, 256, 256]},
        ]
    }
    raw = g05_observation({"state": state, "images": images, "prompt": "pick basket"}, meta)
    np.testing.assert_array_equal(raw["state"]["arm"], state[:6])
    np.testing.assert_array_equal(raw["state"]["hand_thumb_index"], state[6:12])
    np.testing.assert_array_equal(raw["state"]["hand_middle_ring"], state[12:])
    assert raw["images"]["head"].shape == (3, 480, 640)
    assert not raw["images"]["missing_right_wrist"].any()
    assert raw["images"]["wrist"][0, 0, 0] == 20
    assert raw["embodiment_type"] == "rm65_sg100"


def test_g05_physical_parts_are_not_padded_or_sign_flipped():
    parts = {key: np.full((1, 32, end - start), start - 1.0, np.float32) for key, start, end in model_catalog.G05_PARTS}
    actions = physical_actions(parts, 32)
    assert actions.shape == (32, 17)
    np.testing.assert_array_equal(actions[0], [-1.0] * 6 + [5.0] * 6 + [11.0] * 5)
    del parts["arm"]
    with pytest.raises(ValueError, match="缺少物理部件"):
        physical_actions(parts, 32)


def test_g05_policy_sessions_keep_history_isolated_and_translate_timing():
    histories = []

    class History:
        def __init__(self, *args, **kwargs):
            self._frame_buffers = {}
            self._state_buffers = {}
            histories.append(self)

        def _update_buffers(self, raw):
            self._frame_buffers["last"] = raw

    parts = {key: np.zeros((1, 32, end - start), np.float32) for key, start, end in model_catalog.G05_PARTS}
    processor = SimpleNamespace(shape_meta={"images": [{"key": "head"}, {"key": "wrist"}]})
    native = SimpleNamespace(
        resolve_processor=lambda processor, raw: processor,
        ChunkedPolicyWrapper=History,
        _parse_task_and_plan=lambda raw: None,
        build_obs_dict=lambda raw, processor, **kwargs: raw,
    )
    inferencer = SimpleNamespace(infer_with_timing=lambda obs: ([parts], {"infer_ms": 5}))
    policy = G05Policy(native, processor, inferencer, 32, "rtc")
    session = policy.new_session()
    observation = {
        "state": np.zeros(17),
        "images": {key: np.zeros((480, 640, 3), np.uint8) for key in ("head", "wrist")},
        "prompt": "test",
    }
    response = session.infer(observation)
    assert response["actions"].shape == (32, 17)
    assert response["policy_timing"]["infer_ms"] == 5
    assert policy.metadata["rtc"] is False
    assert policy.metadata["execution_horizon"] == 1
    # Inspect the native history buffers to verify connection isolation.
    assert not policy.history._frame_buffers  # noqa: SLF001
    assert session.history._frame_buffers  # noqa: SLF001


def test_g05_venv_launcher_symlink_is_not_resolved_outside_environment(settings, tmp_path):
    launcher = settings.g05_root / ".venv/bin/python"
    launcher.parent.mkdir(parents=True)
    launcher.symlink_to(sys.executable)
    settings.g05_python = str(launcher)
    assert model_catalog.policy_python(settings, "g05") == str(launcher)
    assert model_catalog.policy_python(settings, "g05") != str(launcher.resolve())


@pytest.mark.parametrize(("mode", "window"), [("standard", 8), ("rtc", 1)])
def test_g05_robot_controls_use_current_family_and_real_horizon(settings, monkeypatch, mode, window):
    app = ControlApp(settings)
    app.model.config = {"model_family": "g05", "action_horizon": 32, "mode": mode}
    app.model.state = "running"
    monkeypatch.setattr(ManagedProcess, "active", property(lambda self: self.name == "model"))
    monkeypatch.setattr(app.cameras, "frame", lambda *args: object())
    monkeypatch.setattr(app.cameras, "snapshot", lambda: {"serials": {"head": "H", "wrist": "W"}})
    observed = {}
    monkeypatch.setattr(
        app.robot, "start", lambda command, config, env: observed.update(command=command, config=config)
    )
    app.start_robot({"model_family": "g05", "prompt": "pick basket", "open_loop_horizon": 8})
    command = observed["command"]
    assert command[command.index("--open-loop-horizon") + 1] == str(window)
    assert observed["config"]["model_family"] == "g05"
    assert observed["config"]["action_horizon"] == 32
    app.close()


@pytest.mark.parametrize("fresh", [True, False])
def test_g05_robot_state_uses_mode7_feedback_and_raw_images(fresh):
    state = np.linspace(-0.5, 0.5, 17)
    feedback = SimpleNamespace(
        valid=True,
        joint_modes=(7,) * 11,
        received_monotonic_ns=time.monotonic_ns() - (0 if fresh else 1_000_000_000),
        sdk_callback_positions_rad=state[6:].copy(),
    )
    driver = SimpleNamespace(read_feedback=lambda: feedback)
    arm = SimpleNamespace(joint_state=lambda: SimpleNamespace(valid=True, q_rad=state[:6]))
    frame = SimpleNamespace(color_rgb=np.zeros((480, 640, 3), np.uint8))
    camera = SimpleNamespace(latest_before=lambda now: frame)
    arguments = {
        "arm_backend": arm,
        "hand_state_proxy": np.full(11, 42.0),
        "head_camera": camera,
        "wrist_camera": camera,
        "image_tools": None,
        "prompt": "pick basket",
        "resize_images": False,
        "hand_driver": driver,
        "hand_state_source": "sdk_mode7_feedback",
    }
    if fresh:
        observation, source = run_pi05_real._make_observation(**arguments)  # noqa: SLF001 - Exercise observation assembly.
        np.testing.assert_allclose(observation["state"], state, atol=1e-7)
        assert source == "sdk_mode7_feedback"
        assert observation["images"]["head"].shape == (480, 640, 3)
    else:
        with pytest.raises(RuntimeError, match="stale"):
            run_pi05_real._make_observation(**arguments)  # noqa: SLF001 - Exercise observation assembly.
