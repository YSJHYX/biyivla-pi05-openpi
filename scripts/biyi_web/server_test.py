from io import BytesIO
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace
from typing import ClassVar
from urllib.error import HTTPError
from urllib.request import Request
from urllib.request import urlopen

import numpy as np
import pytest

from scripts.biyi_web.camera import CameraHub
from scripts.biyi_web.camera import RemoteCamera
from scripts.biyi_web.evaluation import STEPS as EVALUATION_STEPS
from scripts.biyi_web.server import ControlApp
from scripts.biyi_web.server import ControlServer
from scripts.biyi_web.server import EventLog
from scripts.biyi_web.server import ManagedProcess
from scripts.biyi_web.server import Settings
from scripts.biyi_web.server import discover_checkpoints
from scripts.biyi_web.server import integer
from scripts.biyi_web.server import resolve_checkpoint


def eventually(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition did not become true")


def make_checkpoint(root, name="run/9747"):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "model.safetensors").write_bytes(b"weights")
    stats = directory / "assets/biyi_stage1/norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_text("{}")
    return directory


class FakeCamera:
    instances: ClassVar[list["FakeCamera"]] = []

    def __init__(self, **kwargs):
        self.config = kwargs
        self.stopped = False
        self.capture_error_count = 0
        self.instances.append(self)

    def start(self):
        self.timestamp = time.monotonic_ns()
        self.rgb = np.full((480, 640, 3), 71 if self.config["role"] == "head" else 141, dtype=np.uint8)

    def latest_before(self, timestamp):
        if timestamp < self.timestamp:
            return None
        return SimpleNamespace(
            color_rgb=self.rgb,
            host_receive_monotonic_ns=self.timestamp,
            frame_number=42,
        )

    def stop(self):
        self.stopped = True


@pytest.fixture
def app(tmp_path):
    log = EventLog()
    cameras = CameraHub(Path("/unused"), log, camera_factory=FakeCamera)
    settings = Settings(
        checkpoint_root=tmp_path / "checkpoints",
        policy_python=sys.executable,
        emergency_snapshot_dir=tmp_path / "emergency_stops",
        evaluation_dir=tmp_path / "evaluations",
    )
    settings.checkpoint_root.mkdir()
    instance = ControlApp(settings, cameras=cameras)
    yield instance
    instance.close()


@pytest.fixture
def http_app(app):
    server = ControlServer(("127.0.0.1", 0), app)
    app.settings.port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield app, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def test_discovery_marks_incomplete_and_rejects_path_escape(tmp_path):
    root = tmp_path / "checkpoints"
    checkpoint = make_checkpoint(root)
    incomplete = root / "run/broken"
    incomplete.mkdir()
    (incomplete / "model.safetensors").write_bytes(b"weights")
    entries = {item["name"]: item for item in discover_checkpoints(root)}
    assert entries["9747"]["ready"]
    assert not entries["broken"]["ready"]
    assert resolve_checkpoint(root, "run/9747") == checkpoint
    with pytest.raises(ValueError, match="目录内"):
        resolve_checkpoint(root, "../../outside")
    outside = make_checkpoint(tmp_path / "outside")
    (root / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="目录内"):
        resolve_checkpoint(root, "escape")
    assert len(discover_checkpoints(root)) == 2


def test_weights_symlink_outside_checkpoint_root_is_not_exposed(tmp_path):
    root = tmp_path / "checkpoints"
    checkpoint = make_checkpoint(root)
    outside = tmp_path / "other-model"
    outside.write_bytes(b"other weights")
    (checkpoint / "model.safetensors").unlink()
    (checkpoint / "model.safetensors").symlink_to(outside)
    assert discover_checkpoints(root) == []
    with pytest.raises(ValueError, match="目录外"):
        resolve_checkpoint(root, "run/9747")


@pytest.mark.parametrize("value", [True, 1.5, None, "nan", -1, 101])
def test_integer_validation(value):
    with pytest.raises(ValueError, match="steps 必须是"):
        integer(value, "steps", 1, 100)


def test_shared_camera_roundtrip_is_lossless_and_opens_only_two_devices(http_app):
    app, base = http_app
    start_count = len(FakeCamera.instances)
    app.cameras.start("head-serial", "wrist-serial")
    eventually(lambda: app.cameras.snapshot()["state"] == "running" and app.cameras.jpeg("head"))
    remote = RemoteCamera(base_url=base, role="head", serial="head-serial", expected_model="RealSense D455")
    remote.start()
    now = time.monotonic_ns()
    frame = remote.latest_before(now)
    np.testing.assert_array_equal(frame.color_rgb, np.full((480, 640, 3), 71, np.uint8))
    assert frame.host_receive_monotonic_ns <= now
    assert len(FakeCamera.instances) - start_count == 2
    jpeg = app.cameras.jpeg("head")[1]
    assert jpeg[:2] == b"\xff\xd8"
    remote.stop()
    assert app.cameras.snapshot()["state"] == "running"
    with urlopen(f"{base}/api/cameras/raw/wrist") as response:
        rgb = np.load(BytesIO(response.read()), allow_pickle=False)
        assert response.headers["X-Frame-Number"] == "42"
    assert rgb[0, 0, 0] == 141


def test_stale_frames_are_not_available_for_inference_or_live_preview(app):
    app.cameras.start("head", "wrist")
    eventually(lambda: app.cameras.snapshot()["state"] == "running" and app.cameras.jpeg("head"))
    # Inject stale capture state into the camera owner's internal cache.
    camera = app.cameras._cameras["head"]  # noqa: SLF001
    camera.timestamp -= 2_000_000_000
    with app.cameras._lock:  # noqa: SLF001
        app.cameras._metrics["head"]["timestamp_ns"] = camera.timestamp  # noqa: SLF001
    with pytest.raises(ValueError, match="新鲜"):
        app.cameras.frame("head")
    assert app.cameras.jpeg("head") is None
    assert not app.cameras.snapshot()["streams"]["head"]["fresh"]


def test_second_camera_failure_releases_first_camera(app):
    class FailWrist(FakeCamera):
        def start(self):
            if self.config["role"] == "right_wrist":
                raise RuntimeError("camera busy")
            super().start()

    app.cameras._factory = FailWrist  # noqa: SLF001 - Inject a failing camera factory.
    before = len(FakeCamera.instances)
    app.cameras.start("head", "wrist")
    eventually(lambda: app.cameras.snapshot()["state"] == "error")
    eventually(lambda: all(camera.stopped for camera in FakeCamera.instances[before:]))
    assert app.cameras.snapshot()["error"] == "camera busy"


@pytest.mark.parametrize(
    "url", ["https://127.0.0.1", "http://192.168.1.2:7860", "http://localhost/path", "http://user@localhost"]
)
def test_remote_camera_requires_same_machine_url(url):
    with pytest.raises(ValueError, match="--camera-url"):
        RemoteCamera(base_url=url, role="head", serial="1", expected_model="RealSense D455")


def test_http_static_routes_and_control_origin(http_app):
    app, base = http_app
    with urlopen(base) as response:
        assert "推理工作台" in response.read().decode()
        assert response.headers["X-Frame-Options"] == "DENY"
    for resource in ("app.js", "style.css", "evaluation", "evaluation.html", "evaluation.js", "evaluation.css"):
        with urlopen(f"{base}/{resource}") as response:
            assert response.status == 200
    for headers in (
        {"Content-Type": "application/json"},
        {"Content-Type": "application/json", "X-Control-Token": app.token, "Origin": "http://untrusted.example"},
    ):
        request = Request(f"{base}/api/model/stop", data=b"{}", headers=headers)
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 403
    request = Request(
        f"{base}/api/model/stop",
        data=b"{}",
        headers={
            "Content-Type": "application/json",
            "X-Control-Token": app.token,
            "Origin": base,
        },
    )
    with urlopen(request) as response:
        assert response.status == 202


@pytest.mark.parametrize(("success_count", "expected_percent"), [(0, 0), (4, 65), (6, 100)])
def test_evaluation_saves_calculated_results_and_downloads_without_hardware(http_app, success_count, expected_percent):
    app, base = http_app
    with urlopen(f"{base}/api/evaluations/config") as response:
        config = json.load(response)
    assert config["directory"] == str(app.settings.evaluation_dir)
    assert [step["label"] for step in config["steps"]] == [label for _, label in EVALUATION_STEPS]
    assert {step["id"]: step["weight_percent"] for step in config["steps"]} == {
        "grasp_pose": 10,
        "above_motor": 10,
        "grasp_motor": 25,
        "above_fixture": 20,
        "place_motor": 25,
        "return_home": 10,
    }
    payload = {
        "results": {key: index < success_count for index, (key, _) in enumerate(EVALUATION_STEPS)},
        "model_family": "g05",
        "checkpoint": "run/9747",
        "mode": "rtc",
        "notes": "电机放置测试",
        "success_rate": 999,  # The server must derive scores from the six boolean choices.
    }
    request = Request(
        f"{base}/api/evaluations",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-Control-Token": app.token},
    )
    with urlopen(request) as response:
        saved = json.load(response)
    record = saved["record"]
    assert record["success_count"] == success_count
    assert record["total_steps"] == 6
    assert record["schema_version"] == 2
    assert record["success_rate"] == expected_percent / 100
    assert record["success_rate_percent"] == expected_percent
    assert record["task_success"] == (success_count == 6)
    assert record["model_family"] == "g05"
    assert record["checkpoint"] == "run/9747"
    assert record["mode"] == "rtc"
    assert record["notes"] == "电机放置测试"
    assert record["steps"] == [
        {**step, "success": index < success_count} for index, step in enumerate(config["steps"])
    ]
    path = Path(saved["path"])
    assert path.parent == app.settings.evaluation_dir
    assert json.loads(path.read_text()) == record
    with urlopen(base + saved["download_url"]) as response:
        assert path.name in response.headers["Content-Disposition"]
        assert json.load(response) == record
    with urlopen(request) as response:
        second = json.load(response)
    assert second["path"] != saved["path"]
    assert len(list(path.parent.glob("*.json"))) == 2
    assert app.model.process is None
    assert app.robot.process is None
    assert app.cameras.snapshot()["state"] == "stopped"


@pytest.mark.parametrize("invalid", [None, {}, [], {"grasp_pose": True}, "yes", 1, "false"])
def test_evaluation_rejects_missing_and_non_boolean_results(http_app, invalid):
    app, base = http_app
    results = dict.fromkeys((key for key, _ in EVALUATION_STEPS), False)
    if isinstance(invalid, str | int):
        results["grasp_pose"] = invalid
    else:
        results = invalid
    request = Request(
        f"{base}/api/evaluations",
        data=json.dumps({"results": results}).encode(),
        headers={"Content-Type": "application/json", "X-Control-Token": app.token},
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400
    assert not app.settings.evaluation_dir.exists()


def test_evaluation_requires_control_token_and_reports_write_failure(http_app):
    app, base = http_app
    payload = {"results": dict.fromkeys((key for key, _ in EVALUATION_STEPS), True)}
    request = Request(
        f"{base}/api/evaluations", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 403
    app.settings.evaluation_dir.write_text("Not a directory")
    request.add_header("X-Control-Token", app.token)
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    assert error.value.code == 400
    assert "error" in json.load(error.value)


def test_evaluation_download_rejects_path_escape_and_external_symlink(http_app, tmp_path):
    app, base = http_app
    root = app.settings.evaluation_dir
    root.mkdir()
    outside = tmp_path / "private.json"
    outside.write_text('{"private": true}')
    filename = "evaluation_20261212T120000000000Z_0123456789abcdef.json"
    (root / filename).symlink_to(outside)
    for path in (f"/api/evaluations/{filename}", "/api/evaluations/../private.json", "/api/evaluations/missing.json"):
        with pytest.raises(HTTPError) as error:
            urlopen(base + path)
        assert error.value.code == 400


def test_process_waits_for_enable_and_stops_through_sigint():
    log = EventLog()
    process = ManagedProcess("robot", log)
    code = (
        "import time\n"
        "print('[WEB-CONTROL] ready_to_enable', flush=True)\n"
        "try:\n"
        " input()\n"
        " print('[REAL] ARMED;', flush=True)\n"
        " time.sleep(60)\n"
        "except KeyboardInterrupt:\n"
        ' print(\'[WEB-CONTROL] devices_stopped {"hand": "ok", "arm": "ok", "errors": []}\', flush=True)\n'
        " print('TEARDOWN_COMPLETE', flush=True)\n"
    )
    try:
        process.start([sys.executable, "-u", "-c", code], {}, {})
        eventually(lambda: process.state == "awaiting_enable")
        process.enable()
        eventually(lambda: process.state == "running")
        process.stop(wait=True)
        eventually(lambda: process.state == "stopped")
        assert any("TEARDOWN_COMPLETE" in line["message"] for line in log.after(0))
    finally:
        process.stop(wait=True)


@pytest.mark.parametrize("phase", ["starting", "awaiting_enable", "running"])
def test_http_normal_stop_sends_ctrl_c_without_emergency_snapshot(http_app, phase):
    app, base = http_app
    code = """
import signal, sys, time
from pathlib import Path

def emergency(signum, frame):
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    (Path(sys.argv[2]) / 'unexpected_emergency.json').write_text('{}')
signal.signal(signal.SIGUSR1, emergency)
try:
    print('TEST_STOP_READY', flush=True)
    if sys.argv[1] == 'awaiting_enable':
        print('[WEB-CONTROL] ready_to_enable', flush=True)
        input()
    else:
        if sys.argv[1] == 'running':
            print('[REAL] ARMED;', flush=True)
        time.sleep(60)
except KeyboardInterrupt:
    print('TEST_CTRL_C_CAUGHT', flush=True)
    time.sleep(.05)
finally:
    print('[WEB-CONTROL] devices_stopped {"hand": "ok", "arm": "ok", "errors": []}', flush=True)
    print('TEST_TEARDOWN_COMPLETE', flush=True)
"""
    app.robot.start(
        [
            sys.executable,
            "-u",
            "-c",
            code,
            phase,
            str(app.settings.emergency_snapshot_dir),
        ],
        {},
        {},
    )
    eventually(
        lambda: app.robot.state == phase and any("TEST_STOP_READY" in item["message"] for item in app.log.after(0))
    )
    # Stop the current robot even if the model/cameras aren't running and the
    # browser's model selection is stale. No prompt or state17 is required.
    app.model.config = {"model_family": "g05"}
    body = json.dumps({"model_family": "pi05"}).encode()
    rejected = Request(f"{base}/api/robot/stop", data=body, headers={"Content-Type": "application/json"})
    with pytest.raises(HTTPError) as error:
        urlopen(rejected)
    assert error.value.code == 403
    assert app.robot.active
    for _ in range(2):
        request = Request(
            f"{base}/api/robot/stop",
            data=body,
            headers={
                "Content-Type": "application/json",
                "X-Control-Token": app.token,
                "Origin": base,
            },
        )
        with urlopen(request) as response:
            assert response.status == 202
            assert json.load(response) == {"ok": True}
    eventually(lambda: app.robot.state == "stopped" and not app.robot.active)
    messages = [item["message"] for item in app.log.after(0)]
    assert messages.count("TEST_CTRL_C_CAUGHT") == 1
    assert "TEST_TEARDOWN_COMPLETE" in messages
    assert not app.robot.emergency["requested"]
    assert app.robot.emergency["snapshot"] is None
    assert not app.settings.emergency_snapshot_dir.exists()
    assert app.model.state == "stopped"
    assert app.cameras.snapshot()["state"] == "stopped"


@pytest.mark.parametrize("route", ["/api/model/stop", "/api/cameras/stop", "/api/inference"])
def test_robot_blocks_model_camera_stop_and_extra_inference(app, monkeypatch, route):
    monkeypatch.setattr(ManagedProcess, "active", property(lambda self: True))
    app.model.state = "running"
    with pytest.raises(ValueError, match="真机"):
        app.mutate(route, {})


@pytest.mark.parametrize(
    ("mode", "module"), [("standard", "scripts.biyi.infer_pi05"), ("rtc", "scripts.biyi.infer_pi05_rtc")]
)
def test_model_launch_uses_selected_script_and_checkpoint(app, monkeypatch, mode, module):
    make_checkpoint(app.settings.checkpoint_root)
    observed = {}

    def capture(command, config, env):
        observed.update(command=command, config=config, env=env)

    monkeypatch.setattr(app.model, "start", capture)
    monkeypatch.setattr(app, "_watch_model", lambda process: None)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        app.settings.policy_port = probe.getsockname()[1]
    app.start_model({"checkpoint": "run/9747", "mode": mode, "num_steps": 10})
    command = observed["command"]
    assert command[command.index("-m") + 1] == module
    assert command[command.index("--checkpoint-dir") + 1].endswith("run/9747")
    assert ("--max-guidance-weight" in command) == (mode == "rtc")
    assert "packages/openpi-client/src" in observed["env"]["PYTHONPATH"]


@pytest.mark.parametrize(("family", "horizon"), [("pi05", 50), ("g05", 32)])
def test_single_inference_uses_real_websocket_contract_and_current_frames(app, monkeypatch, family, horizon):
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve

    seen = {}

    def handler(connection):
        connection.send(
            msgpack_numpy.packb(
                {
                    "rtc": family == "pi05",
                    "model_family": family,
                    "action_horizon": horizon,
                    "inference_mode": "rtc",
                }
            )
        )
        seen.update(msgpack_numpy.unpackb(connection.recv()))
        connection.send(msgpack_numpy.packb({"actions": np.ones((horizon, 17)), "server_timing": {"infer_ms": 12}}))

    server = serve(handler, "127.0.0.1", 0, max_size=None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    app.settings.policy_port = server.socket.getsockname()[1]
    app.cameras.start("head", "wrist")
    try:
        eventually(lambda: app.cameras.snapshot()["state"] == "running")
        app.model.state = "running"
        app.model.config = {"model_family": family, "action_horizon": horizon}
        monkeypatch.setattr(ManagedProcess, "active", property(lambda self: self.name == "model"))
        app.infer_once({"state": list(range(17)), "prompt": "pick up basket"})
        eventually(lambda: app.inference["state"] in ("done", "error"))
        assert app.inference["state"] == "done", app.inference
        assert app.inference["result"]["mode"] == "rtc"
        assert len(app.inference["result"]["actions"]) == horizon
        assert app.inference["result"]["model_family"] == family
        np.testing.assert_array_equal(seen["state"], np.arange(17, dtype=np.float32))
        if family == "pi05":
            assert seen["images"]["wrist"].shape == (224, 224, 3)
            assert seen["images"]["wrist"][112, 112, 0] == 141
            assert seen["images"]["wrist"][0, 0, 0] == 0  # Same aspect-preserving padding as robot client.
        else:
            assert seen["images"]["wrist"].shape == (480, 640, 3)
            assert seen["images"]["wrist"][0, 0, 0] == 141  # Let g05's own processor transform raw RGB.
        assert "rtc" not in seen  # No fabricated previous chunk in a one-shot test.
    finally:
        server.shutdown()
        thread.join(timeout=3)


@pytest.mark.parametrize(
    ("family", "selection", "effective"),
    [
        ("pi05", {}, False),
        ("pi05", {"hand_hold": True}, True),
        ("pi05", {"hand_hold": False}, False),
        ("g05", {"hand_hold": True}, False),
    ],
)
def test_robot_launch_reuses_web_camera_and_preserves_original_control_arguments(
    app, monkeypatch, family, selection, effective
):
    app.cameras.start("head-number", "wrist-number")
    eventually(lambda: app.cameras.snapshot()["state"] == "running")
    app.model.state = "running"
    monkeypatch.setattr(ManagedProcess, "active", property(lambda self: self.name == "model"))
    observed = {}

    def capture(command, config, env):
        observed.update(command=command, config=config)

    monkeypatch.setattr(app.robot, "start", capture)
    app.model.config["model_family"] = family
    app.mutate(
        "/api/robot/prepare",
        {"model_family": family, "prompt": "move basket", "open_loop_horizon": 8, "max_control_steps": 90, **selection},
    )
    assert observed["config"]["hand_hold"] is effective
    assert ("--hand-hold" in observed["command"]) is effective
    assert ("--no-hand-hold" in observed["command"]) is (not effective)
    command = observed["command"]
    assert command[command.index("-m") + 1] == "scripts.biyi_real.run_pi05_real"
    assert command[command.index("--camera-url") + 1] == f"http://127.0.0.1:{app.settings.port}"
    assert command[command.index("--head-serial") + 1] == "head-number"
    assert command[command.index("--max-control-steps") + 1] == "90"
    assert command[command.index("--prompt") + 1] == "move basket"
    assert command[command.index("--emergency-snapshot-dir") + 1] == str(app.settings.emergency_snapshot_dir)


@pytest.mark.parametrize("phase", ["running", "waiting_input", "before_handler"])
def test_emergency_process_performs_d_json_and_real_ctrl_c_in_order(tmp_path, phase):
    process = ManagedProcess("robot", EventLog())
    code = """
import signal, sys, time
from types import SimpleNamespace
import numpy as np
from scripts.biyi_real.emergency_stop import EmergencyStopRequested, request_emergency_stop, finish_emergency_stop

class Arm:
    enabled = True
    def joint_state(self):
        return SimpleNamespace(q_rad=np.arange(6)*.1, valid=True, received_monotonic_ns=time.monotonic_ns())
    def set_enabled(self, enabled):
        self.enabled = enabled
        print('TEST_ARM_DISABLED', flush=True)
    def stop_smooth(self):
        print('TEST_ARM_SLOW_STOP', flush=True)
        return 0
class Hand:
    enabled = True
    def set_enabled(self, enabled):
        self.enabled = enabled
        print('TEST_HAND_DISABLED', flush=True)
class Driver:
    def read_feedback(self):
        return SimpleNamespace(sdk_callback_positions_rad=np.arange(11)*.2, valid=True,
            received_monotonic_ns=time.monotonic_ns(), joint_modes=(7,)*11, canonical_valid=False)
    def stop(self):
        print('TEST_HAND_PASSIVE_STOP', flush=True)
if sys.argv[2] == 'before_handler':
    print('[REAL] ARMED;', flush=True)
    time.sleep(.15)
signal.signal(signal.SIGUSR1, request_emergency_stop)
try:
    print('[WEB-CONTROL] emergency_ready', flush=True)
    if sys.argv[2] == 'waiting_input':
        print('[WEB-CONTROL] ready_to_enable', flush=True)
        input()
    else:
        print('[REAL] ARMED;', flush=True)
        time.sleep(60)
except EmergencyStopRequested:
    try:
        finish_emergency_stop(arm_backend=Arm(), hand_backend=Hand(), hand_driver=Driver(),
            hand_command=np.zeros(11), directory=sys.argv[1])
    except KeyboardInterrupt:
        print('TEST_CTRL_C_CAUGHT_AFTER_SAVE', flush=True)
finally:
    print('[WEB-CONTROL] devices_stopped {"hand": "ok", "arm": "ok", "errors": []}', flush=True)
    print('TEST_TEARDOWN_COMPLETE', flush=True)
"""
    try:
        process.start([sys.executable, "-u", "-c", code, str(tmp_path), phase], {}, dict(os.environ))
        eventually(lambda: process.state in ("running", "awaiting_enable"))
        process.emergency_stop()
        process.emergency_stop()  # A double-click must not signal during JSON writing.
        process.stop()  # A concurrent normal stop must not interrupt the emergency protocol.
        with pytest.raises(ValueError, match="尚未准备完成"):
            process.enable()
        eventually(lambda: process.emergency["phase"] in ("complete", "failed") and not process.active)
        assert process.emergency["phase"] == "complete", process.snapshot()
        assert process.state == "stopped", process.snapshot()
        assert process.emergency["snapshot_complete"]
        assert len(list(tmp_path.glob("*.json"))) == 1
        record = json.loads(Path(process.emergency["snapshot"]).read_text())
        assert len(record["arm_joint_angles_rad"]) == 6
        assert len(record["hand_joint_angles_rad"]) == 11
        lines = [line["message"] for line in process.log.after(0)]

        def index(text):
            return next(i for i, line in enumerate(lines) if text in line)

        # Motion is refused in memory on both sides first, the arm's flag at once; then each
        # device's stop runs on its own thread, the hand first by a short grace.
        assert index("TEST_ARM_DISABLED") < index("TEST_HAND_DISABLED")
        assert index("TEST_HAND_DISABLED") < index("TEST_HAND_PASSIVE_STOP") < index("TEST_ARM_SLOW_STOP")
        assert index("emergency_disarmed") < index("emergency_saved ") < index("emergency_ctrl_c")
        assert index("emergency_ctrl_c") < index("TEST_CTRL_C_CAUGHT_AFTER_SAVE") < index("TEST_TEARDOWN_COMPLETE")
    finally:
        if process.active:
            # Test-only cleanup; don't leave the fake sleeping process behind
            # if an assertion about the emergency protocol fails.
            process.process.kill()
            process.process.wait(timeout=3)


def test_http_emergency_snapshot_download_and_reject_outside_directory(http_app, tmp_path):
    app, base = http_app
    app.settings.emergency_snapshot_dir.mkdir()
    path = app.settings.emergency_snapshot_dir / "saved.json"
    path.write_text(json.dumps({"unit": "rad", "arm_joint_angles_rad": [0.0] * 6, "hand_joint_angles_rad": [0.0] * 11}))
    app.robot.emergency["snapshot"] = str(path)
    with urlopen(f"{base}/api/robot/emergency-snapshot") as response:
        assert json.load(response)["unit"] == "rad"
        assert response.headers["Content-Disposition"] == 'attachment; filename="saved.json"'
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    app.robot.emergency["snapshot"] = str(outside)
    with pytest.raises(HTTPError) as error:
        urlopen(f"{base}/api/robot/emergency-snapshot")
    assert error.value.code == 400


def test_normal_and_emergency_stop_routes_are_separate(app, monkeypatch):
    observed = []
    monkeypatch.setattr(app.robot, "stop", lambda: observed.append("ctrl_c"))
    monkeypatch.setattr(app.robot, "emergency_stop", lambda: observed.append("emergency"))
    assert app.mutate("/api/robot/stop", {}) == {"ok": True}
    assert observed == ["ctrl_c"]
    assert app.mutate("/api/robot/emergency-stop", {}) == {"ok": True}
    assert observed == ["ctrl_c", "emergency"]
    monkeypatch.undo()


def test_handoff_closes_web_ingress_and_quarantines_without_release_evidence(app, monkeypatch):
    events = []
    app.robot.state = "running"
    monkeypatch.setattr(app.robot, "stop", lambda **kwargs: events.append("stop_robot"))
    monkeypatch.setattr(app.cameras, "stop", lambda: events.append("release_cameras"))
    monkeypatch.setattr(app.model, "stop", lambda **kwargs: events.append("stop_model"))
    app.mutate("/api/robot/handoff", {})
    for path in ("model/start", "cameras/start", "robot/prepare", "robot/enable", "inference"):
        with pytest.raises(ValueError, match="交权"):
            app.mutate("/api/" + path, {})
    eventually(lambda: app.handoff == "recovery_required")
    assert events == ["stop_robot", "release_cameras", "stop_model"]


def test_evaluation_during_handoff_preserves_station_owner(http_app, tmp_path, monkeypatch):
    authority = pytest.importorskip("sg100_teleop.control.station_authority")
    station = tmp_path / "synthetic-station"
    station.mkdir()
    (station / "lock").touch()
    record = station / "state.json"
    record.write_text(json.dumps({"boot": authority.BOOT, "state": "idle"}))
    monkeypatch.setattr(authority, "STATION", station)
    monkeypatch.setattr(authority, "_active", None)
    owner = authority.require_motion("avp")
    app, base = http_app
    try:
        before = record.read_bytes()
        app.handoff = "recovery_required"
        request = Request(
            base + "/api/evaluations",
            data=json.dumps({"results": dict.fromkeys(dict(EVALUATION_STEPS), True)}).encode(),
            headers={"Content-Type": "application/json", "X-Control-Token": app.token},
        )
        with urlopen(request) as response:
            assert json.load(response)["record"]["task_success"]
        assert app.handoff == "recovery_required"
        assert record.read_bytes() == before
        owner.check()
        with pytest.raises(BlockingIOError):
            authority.StationLease(station, "inference")
    finally:
        owner.close()
