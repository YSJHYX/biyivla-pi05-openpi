import json
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.biyi_real import emergency_stop


def fake_hardware(events, *, modes=(7,) * 11, raw=None, hand_error=False):
    arm_q = np.linspace(-1.2, 1.3, 6)
    hand_q = np.linspace(-0.3, 0.8, 11) if raw is None else raw
    arm_feedback = SimpleNamespace(q_rad=arm_q.copy(), valid=True, received_monotonic_ns=time.monotonic_ns())
    hand_feedback = SimpleNamespace(
        sdk_callback_positions_rad=np.asarray(hand_q).copy(),
        joint_modes=modes,
        valid=True,
        received_monotonic_ns=time.monotonic_ns(),
        canonical_valid=False,
        feedback_domain="MODE7_JOINT_POSITION_CANDIDATE",
    )

    class Arm:
        enabled = True

        def joint_state(self):
            events.append("sample_arm")
            return arm_feedback

        def set_enabled(self, enabled):
            events.append("arm_disable")
            assert not enabled
            self.enabled = False
            arm_feedback.q_rad[:] = 99  # Must not alter the frozen D-time sample.

        def stop_smooth(self):
            events.append("arm_slow_stop")
            return 0

    class Driver:
        def read_feedback(self):
            events.append("sample_hand")
            return hand_feedback

        def stop(self):
            events.append("hand_passive_stop")

    class Hand:
        enabled = True

        def set_enabled(self, enabled):
            events.append("hand_disable")
            assert not enabled
            self.enabled = False
            # MODE_NULL data is intentionally different and must not be saved
            # instead of the sample captured on the D boundary.
            hand_feedback.joint_modes = (0,) * 11
            hand_feedback.sdk_callback_positions_rad[:] = 999
            if hand_error:
                raise RuntimeError("passive SDK failure")

    return Arm(), Hand(), Driver(), arm_q, np.asarray(hand_q).copy()


def run_stop(tmp_path, events, hardware):
    arm, hand, driver, _, _ = hardware
    saved = {}

    def emit(line, **kwargs):
        if line.startswith("[WEB-CONTROL] emergency_saved "):
            saved.update(json.loads(line.partition("emergency_saved ")[2]))
            assert saved["path"]
            # File must already be fully readable when save completion is announced.
            saved["record"] = json.loads(Path(saved["path"]).read_text())
            events.append("saved")
        elif "emergency_disarmed" in line:
            events.append("disarmed")
        elif "emergency_save_failed" in line:
            events.append("save_failed")
        elif "emergency_ctrl_c" in line:
            events.append("ctrl_c_announced")

    emergency_stop.finish_emergency_stop(
        arm_backend=arm,
        hand_backend=hand,
        hand_driver=driver,
        hand_command=np.ones(11) * 42,
        directory=tmp_path,
        emit=emit,
        interrupt=lambda: events.append("SIGINT"),
    )
    return saved


def test_d_disarm_then_durable_json_then_ctrl_c_uses_boundary_feedback(tmp_path):
    events = []
    hardware = fake_hardware(events)
    saved = run_stop(tmp_path, events, hardware)
    record = saved["record"]
    # Both devices are refused in memory before any stop call; then each stop runs on its own
    # thread, the hand first by a short grace, so a blocked one never holds the other.
    assert events == [
        "sample_arm",
        "sample_hand",
        "arm_disable",
        "hand_disable",
        "hand_passive_stop",
        "arm_slow_stop",
        "disarmed",
        "saved",
        "ctrl_c_announced",
        "SIGINT",
    ]
    assert record["devices_stopped"] == {"hand": "ok", "arm": "ok", "errors": []}
    np.testing.assert_allclose(record["arm_joint_angles_rad"], hardware[3])
    np.testing.assert_allclose(record["hand_joint_angles_rad"], hardware[4])
    assert record["state17_rad"] == record["arm_joint_angles_rad"] + record["hand_joint_angles_rad"]
    assert record["hand_last_command_rad"] == [42.0] * 11
    assert record["unit"] == "rad"
    assert record["snapshot_complete"]
    assert len(record["hand_joint_names"]) == 11
    assert record["d_pressed_monotonic_ns"] <= record["d_disarmed_monotonic_ns"]
    assert not record["feedback"]["hand"]["physical_absolute_mapping_verified"]
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(("modes", "raw"), [((0,) * 11, None), ((7,) * 11, np.full(11, np.nan))])
def test_invalid_hand_feedback_is_explicit_and_never_replaced_by_command(tmp_path, modes, raw):
    events = []
    saved = run_stop(tmp_path, events, fake_hardware(events, modes=modes, raw=raw))
    record = saved["record"]
    assert record["hand_joint_angles_rad"] == [None] * 11
    assert record["hand_last_command_rad"] == [42.0] * 11
    assert not record["snapshot_complete"]
    assert any("hand_feedback" in error for error in record["errors"])
    assert events[-1] == "SIGINT"


def test_hand_disarm_error_does_not_skip_arm_disarm_snapshot_or_ctrl_c(tmp_path):
    events = []
    saved = run_stop(tmp_path, events, fake_hardware(events, hand_error=True))
    assert events.index("arm_disable") < events.index("hand_disable") < events.index("arm_slow_stop")
    assert "passive SDK failure" in saved["errors"][0]
    assert saved["record"]["devices_stopped"]["hand"] == "failed"
    assert saved["record"]["devices_stopped"]["arm"] == "ok"
    assert not saved["snapshot_complete"]
    assert events[-1] == "SIGINT"


def test_disk_failure_is_reported_and_does_not_prevent_shutdown(tmp_path, monkeypatch):
    events = []

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(emergency_stop, "_save_snapshot", fail)
    assert run_stop(tmp_path, events, fake_hardware(events)) == {}
    assert events[-4:] == ["disarmed", "save_failed", "ctrl_c_announced", "SIGINT"]


def test_snapshot_names_are_unique_and_do_not_overwrite(tmp_path):
    for _ in range(2):
        events = []
        run_stop(tmp_path, events, fake_hardware(events))
    assert len(list(tmp_path.glob("emergency_*.json"))) == 2


def test_stale_measurements_are_not_presented_as_d_time_angles(tmp_path):
    events = []
    hardware = fake_hardware(events)
    original_arm_read = hardware[0].joint_state
    original_hand_read = hardware[2].read_feedback

    def stale_arm():
        sample = original_arm_read()
        sample.received_monotonic_ns -= 1_000_000_000
        return sample

    def stale_hand():
        sample = original_hand_read()
        sample.received_monotonic_ns -= 1_000_000_000
        return sample

    hardware[0].joint_state = stale_arm
    hardware[2].read_feedback = stale_hand
    record = run_stop(tmp_path, events, hardware)["record"]
    assert record["arm_joint_angles_rad"] == [None] * 6
    assert record["hand_joint_angles_rad"] == [None] * 11
    assert not record["snapshot_complete"]
    assert len(record["errors"]) == 2
    assert events[-1] == "SIGINT"


def test_real_runner_handles_emergency_during_initialization(tmp_path, monkeypatch, capsys):
    from scripts.biyi_real import run_pi05_real

    previous = signal.getsignal(signal.SIGUSR1)
    previous_termination = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGHUP)}

    def interrupt_dependency_loading(avp_root):
        signal.raise_signal(signal.SIGUSR1)
        raise AssertionError("initialization must not resume")

    monkeypatch.setattr(run_pi05_real, "_bootstrap_import_paths", lambda root: None)
    monkeypatch.setattr(run_pi05_real, "_load_runtime_dependencies", interrupt_dependency_loading)
    run_pi05_real.main(
        [
            "--prompt",
            "test",
            "--head-serial",
            "head",
            "--wrist-serial",
            "wrist",
            "--camera-url",
            "http://127.0.0.1:7860",
            "--emergency-snapshot-dir",
            str(tmp_path),
        ]
    )
    output = capsys.readouterr().out
    assert output.index("emergency_disarmed") < output.index("emergency_saved ") < output.index("emergency_ctrl_c")
    record = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert not record["snapshot_complete"]  # No hardware connected yet; never invent 17 measured angles.
    assert record["state17_rad"] == [None] * 17
    assert signal.getsignal(signal.SIGUSR1) == previous
    # A termination signal ends the run the same way; the handlers are gone when the run is over.
    assert {number: signal.getsignal(number) for number in previous_termination} == previous_termination


def blocking_hardware(events, *, block):
    """One device's stop call never returns; the other's is recorded."""
    hardware = list(fake_hardware(events))
    never = threading.Event()

    if block == "hand":
        hardware[1].set_enabled = lambda enabled: events.append("hand_disable")
        hardware[2].stop = lambda: (events.append("hand_stop_entered"), never.wait())
    else:
        hardware[0].stop_smooth = lambda: (events.append("arm_stop_entered"), never.wait())
    return hardware


@pytest.mark.parametrize("block", ["hand", "arm"])
def test_a_stop_that_never_returns_is_unconfirmed_and_the_other_device_is_stopped(tmp_path, monkeypatch, block):
    # The production bound is seconds; the check only needs the mechanism.
    monkeypatch.setattr(emergency_stop, "HAND_STOP_GRACE_S", 0.05)
    monkeypatch.setattr(emergency_stop, "DEVICE_STOP_TIMEOUT_S", 0.2)
    events = []
    saved = run_stop(tmp_path, events, blocking_hardware(events, block=block))
    report = saved["record"]["devices_stopped"]
    assert "arm_disable" in events
    assert "disarmed" in events
    assert events[-1] == "SIGINT"
    if block == "hand":
        assert report["hand"] == emergency_stop.UNCONFIRMED
        assert report["arm"] == "ok"
        assert "arm_slow_stop" in events
        assert "hand_stop_entered" in events
        assert any("whether it stopped is unknown" in error for error in report["errors"])
    else:
        assert report["arm"] == emergency_stop.UNCONFIRMED
        assert report["hand"] == "ok"
        assert {"hand_disable", "hand_passive_stop", "arm_stop_entered"} <= set(events)
        assert any("whether it stopped is unknown" in error for error in report["errors"])
    # A stop that did not return is never reported as a clean stop, and the snapshot says so.
    assert not saved["record"]["snapshot_complete"]
    assert saved["record"]["devices_stopped"] is report


def test_feedback_that_does_not_return_in_time_is_recorded_as_missing_not_waited_for(tmp_path, monkeypatch):
    monkeypatch.setattr(emergency_stop, "SNAPSHOT_MAX_WAIT_S", 0.05)
    events = []
    hardware = list(fake_hardware(events))
    never = threading.Event()

    class Arm:
        # Its feedback read never returns: an SDK that stopped answering.
        enabled = True

        def joint_state(self):
            events.append("sample_arm")
            never.wait()

        def set_enabled(self, enabled):
            events.append("arm_disable")

        def stop_smooth(self):
            events.append("arm_slow_stop")
            return 0

    hardware[0] = Arm()
    saved = run_stop(tmp_path, events, hardware)
    assert "arm_slow_stop" in events
    assert events[-1] == "SIGINT"
    assert saved["record"]["arm_joint_angles_rad"] == [None] * 6
    assert any("did not return within" in error for error in saved["record"]["errors"])
    assert not saved["record"]["snapshot_complete"]


def test_a_repeated_button_press_during_the_stop_finds_the_signal_ignored(tmp_path, monkeypatch):
    events, handlers, seen = [], {}, {}

    class SignalLog:
        SIGUSR1, SIGINT, SIG_IGN = 10, 2, 1

        @staticmethod
        def signal(number, handler):
            handlers[number], previous = handler, handlers.get(number)
            return previous

        @staticmethod
        def raise_signal(number):
            events.append("SIGINT")

    handlers[10] = "the button handler"
    monkeypatch.setattr(emergency_stop, "signal", SignalLog)
    hardware = list(fake_hardware(events))
    disable = hardware[1].set_enabled

    def disable_and_look(enabled):
        seen["while_stopping"] = handlers[10]  # what a second press would run, while the hand stops
        return disable(enabled)

    hardware[1].set_enabled = disable_and_look
    saved = run_stop(tmp_path, events, hardware)
    assert seen == {"while_stopping": SignalLog.SIG_IGN}
    assert handlers[10] == "the button handler"  # back once the stop and the save are over
    assert events[-1] == "SIGINT"
    assert saved["record"]["devices_stopped"]["hand"] == "ok"
