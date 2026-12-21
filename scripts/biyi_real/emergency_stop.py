"""The machine's emergency stop: a bounded D-boundary snapshot, the motion stop of both devices each on
its own, durable JSON, then a real SIGINT.

Nothing that can wait comes before the devices' stop requests. The snapshot is read from the devices'
own caches within a bound. Motion is refused first, in memory, on both sides; then the hand's and the
arm's stops run in parallel, the hand first by a short grace as in AVP-SG100's teardown. A stop call
that has not returned is reported unconfirmed, never as stopped.

SG100 MODE_NULL feedback is not a measured absolute joint angle. Freeze the MODE7 callback before
disarming, and never substitute the command proxy for missing measured feedback.
"""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
import json
import os
from pathlib import Path
import signal
import tempfile
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np

DEFAULT_SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "data" / "emergency_stops"
HAND_JOINT_NAMES = (
    "thumb_j1",
    "thumb_j2",
    "thumb_j3",
    "index_j1",
    "index_j2",
    "index_j3",
    "middle_j1",
    "middle_j2",
    "little_j1",
    "little_j2",
    "little_j3",
)
# Engineering bounds, none of them validated on real hardware yet.
HAND_STOP_GRACE_S = 0.5  # the hand is stopped first; the arm's stop never waits for it longer than this
DEVICE_STOP_TIMEOUT_S = 5.0  # a stop call that has not returned by then is unconfirmed
SNAPSHOT_MAX_WAIT_S = 0.05  # the D-boundary sample; a read that does not return is recorded as missing
UNCONFIRMED = "unconfirmed"


class EmergencyStopRequested(BaseException):
    """Unwind the producer immediately, including input() and policy waits."""


# The signal that asked for the last emergency stop, as the handler received it.
LAST_SIGNAL = {"number": None, "name": None}


def request_emergency_stop(signum: int, _frame: Any) -> None:
    LAST_SIGNAL.update(number=int(signum), name=signal.Signals(signum).name)
    raise EmergencyStopRequested


def _angles(value: Any, size: int) -> list[float]:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"expected {size} finite absolute joint angles")
    return result.tolist()


def _empty_record() -> dict:
    return {
        "schema_version": 1,
        "event": "emergency_stop",
        "unit": "rad",
        "angle_type": "absolute_joint_position",
        "arm_joint_names": [f"joint_{index}" for index in range(1, 7)],
        "hand_joint_names": list(HAND_JOINT_NAMES),
        "arm_joint_angles_rad": [None] * 6,
        "hand_joint_angles_rad": [None] * 11,
        "hand_last_command_rad": None,
        "sources": {"arm": "RM65_measured_feedback", "hand": "SG100_MODE7_SDK_callback_rad"},
        "feedback": {"arm": {}, "hand": {}},
        "errors": [],
    }


def _freeze_feedback(arm_backend: Any, hand_driver: Any, hand_command: Any) -> dict:
    started = time.monotonic_ns()
    record = _empty_record()
    try:
        feedback = arm_backend.joint_state() if arm_backend is not None else None
        if feedback is None or not feedback.valid:
            raise ValueError("RM65 feedback unavailable or invalid")
        received = int(feedback.received_monotonic_ns)
        record["feedback"]["arm"] = {
            "received_monotonic_ns": received,
            "age_ms": (time.monotonic_ns() - received) / 1e6,
        }
        if not 0 <= time.monotonic_ns() - received <= 200_000_000:
            raise ValueError("RM65 feedback is stale (>200 ms) or has a future timestamp")
        record["arm_joint_angles_rad"] = _angles(feedback.q_rad, 6)
    except Exception as exc:
        record["errors"].append(f"arm_feedback: {exc}")

    try:
        # This polls the SDK's existing native callback cache, not the serial
        # device. Read it before hold_passive changes the returned joint modes.
        feedback = hand_driver.read_feedback() if hand_driver is not None else None
        if feedback is None:
            raise ValueError("SG100 feedback unavailable")
        modes = list(feedback.joint_modes) if feedback.joint_modes is not None else None
        received = int(feedback.received_monotonic_ns)
        record["feedback"]["hand"] = {
            "received_monotonic_ns": received,
            "age_ms": (time.monotonic_ns() - received) / 1e6,
            "joint_modes": modes,
            "feedback_domain": str(getattr(feedback, "feedback_domain", "unknown")),
            "canonical_valid": bool(getattr(feedback, "canonical_valid", False)),
            "physical_absolute_mapping_verified": bool(getattr(feedback, "canonical_valid", False)),
        }
        if not feedback.valid or modes != [7] * 11:
            raise ValueError("SG100 feedback is not a valid all-MODE7 joint-position sample")
        raw = getattr(feedback, "sdk_callback_positions_rad", None)
        if raw is None:
            raise ValueError("SG100 SDK callback angles unavailable")
        if not 0 <= time.monotonic_ns() - received <= 100_000_000:
            raise ValueError("SG100 feedback is stale (>100 ms) or has a future timestamp")
        record["hand_joint_angles_rad"] = _angles(raw, 11)
    except Exception as exc:
        record["errors"].append(f"hand_feedback: {exc}")

    if hand_command is not None:
        try:
            record["hand_last_command_rad"] = _angles(hand_command, 11)
        except Exception as exc:
            record["errors"].append(f"hand_command: {exc}")
    record["state17_rad"] = record["arm_joint_angles_rad"] + record["hand_joint_angles_rad"]
    record["capture_started_monotonic_ns"] = started
    record["d_pressed_monotonic_ns"] = time.monotonic_ns()
    record["d_pressed_at"] = datetime.now(timezone.utc).isoformat()
    record["snapshot_complete"] = not record["errors"]
    return record


def _bounded(function, timeout_s, *args, **kwargs):
    """``(True, function(*args))``, ``(False, exc)``, or None when it has not returned within the bound.

    The call goes on in a daemon thread of its own: nothing waits for it.
    """
    outcome = []

    def run():
        try:
            outcome.append((True, function(*args, **kwargs)))
        except BaseException as exc:
            outcome.append((False, exc))

    thread = threading.Thread(target=run, name="emergency-bounded", daemon=True)
    thread.start()
    thread.join(timeout_s)
    return outcome[0] if outcome else None


def freeze_feedback(arm_backend: Any, hand_driver: Any, hand_command: Any) -> dict:
    """The D-boundary sample, from the devices' caches, within ``SNAPSHOT_MAX_WAIT_S``.

    A read that does not return in time is recorded as missing: the stop never waits for a sample.
    """
    outcome = _bounded(_freeze_feedback, SNAPSHOT_MAX_WAIT_S, arm_backend, hand_driver, hand_command)
    if outcome is None:
        record = _empty_record()
        record["errors"].append(f"snapshot: the devices' feedback did not return within {SNAPSHOT_MAX_WAIT_S:g} s")
        record["capture_started_monotonic_ns"] = record["d_pressed_monotonic_ns"] = time.monotonic_ns()
        record["d_pressed_at"] = datetime.now(timezone.utc).isoformat()
        return record
    ok, value = outcome
    if ok:
        return value
    record = _empty_record()
    record["errors"].append(f"snapshot: {value}")
    return record


def _run_steps(steps) -> tuple[str, list[str], list[BaseException]]:
    """Every step of one device's stop, each on its own: one raising never skips the next."""
    errors: list[str] = []
    failures: list[BaseException] = []
    for name, call in steps:
        try:
            call()
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            failures.append(exc)
    return ("failed" if failures else "ok"), errors, failures


def _arm_slow_stop(arm_backend) -> None:
    code = arm_backend.stop_smooth()
    if code not in (None, 0):
        raise RuntimeError(f"slow stop returned {code}")


def stop_devices(arm_backend, hand_backend, hand_driver, emit=print) -> tuple[dict, list[BaseException]]:
    """The motion stop of both devices, each on its own. Returns the report and what failed.

    1. Motion is refused from here on, before any device call: in memory on both sides. The arm's
       sender stops streaming on that flag; the hand's backend takes no command.
    2. The hand's stop and the arm's stop each run in a thread of their own. The hand goes first, as
       in AVP-SG100's teardown, by ``HAND_STOP_GRACE_S``; then the arm's stop starts whatever became
       of the hand's. A stop that has not returned within ``DEVICE_STOP_TIMEOUT_S`` is ``unconfirmed``:
       whether that device stands still is then unknown, and the report says so.

    The report is what these calls returned. It is not evidence that either device stands still.
    """
    report: dict = {"hand": "not_connected", "arm": "not_connected", "errors": []}
    failures: list[BaseException] = []
    hand_results: list[tuple[str, list[str], list[BaseException]]] = []
    arm_results: list[tuple[str, list[str], list[BaseException]]] = []

    # 1. Refuse motion, in memory.
    if hand_driver is not None and hand_backend is not None:
        inhibit = getattr(hand_backend, "inhibit", None)
        if callable(inhibit):
            inhibit()
    arm_disabled = True
    if arm_backend is not None:
        report["arm"] = "ok"
        set_enabled = getattr(arm_backend, "set_enabled", None)
        if callable(set_enabled):
            try:
                set_enabled(False)  # memory only on the real backend: its sender stops streaming
            except Exception as exc:
                arm_disabled = False
                report["arm"] = "failed"
                report["errors"].append(f"arm disable: {exc}")
                failures.append(exc)

    # 2. The stop requests.
    def stop_hand():
        steps = []
        if hand_backend is not None:
            # The real backend holds the hand passively here; the next step asks the driver again.
            steps.append(("hand disable", lambda: hand_backend.set_enabled(False)))
        steps.append(("hand passive hold", lambda: hand_driver.stop()))
        hand_results.append(_run_steps(steps))

    def stop_arm():
        arm_results.append(_run_steps([("arm slow stop", lambda: _arm_slow_stop(arm_backend))]))

    hand_thread = arm_thread = None
    if hand_driver is not None:
        report["hand"] = "ok"
        hand_thread = threading.Thread(target=stop_hand, name="hand-stop", daemon=True)
        hand_thread.start()
    if arm_backend is not None:
        arm_thread = threading.Thread(target=stop_arm, name="arm-stop", daemon=True)
    if hand_thread is not None:
        hand_thread.join(HAND_STOP_GRACE_S)
    if arm_thread is not None:
        arm_thread.start()

    for side, thread, results in (("hand", hand_thread, hand_results), ("arm", arm_thread, arm_results)):
        if thread is None:
            continue
        thread.join(DEVICE_STOP_TIMEOUT_S)
        if thread.is_alive():
            report[side] = UNCONFIRMED
            problem = f"{side}: the stop call did not return within {DEVICE_STOP_TIMEOUT_S:g} s; whether it stopped is unknown"
            report["errors"].append(problem)
            failures.append(RuntimeError(problem))
            continue
        status, errors, raised = results[0]
        if status == "failed" or (side == "arm" and not arm_disabled):
            report[side] = "failed"
        report["errors"].extend(errors)
        failures.extend(raised)
    if emit is not None:
        emit("[WEB-CONTROL] devices_stopped " + json.dumps(report, ensure_ascii=False), flush=True)
    return report, failures


def _save_snapshot(directory: Path, record: dict) -> Path:
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    destination = directory / f"emergency_{stamp}_{uuid4().hex[:8]}.json"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump(record, output, ensure_ascii=False, allow_nan=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def finish_emergency_stop(
    *,
    arm_backend: Any,
    hand_backend: Any,
    hand_driver: Any,
    hand_command: Any,
    directory: Path = DEFAULT_SNAPSHOT_DIR,
    emit: Any = print,
    interrupt: Any = None,
    on_stopped: Any = None,
) -> dict:
    """The D-boundary sample, the devices' stop, the durable JSON, and only then a Ctrl-C.

    ``on_stopped(report, failures)`` is told what the devices' stop said as soon as it returned.
    The Ctrl-C that ends this handler raises out of it, so a caller that needs the report gets it
    from there, never from a return value.
    """
    # Repeated button presses cannot interrupt the stop or the atomic write.
    previous = signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    try:
        record = freeze_feedback(arm_backend, hand_driver, hand_command)
        report, failures = stop_devices(arm_backend, hand_backend, hand_driver, emit=emit)
        if on_stopped is not None:
            on_stopped(report, failures)
        record["devices_stopped"] = report
        record["requested_by"] = dict(LAST_SIGNAL)  # the button (SIGUSR1) or a termination signal
        record["errors"].extend(report["errors"])
        record["d_disarmed_monotonic_ns"] = time.monotonic_ns()
        record["snapshot_complete"] = not record["errors"]
        emit("[WEB-CONTROL] emergency_disarmed", flush=True)
        try:
            path = _save_snapshot(Path(directory), record)
            emit(
                "[WEB-CONTROL] emergency_saved "
                + json.dumps(
                    {
                        "path": str(path),
                        "snapshot_complete": record["snapshot_complete"],
                        "errors": record["errors"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        except Exception as exc:
            emit(
                "[WEB-CONTROL] emergency_save_failed " + json.dumps({"error": str(exc)}, ensure_ascii=False), flush=True
            )
        emit("[WEB-CONTROL] emergency_ctrl_c", flush=True)
        if interrupt is None:
            signal.raise_signal(signal.SIGINT)
        else:
            interrupt()
        return record
    finally:
        signal.signal(signal.SIGUSR1, previous)
