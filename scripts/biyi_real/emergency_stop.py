"""D-disarm boundary snapshot, durable JSON, then a real SIGINT.

SG100 MODE_NULL feedback is not a measured absolute joint angle. Freeze the
MODE7 callback before disarming, and never substitute the command proxy for
missing measured feedback.
"""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
import json
import os
from pathlib import Path
import signal
import tempfile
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


class EmergencyStopRequested(BaseException):
    """Unwind the producer immediately, including input() and policy waits."""


def request_emergency_stop(_signum: int, _frame: Any) -> None:
    raise EmergencyStopRequested


def _angles(value: Any, size: int) -> list[float]:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"expected {size} finite absolute joint angles")
    return result.tolist()


def _freeze_feedback(arm_backend: Any, hand_driver: Any, hand_command: Any) -> dict:
    started = time.monotonic_ns()
    record = {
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


def _disarm_like_mujoco_d(arm_backend: Any, hand_backend: Any) -> list[str]:
    """Same operations/order as AVP-SG100 disarm_real_command_authority.

    Still attempt the arm disarm if the hand SDK reports an error.
    """
    errors = []
    if hand_backend is not None and hand_backend.enabled:
        try:
            hand_backend.set_enabled(False)
        except Exception as exc:
            errors.append(f"hand_disarm: {exc}")
    if arm_backend is not None and arm_backend.enabled:
        try:
            arm_backend.set_enabled(False)
        except Exception as exc:
            errors.append(f"arm_disarm: {exc}")
        try:
            result = arm_backend.stop_smooth()
            if result not in (None, 0):
                errors.append(f"arm_slow_stop: SDK returned {result}")
        except Exception as exc:
            errors.append(f"arm_slow_stop: {exc}")
    return errors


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
) -> None:
    """Freeze at D boundary, disarm, persist JSON, and only then raise Ctrl-C."""
    # Repeated button presses cannot interrupt disarming or the atomic write.
    previous = signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    try:
        record = _freeze_feedback(arm_backend, hand_driver, hand_command)
        record["errors"].extend(_disarm_like_mujoco_d(arm_backend, hand_backend))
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
    finally:
        signal.signal(signal.SIGUSR1, previous)
