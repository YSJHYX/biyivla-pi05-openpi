"""Execute pi05/g05 physical 17D action chunks on RM65 + SG100 hardware.

The policy server stays in its OpenPI or TestVLA environment. This client runs in the
AVP-SG100 environment and imports its already-validated hardware backends.
It accepts either the standard or RTC server; RTC is detected from server
metadata and uses asynchronous prefix alignment automatically.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

import numpy as np

from scripts.biyi_real import hand_hold
from scripts.biyi_real import runtime
from scripts.biyi_real.checkpoint_hand_backend import CheckpointSG100Backend
from scripts.biyi_real.emergency_stop import DEFAULT_SNAPSHOT_DIR
from scripts.biyi_real.emergency_stop import DEVICE_STOP_TIMEOUT_S
from scripts.biyi_real.emergency_stop import EmergencyStopRequested
from scripts.biyi_real.emergency_stop import finish_emergency_stop
from scripts.biyi_real.emergency_stop import request_emergency_stop
from scripts.biyi_real.emergency_stop import stop_devices

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AVP_ROOT = Path("/home/khan/AVP-SG100")
CONTROL_HZ = 30.0

# Identical to run_avp_arm_hand_sim.py's verified dual-hardware startup.
REAL_STARTUP_ARM_Q_RAD = np.deg2rad(
    np.array(
        [2.867, -105.170, 123.329, -10.844, -95.298, -73.636],
        dtype=np.float64,
    )
)
REAL_STARTUP_ARM_SPEED_PERCENT = 25
# Grasp mode keys of the G7 session; g7_dagger checks them against the session's own table.
DAGGER_MODE_KEYS = ("1", "2", "3", "5", "6")
CLOSURE_SOURCES = ("index_flexion", "aperture")
# The RM65 enable check, each observed sample and the sender's feedback watchdog share this limit.
ARM_FEEDBACK_MAX_AGE_NS = 200_000_000
# One bound over the whole recording wrap-up of the cleanup, after the devices were stopped and
# released. It covers the recorder's writer, the RAW archive and the media drain, each of which has
# a smaller bound of its own; a wrap-up that has not ended by then is left as it is.
RECORDING_WRAPUP_TIMEOUT_S = 170.0
_NOT_READ = object()  # a device sample the caller has not read
DAGGER_ONLY_ARGUMENTS = (
    "glove_port",
    "aperture_neutral_mm",
    "aperture_active_mm",
    "dagger_socket",
    "dagger_raw",
    "closure_source",
    "closure_calibration",
    "closure_evidence",
    "dagger_mode",
)


# 推理中腕部相机视角方向与 HF 仓库内腕部相机数据方向相同。The wrist images in the HF dataset are the
# camera's frames turned 180 degrees when they were exported (the camera's fixed mounting
# correction, the exporter's camera transform), so at inference the live wrist frame is turned the
# same 180 degrees before the policy sees it. The user confirmed the difference on the real robot and
# decided this on 2026-12-17. It is the policy's input only: the RAW archive and every export keep the
# camera's own frame and apply the export's turn as before. --wrist-input-rotation-deg 0 shows the
# policy the frame as the camera gives it.
WRIST_INPUT_ROTATION_DEG = 180


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run pi05/g05 17D checkpoint actions on RM65 + SG100 (arm joint radians; hand SG100 SDK-user radians)."
        )
    )
    parser.add_argument("--prompt", required=True, help="Task instruction sent to the selected policy")
    parser.add_argument("--head-serial", required=True, help="D455 serial number")
    parser.add_argument("--wrist-serial", required=True, help="D405 serial number")
    parser.add_argument(
        "--camera-url",
        default=None,
        help="Optional local BiyiVLA dashboard URL; reuse its RGB capture instead of opening RealSense again",
    )
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument(
        "--emergency-snapshot-dir",
        type=Path,
        default=DEFAULT_SNAPSHOT_DIR,
        help="Directory for D-disarm joint-angle JSON snapshots",
    )
    parser.add_argument("--avp-root", type=Path, default=DEFAULT_AVP_ROOT)
    parser.add_argument("--arm-ip", default="192.168.1.18")
    parser.add_argument("--arm-port", type=int, default=8080)
    parser.add_argument("--hand-port", default="/dev/ttyUSB0")
    parser.add_argument("--hand-baudrate", type=int, default=1_000_000)
    parser.add_argument(
        "--hand-sdk-dir",
        type=Path,
        default=None,
        help="SG100 SDK root; default uses AVP-SG100's normal lookup",
    )
    parser.add_argument(
        "--open-loop-horizon",
        type=int,
        default=8,
        help="Execute this many rows from each installed chunk before starting the next async request",
    )
    parser.add_argument(
        "--wrist-input-rotation-deg",
        type=int,
        choices=(0, 90, 180, 270),
        default=WRIST_INPUT_ROTATION_DEG,
        help=(
            "Turn the wrist camera's frame clockwise by this many degrees before it is shown to the "
            f"policy. The default, {WRIST_INPUT_ROTATION_DEG}, is the way round the HF dataset's wrist "
            "images were exported; 0 is the frame as the camera gives it"
        ),
    )
    parser.add_argument(
        "--hand-hold",
        dest="hand_hold",
        action="store_true",
        help="(default for pi05) Snap thumb_j2/index_j2 to the demonstrated grasp preset and keep them until the policy "
        "commands an open hand",
    )
    parser.add_argument(
        "--no-hand-hold",
        dest="hand_hold",
        action="store_false",
        help="Send the policy's hand targets unchanged",
    )
    parser.set_defaults(hand_hold=True)
    parser.add_argument(
        "--hand-hold-release-ticks",
        type=int,
        default=hand_hold.DEFAULT_RELEASE_TICKS,
        help="Open-hand rows (in the plan or executed) needed before the hand hold releases",
    )
    parser.add_argument(
        "--max-control-steps",
        type=int,
        default=0,
        help="Stop after N 30 Hz ticks; 0 runs until Ctrl-C",
    )
    parser.add_argument(
        "--station-lock",
        action="store_true",
        help="Take the station motion interlock for this run (the station owner's explicit choice: "
        "another sender, a reboot and a released hand are then checked before motion)",
    )
    parser.add_argument(
        "--no-station-lock",
        action="store_true",
        help="Accepted and ignored: the motion interlock is off by default; keep older start " "commands working",
    )
    # Live G7 hand takeover. Described here so that parsing never needs the AVP-SG100 package;
    # scripts/biyi_real/g7_dagger.py, loaded only when --g7-dagger is given, checks them.
    group = parser.add_argument_group("live G7 hand takeover", "Off unless --g7-dagger is given")
    group.add_argument(
        "--g7-dagger",
        action="store_true",
        help="Let a G7 glove take over the SG100 hand from the console and record the episode",
    )
    group.add_argument("--glove-port", help="G7 serial port, separate from --hand-port")
    group.add_argument(
        "--glove-sdk-dir",
        type=Path,
        default=Path(os.environ.get("G7_SDK_DIR", str(Path.home() / "G7_sdk_1.2.8.7_linux_x86_64"))),
        help="G7 SDK directory (default: $G7_SDK_DIR or ~/G7_sdk_1.2.8.7_linux_x86_64)",
    )
    group.add_argument("--glove-baudrate", type=int, default=921600)
    group.add_argument(
        "--closure-source",
        choices=CLOSURE_SOURCES,
        default=None,
        help="Where the human's closure comes from (default index_flexion, the calibrated AVP "
        "feature; aperture, the thumb tip - index tip distance, is an explicit choice)",
    )
    group.add_argument(
        "--closure-calibration",
        type=Path,
        default=None,
        help="Calibration of the closure feature for this hand; default uses AVP-SG100's own",
    )
    group.add_argument(
        "--closure-evidence",
        type=Path,
        help="Record that the closure source is calibrated for this hand (make_closure_evidence.py); "
        "without it no takeover starts",
    )
    group.add_argument("--aperture-neutral-mm", type=float, help="Thumb tip - index tip distance of the open hand")
    group.add_argument("--aperture-active-mm", type=float, help="The same for the pinched hand")
    group.add_argument(
        "--dagger-mode",
        choices=DAGGER_MODE_KEYS,
        default=None,
        help="The grasp mode a takeover starts in when no trusted mode source gives one: the operator's "
        "configured mode (1 FREE, 2 HAND, 3 CLAW, 5 PINCH, 6 TWO_FINGER; the AVP grasp shapes, not "
        "SG100's MODE7). With neither this nor a mode the policy server forwards, a run on a "
        "terminal is asked once before the robot is enabled and a run without a terminal is refused",
    )
    group.add_argument("--dagger-socket", type=Path, help="Private Unix socket for the console; must not exist")
    group.add_argument("--dagger-raw", type=Path, help="Directory the takeover episodes are recorded under")
    return parser


def _avp_package(avp_root: Path) -> Path:
    avp_root = avp_root.expanduser().resolve()
    package = avp_root / "sg100_teleop"
    if not (package / "__init__.py").is_file():
        raise FileNotFoundError(f"AVP-SG100 package not found under {avp_root}")
    return package


def _foreign_avp_modules(package: Path) -> list[str]:
    """Loaded sg100_teleop modules that did not come from this checkout, by name and origin."""
    foreign = []
    for name, module in list(sys.modules.items()):
        if name != "sg100_teleop" and not name.startswith("sg100_teleop."):
            continue
        origin = getattr(module, "__file__", None)
        if origin is None or not Path(origin).resolve().is_relative_to(package):
            foreign.append(f"{name} from {origin or 'a namespace package'}")
    return foreign


def _assert_avp_checkout(avp_root: Path) -> None:
    """The sg100_teleop this process uses is the checkout --avp-root named, and nothing else."""
    package = _avp_package(avp_root)
    foreign = _foreign_avp_modules(package)
    if foreign:
        raise RuntimeError(
            "sg100_teleop is loaded from another checkout than --avp-root "
            f"{package.parent}: {'; '.join(foreign)}. Two AVP-SG100 versions are not mixed in one run."
        )
    sg100_teleop = sys.modules.get("sg100_teleop")
    if sg100_teleop is None or not Path(sg100_teleop.__file__).resolve().is_relative_to(package):
        raise RuntimeError(f"sg100_teleop was not imported from {package.parent}")


def _bootstrap_import_paths(avp_root: Path) -> None:
    """Put the AVP-SG100 checkout ``--avp-root`` names first, and refuse to run on another.

    This runs before any argument check that needs sg100_teleop. A package of that name already
    loaded from somewhere else is another checkout: it is refused, never used in its place.
    """
    package = _avp_package(avp_root)
    foreign = _foreign_avp_modules(package)
    if foreign:
        raise RuntimeError(
            "sg100_teleop is already loaded from another checkout than --avp-root "
            f"{package.parent}: {'; '.join(foreign)}. Two AVP-SG100 versions are not mixed in one run."
        )
    openpi_client_src = REPO_ROOT / "packages" / "openpi-client" / "src"
    for path in (openpi_client_src, package.parent):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def _load_runtime_dependencies(avp_root: Path = DEFAULT_AVP_ROOT) -> dict[str, Any]:
    try:
        from openpi_client import image_tools
        from openpi_client import websocket_client_policy
    except ImportError as exc:
        raise RuntimeError(
            "The robot environment needs the small openpi-client runtime dependencies. "
            "Install scripts/biyi_real/requirements.txt in the AVP-SG100 environment."
        ) from exc

    from sg100_teleop.camera.realsense_camera import RealSenseCamera
    from sg100_teleop.robot.rm65_real import RM65RealBackend
    from sg100_teleop.robot.sg100_sdk_driver import SG100SDKDriver

    # What was imported is what --avp-root named, module by module.
    _assert_avp_checkout(avp_root)
    return {
        "image_tools": image_tools,
        "WebsocketClientPolicy": websocket_client_policy.WebsocketClientPolicy,
        "RealSenseCamera": RealSenseCamera,
        "RM65RealBackend": RM65RealBackend,
        "SG100SDKDriver": SG100SDKDriver,
    }


def _validate_args(args: argparse.Namespace) -> None:
    if not 1 <= args.open_loop_horizon <= 511:
        raise ValueError("--open-loop-horizon must be in [1,511]; server metadata sets the actual maximum")
    if args.max_control_steps < 0:
        raise ValueError("--max-control-steps must be >= 0")
    if args.hand_hold_release_ticks < 1:
        raise ValueError("--hand-hold-release-ticks must be >= 1")
    if not args.prompt.strip():
        raise ValueError("--prompt must not be empty")
    if not args.g7_dagger:
        for name in DAGGER_ONLY_ARGUMENTS:
            if getattr(args, name) is not None:
                raise ValueError(f"--{name.replace('_', '-')} needs --g7-dagger")
        return
    from scripts.biyi_real import g7_dagger

    if args.closure_source is None:
        args.closure_source = "index_flexion"
    g7_dagger.validate_arguments(args)


def declared_grasp_mode(metadata: dict[str, Any]) -> str | None:
    """The grasp mode the operator declared for the policy, as the policy server forwards it, or None.

    A declaration (the console's --policy-grasp-mode), and nothing more: the policy gives 17D
    actions and reports no grasp mode of its own. The G7 runner takes a trusted mode reading over it
    when one stands; without one it is the second of the operator's configured modes a takeover may
    start on, after --dagger-mode (scripts/biyi_real/grasp_mode_source.py, the user's requirement of
    2026-12-17).
    """
    mode = metadata.get("declared_grasp_mode")
    if mode is None:
        return None
    if mode not in DAGGER_MODE_KEYS:
        raise ValueError(f"Server declared_grasp_mode must be one of {DAGGER_MODE_KEYS}, got {mode!r}")
    return str(mode)


DAGGER_MODE_NAMES = {"1": "FREE", "2": "HAND", "3": "CLAW", "5": "PINCH", "6": "TWO_FINGER"}
NO_DAGGER_MODE_HINT = (
    "--g7-dagger needs the grasp mode a takeover starts in: pass --dagger-mode {" + ", ".join(DAGGER_MODE_KEYS) + "} "
    "(5 is the motor task's pinch; the AVP grasp shapes, not SG100's MODE7), or choose the mode on the console "
    "(its --dagger-mode, or --policy-grasp-mode)"
)


def choose_dagger_mode(args: argparse.Namespace, metadata: dict[str, Any], *, interactive: bool, ask=input) -> None:
    """Settle the grasp mode a takeover of this run starts in, once, while the task is prepared.

    A trusted mode reading, when a source gives one, decides at the takeover itself. This is the
    operator's configured mode for when none does, in the order the product asks for: ``--dagger-mode``,
    then the mode the policy server forwards of the console's (``declared_grasp_mode``). With neither,
    no mode is chosen on the operator's behalf: a run that has a terminal is asked here, once, before
    any device is connected -- never in the control loop, where nothing may wait for a person -- and a
    run without one (started by the console, or by a script) is refused now, with the hint, instead of
    blocking after the robot runs or guessing a mode. FREE is taken only when the operator names it.
    """
    if not args.g7_dagger or args.dagger_mode is not None or declared_grasp_mode(metadata) is not None:
        return
    if not interactive:
        raise ValueError(NO_DAGGER_MODE_HINT)
    print("[G7-DAGGER] no grasp mode is configured for the takeover and no trusted source gives one.")
    for _ in range(3):
        answer = str(
            ask(
                "G7 接管模式（AVP 抓握形态，不是 SG100 的 MODE7）: 1 自由 FREE, 2 全握 HAND, 3 三指 CLAW, "
                "5 捏取 PINCH（电机任务）, 6 双指 TWO_FINGER; 回车退出: "
            )
        ).strip()
        if answer in DAGGER_MODE_KEYS:
            args.dagger_mode = answer
            print(
                f"[G7-DAGGER] takeover mode {answer} ({DAGGER_MODE_NAMES[answer]}), chosen by the operator", flush=True
            )
            return
        print("[G7-DAGGER] not a grasp mode; answer with one digit of 1, 2, 3, 5 or 6")
    raise ValueError(NO_DAGGER_MODE_HINT)


def validate_server_metadata(metadata: dict[str, Any]) -> bool:
    family = metadata.get("model_family", "pi05")
    if family not in ("pi05", "g05"):
        raise ValueError(f"Unexpected model_family: {family!r}")
    action_horizon = metadata.get("action_horizon")
    if family == "pi05" and action_horizon is not None and int(action_horizon) != runtime.ACTION_HORIZON:
        raise ValueError(f"Server action_horizon must be 50, got {action_horizon}")
    if family == "g05" and (action_horizon is None or not 2 <= int(action_horizon) <= 512):
        raise ValueError(f"g05 Server action_horizon must be in [2,512], got {action_horizon}")
    physical_dim = metadata.get("physical_action_dim")
    if physical_dim is not None and int(physical_dim) != runtime.ACTION_DIM:
        raise ValueError(f"Server physical_action_dim must be 17, got {physical_dim}")
    contract = metadata.get("observation_contract")
    if contract is not None and contract != "BIYIVLA-PI05-OPENPI":
        raise ValueError(f"Unexpected observation contract: {contract!r}")
    if family == "g05" and metadata.get("rtc"):
        raise ValueError("g05 must not advertise pi05 prefix-guidance RTC")
    return bool(metadata.get("rtc", False))


def _make_startup_hand_q() -> np.ndarray:
    q = np.zeros(runtime.HAND_DIM, dtype=np.float64)
    # Checkpoint hand order: thumb_j1, thumb_j2, thumb_j3, index_j1,
    # index_j2, index_j3, middle_j1, middle_j2, little_j1, little_j2,
    # little_j3.  Values are SG100 SDK-user radians.
    q[1] = np.deg2rad(-31.0)
    return q


def _part(problems, **fields):
    """One device as its checks found it: each problem by name, whether any stands, and which."""
    return dict(fields, ok=all(problems.values()), failed=[name for name, stands in problems.items() if not stands])


def _arm_health(backend, clock, state=_NOT_READ, *, before_enable=False):
    """The RM65 as its checks found it.

    ``state`` is the sample the tick's observation was built from when the caller has it: the health
    is then that of the very sample the policy was shown, and its own receive time is its age. Without
    it the backend's cache is read here, once.
    """
    if not before_enable and getattr(backend, "offline_simulation", False):
        return {"ok": True, "failed": [], "simulated": True, "feedback_received_ns": None}
    if state is _NOT_READ:
        state = backend.joint_state() if backend is not None else None
    now_ns = clock()  # after the read: a sample can be newer than a time taken before it
    received = getattr(state, "received_monotonic_ns", None) if state is not None else None
    q = getattr(state, "q_rad", None) if state is not None else None
    try:
        finite = (
            q is not None
            and np.asarray(q, dtype=np.float64).shape == (runtime.ARM_DIM,)
            and bool(np.isfinite(np.asarray(q, dtype=np.float64)).all())
        )
    except (TypeError, ValueError):
        finite = False
    age = None if received is None else now_ns - int(received)
    controller_error = getattr(state, "controller_error", None) if state is not None else None
    enabled = getattr(backend, "enabled", None)
    enable_check = {"RM65 already enabled": enabled is False} if before_enable else {"RM65 not enabled": bool(enabled)}
    return _part(
        {
            "RM65 feedback invalid": state is not None and bool(getattr(state, "valid", False)),
            "RM65 feedback not finite 6D": finite,
            "RM65 feedback stale": age is not None and 0 <= age <= ARM_FEEDBACK_MAX_AGE_NS,
            "RM65 controller error": controller_error == 0,
            **enable_check,
            "RM65 sender thread down": getattr(backend, "sender_alive", False) is True,
        },
        simulated=False,
        feedback_received_ns=None if received is None else int(received),
        feedback_age_ns=age,
        controller_error=controller_error,
    )


def _enable_streaming(arm_backend, hand_backend, dagger) -> None:
    """Prime the 100 Hz sender after operator confirmation, before either device is enabled."""
    feedback = arm_backend.joint_state()
    health = _arm_health(arm_backend, time.monotonic_ns, feedback, before_enable=True)
    if not health["ok"]:
        raise RuntimeError(f"RM65 enable refused: {', '.join(health['failed'])}")

    # The sender can run before the 30 Hz loop finishes its first camera read. Hold the
    # measured pose in the target buffer. Policy tick IDs start at 0, including for DAgger.
    arm_backend.send_joint_target(np.asarray(feedback.q_rad, dtype=np.float64).copy(), command_bundle_id=-1)
    hand_backend.set_enabled(True)
    if dagger is not None:
        dagger.start_arm_watchdog()
    arm_backend.set_enabled(True)


def _hand_health(backend, clock, feedback=_NOT_READ):
    """What the checkpoint hand backend checks before it sends, read without sending.

    ``feedback`` is the sample the tick's observation was built from when the hand state came from a
    measurement; without it (the hand state is the command proxy) the driver's cache is read here,
    once, and that one sample is judged.
    """
    if getattr(backend, "offline_simulation", False):
        return {"ok": True, "failed": [], "simulated": True}
    driver = getattr(backend, "driver", None)
    if feedback is _NOT_READ:
        feedback = None
        read = getattr(driver, "read_feedback", None)
        if callable(read):
            try:
                feedback = read()
            except Exception:
                feedback = None
    now_ns = clock()  # after the read: a sample can be newer than a time taken before it
    received = getattr(feedback, "received_monotonic_ns", None) if feedback is not None else None
    modes = getattr(feedback, "joint_modes", None) if feedback is not None else None
    stall = int(getattr(backend, "feedback_stall_ns", 100_000_000))
    try:
        diagnostics = driver.diagnostics if driver is not None else {}
        work_mode = int(diagnostics.get("vendor_work_mode", 0)) if isinstance(diagnostics, dict) else 0
    except Exception:
        work_mode = None
    return _part(
        {
            "hand backend not enabled": bool(getattr(backend, "enabled", False)),
            "hand not anchored": bool(getattr(backend, "anchored", False)),
            "hand estopped": not bool(getattr(backend, "estopped", False)),
            "hand driver fault or serial closed": (
                getattr(driver, "fault_active", True) is False and getattr(driver, "serial_open", False) is True
            ),
            "hand feedback invalid": feedback is not None and bool(getattr(feedback, "valid", False)),
            "hand feedback stale": received is not None and 0 <= now_ns - int(received) <= stall,
            "hand joints not all MODE7": tuple(modes or ()) == (7,) * runtime.HAND_DIM,
            "hand not in realtime mode": work_mode == 0,
        },
        simulated=False,
        feedback_received_ns=None if received is None else int(received),
    )


def _device_health(
    arm_backend, hand_backend, clock=time.monotonic_ns, *, arm_feedback=_NOT_READ, hand_feedback=_NOT_READ
):
    """What a tick may rely on, read from the devices themselves: the RM65's measured feedback and
    its own receive time, validity, controller error, enable state and sender thread; the hand's
    backend and driver state.

    ``arm_feedback`` and ``hand_feedback`` are the samples the tick's observation was built from: the
    pose, its time, its validity and the controller error are then those of one sample, the one the
    policy was shown. The tick's time never stands in for a measurement's, and a device that does not
    answer is not healthy. The policy's own path does not use this."""
    parts = {
        "arm": _arm_health(arm_backend, clock, arm_feedback),
        "hand": _hand_health(hand_backend, clock, hand_feedback),
    }
    reasons = [f"{name}: {', '.join(part['failed'])}" for name, part in parts.items() if part["failed"]]
    return dict(parts, healthy=not reasons, reason=None if not reasons else "; ".join(reasons))


def _make_observation(
    *,
    arm_backend: Any,
    hand_state_proxy: np.ndarray,
    head_camera: Any,
    wrist_camera: Any,
    image_tools: Any,
    prompt: str,
    resize_images: bool = True,
    hand_driver: Any = None,
    hand_state_source: str = "checkpoint_command_proxy",
    include_offline_frames: bool = False,
    hand_state_stamp: int | None = None,
    wrist_rotation_deg: int = WRIST_INPUT_ROTATION_DEG,
) -> tuple[dict[str, Any], str]:
    now_ns = time.monotonic_ns()
    arm_feedback = arm_backend.joint_state()
    if arm_feedback is None or not arm_feedback.valid:
        raise RuntimeError("RM65 measured joint feedback is unavailable")
    arm_q = np.asarray(arm_feedback.q_rad, dtype=np.float64)
    if arm_q.shape != (runtime.ARM_DIM,) or not np.all(np.isfinite(arm_q)):
        raise RuntimeError("RM65 measured joint feedback is not finite 6D")

    hand_source = "checkpoint_command_proxy"
    hand_q = np.asarray(hand_state_proxy, dtype=np.float64)
    hand_feedback = None  # the measured hand sample, when the hand state came from one
    if hand_state_source == "sdk_mode7_feedback":
        feedback = hand_driver.read_feedback() if hand_driver is not None else None
        if feedback is None or not feedback.valid or tuple(feedback.joint_modes or ()) != (7,) * 11:
            raise RuntimeError("g05 requires valid SG100 MODE7 measured SDK-user feedback")
        if not 0 <= time.monotonic_ns() - int(feedback.received_monotonic_ns) <= 100_000_000:
            raise RuntimeError("g05 SG100 measured feedback is stale")
        hand_q = np.asarray(feedback.sdk_callback_positions_rad, dtype=np.float64)
        if hand_q.shape != (11,) or not np.all(np.isfinite(hand_q)):
            raise RuntimeError("g05 SG100 measured feedback is not finite 11D")
        hand_source = "sdk_mode7_feedback"
        hand_feedback = feedback
    elif hand_state_source != "checkpoint_command_proxy":
        raise ValueError(f"Unsupported hand_state_source: {hand_state_source!r}")

    head = head_camera.latest_before(now_ns)
    wrist = wrist_camera.latest_before(now_ns)
    if head is None or wrist is None:
        raise RuntimeError("D455/D405 RGB frames are not available at the observation timestamp")

    state = np.concatenate([arm_q, hand_q]).astype(np.float32, copy=False)
    # 推理中腕部相机视角方向与 HF 仓库内腕部相机数据方向相同：the HF dataset's wrist images are the
    # camera's frames turned 180 degrees at export (its fixed mounting correction), so the policy is
    # shown the live wrist frame turned the same way (WRIST_INPUT_ROTATION_DEG). Only what the policy
    # is shown: the camera's own frame, kept below for the recorder, is what the archive gets.
    wrist_image = _turned(wrist.color_rgb, wrist_rotation_deg)
    observation = {
        "state": state,
        "images": {
            # Client-side resize is the same helper used by official OpenPI
            # examples and avoids sending two full 640x480 frames.
            "head": image_tools.resize_with_pad(head.color_rgb, 224, 224) if resize_images else head.color_rgb.copy(),
            "wrist": image_tools.resize_with_pad(wrist_image, 224, 224) if resize_images else wrist_image.copy(),
        },
        "prompt": prompt,
    }
    if include_offline_frames:
        # When this observation was built, by the loop's clock: what a request's own time is.
        observation["_offline_observation_ns"] = now_ns
        observation["_offline_camera_frames"] = (head, wrist)
        # Which camera each frame came from: a shared camera service's frames carry their serial, a
        # directly attached camera's do not, and its camera object does.
        observation["_offline_camera_serials"] = tuple(
            getattr(frame, "serial", None) or getattr(camera, "serial", None)
            for frame, camera in ((head, head_camera), (wrist, wrist_camera))
        )
        # When the measured arm state the policy is shown had arrived, and when its hand state (the
        # backend's last acknowledged command) was established; the DAgger recorder keeps both.
        observation["_offline_arm_state_stamp"] = getattr(arm_feedback, "received_monotonic_ns", None)
        observation["_offline_hand_state_stamp"] = hand_state_stamp
        # The one sample of each device this observation was built from. The tick's device health is
        # read from these, so it is the health of what the policy was shown, with that sample's own
        # time: no second read, and no newer time on an older pose. A hand shown as a command proxy
        # has no sample here: the health reads the driver's cache once itself.
        observation["_offline_arm_feedback"] = arm_feedback
        observation["_offline_hand_feedback"] = _NOT_READ if hand_feedback is None else hand_feedback
    return observation, hand_source


OFFLINE_KEYS = (
    "_offline_camera_frames",
    "_offline_camera_serials",
    "_offline_arm_feedback",
    "_offline_hand_feedback",
    "_offline_arm_state_stamp",
    "_offline_hand_state_stamp",
    "_offline_observation_ns",
)


def frame_serial(frame, position, serials):
    """Which camera ``frame`` came from: its own serial when it carries one, else the one the loop
    kept beside it (``serials``, per frame), else nothing."""
    own = getattr(frame, "serial", None)
    if own is not None:
        return str(own)
    if serials is not None and position < len(serials) and serials[position] is not None:
        return str(serials[position])
    return None


def _turned(image, degrees):
    """``image`` turned clockwise by a multiple of 90 degrees; for 0 it is the image itself.

    With ``WRIST_INPUT_ROTATION_DEG`` (180) the result is the way round the HF dataset's wrist images
    were exported: 推理中腕部相机视角方向与 HF 仓库内腕部相机数据方向相同。
    """
    degrees = int(degrees)
    if degrees % 360 == 0:
        return image
    if degrees % 90:
        raise ValueError(f"wrist rotation must be a multiple of 90 degrees, not {degrees}")
    return np.rot90(image, k=-(degrees // 90) % 4).copy()


def policy_request_info(result, frames, *, rtc=None, observation_ns=None, serials=None) -> dict:
    """What is kept of one inference request, for the rows that execute its actions.

    No images. The state the policy was shown and the identity and times of the camera frames it
    was shown, when its observation was built, when the request was made and when the answer came.
    One record a request, however many rows execute its actions. ``result`` is the worker's
    ``InferenceResult``; ``frames``, ``serials`` and ``observation_ns`` are the camera frames, the
    serials of the cameras they came from, and the time of the very observation that was submitted,
    kept by the loop when it built it (they are not sent).
    """
    request = result.request
    observation = request.observation
    state = np.asarray(observation["state"], dtype=np.float64).ravel()
    return {
        "policy_request_id": int(request.request_id),
        "request_tick": int(request.request_tick),
        "request_ns": int(request.submitted_ns),
        "observation_ns": None if observation_ns is None else int(observation_ns),
        "state": state.tolist(),
        "cameras": [
            {
                "role": str(frame.role),
                "serial": frame_serial(frame, position, serials),
                "frame_number": int(frame.frame_number),
                "device_timestamp_ms": float(frame.device_timestamp_ms),
                "device_clock": str(frame.device_clock),
                "host_receive_monotonic_ns": int(frame.host_receive_monotonic_ns),
            }
            for position, frame in enumerate(frames)
        ],
        "response_ns": int(result.completed_ns),
        "latency_ns": int(result.completed_ns - request.submitted_ns),
        # Real-time chunking: the rows of the current chunk the policy was shown as its prefix, and
        # the delay it was told to assume. None for a plain request.
        "rtc": rtc,
        "error": None if result.error is None else f"{type(result.error).__name__}: {result.error}",
    }


def _wait_until(deadline_ns: int) -> None:
    remaining_s = (deadline_ns - time.monotonic_ns()) * 1e-9
    if remaining_s > 0:
        time.sleep(remaining_s)


def _run_control_loop(*, offline_dagger=None, **kwargs) -> None:
    # The offline injection takes simulated devices only. A takeover of real devices is carried
    # by the runner that main() builds under --g7-dagger; no simulated flag can produce one.
    if offline_dagger is not None and not getattr(offline_dagger, "live", False):
        for name in ("arm_backend", "hand_backend", "head_camera", "wrist_camera"):
            if getattr(kwargs[name], "offline_simulation", False) is not True:
                raise RuntimeError("Offline DAgger requires simulated devices; live mapping is unverified")
    live = getattr(offline_dagger, "live", False)
    try:
        _execute_control_loop(offline_dagger=offline_dagger, **kwargs)
    except BaseException as exc:
        if offline_dagger is not None:
            # Why the loop ended, latched in memory before anything else: the recording's status
            # says it. Nothing is written and nothing waits here. A live recording is ended by
            # main()'s cleanup, after the devices were stopped.
            offline_dagger.loop_ending(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if offline_dagger is not None and not live:
            # Simulated devices only: there is nothing to stop first, and the recorder finishes here.
            try:
                # The last published target is reported after its send; collect it before closing.
                drain = getattr(kwargs["arm_backend"], "drain_command_events", None)
                if drain is not None:
                    offline_dagger.record_arm_events(drain())
            finally:
                offline_dagger.close()


def _execute_control_loop(
    *,
    args: argparse.Namespace,
    worker: runtime.AsyncPolicyWorker,
    rtc_enabled: bool,
    chunk_buffer: runtime.ActionChunkBuffer,
    latency: runtime.LatencyEstimator,
    arm_backend: Any,
    hand_backend: Any,
    hand_state_proxy: np.ndarray,
    head_camera: Any,
    wrist_camera: Any,
    image_tools: Any,
    resize_images: bool = True,
    hand_driver: Any = None,
    hand_state_source: str = "checkpoint_command_proxy",
    hold: hand_hold.HandHold | None = None,
    offline_dagger: Any = None,
    wrist_rotation_deg: int = WRIST_INPUT_ROTATION_DEG,
) -> None:
    period_ns = round(1e9 / CONTROL_HZ)
    period_s = 1.0 / CONTROL_HZ
    next_tick_ns = time.monotonic_ns()
    completed_steps = 0
    last_hand_reason: str | None = None
    last_hold_count = 0
    last_hold_engaged = False
    hand_state_stamp: int | None = None  # when the hand state proxy took its current value
    inflight_frames: tuple = ()  # the camera frames of the observation of the request in flight
    inflight_serials: tuple | None = None  # the serials of the cameras those frames came from
    inflight_observed_ns: int | None = None  # when that observation was built
    inflight_rtc: dict | None = None  # what that request was told of real-time chunking

    while args.max_control_steps == 0 or completed_steps < args.max_control_steps:
        _wait_until(next_tick_ns)
        now_ns = time.monotonic_ns()
        # Do not burst multiple hardware commands when the Python loop was
        # delayed; resume the same 30 Hz cadence from the current tick.
        if now_ns - next_tick_ns > period_ns:
            next_tick_ns = now_ns
        next_tick_ns += period_ns

        inference_result = worker.poll()
        if inference_result is not None:
            actions = runtime.result_actions(inference_result, chunk_buffer.action_horizon)
            latency.observe(inference_result.latency_s)
            actual_delay = chunk_buffer.install_response(
                actions,
                request_tick=inference_result.request.request_tick,
                # What is known of this request, for a recording; the ordinary path keeps nothing.
                source=None
                if offline_dagger is None
                else policy_request_info(
                    inference_result,
                    inflight_frames,
                    rtc=inflight_rtc,
                    observation_ns=inflight_observed_ns,
                    serials=inflight_serials,
                ),
            )
            inflight_frames, inflight_serials, inflight_observed_ns, inflight_rtc = (), None, None, None
            policy_timing = (inference_result.response or {}).get("policy_timing", {})
            print(
                "[POLICY] installed chunk",
                f"request={inference_result.request.request_id}",
                f"round_trip_ms={inference_result.latency_s * 1000:.1f}",
                f"discarded_rows={actual_delay}",
                f"policy_timing={policy_timing}",
            )

        if not worker.inflight and chunk_buffer.request_due(args.open_loop_horizon):
            # A recording keeps what the policy was shown with its request: the observation is built
            # with the recorder's fields and they are taken out again before anything is sent.
            keep = offline_dagger is not None
            observation, hand_source = _make_observation(
                arm_backend=arm_backend,
                hand_state_proxy=hand_state_proxy,
                head_camera=head_camera,
                wrist_camera=wrist_camera,
                image_tools=image_tools,
                prompt=args.prompt,
                resize_images=resize_images,
                hand_driver=hand_driver,
                hand_state_source=hand_state_source,
                include_offline_frames=keep,
                wrist_rotation_deg=wrist_rotation_deg,
            )
            inflight_frames, inflight_serials, inflight_observed_ns = (), None, None
            if keep:
                inflight_frames = observation.pop("_offline_camera_frames")
                inflight_serials = observation.pop("_offline_camera_serials", None)
                inflight_observed_ns = observation.pop("_offline_observation_ns", None)
                for key in OFFLINE_KEYS:
                    observation.pop(key, None)  # the policy server is sent none of the recorder's fields
            if rtc_enabled:
                prefix = chunk_buffer.remaining
                if len(prefix) == 0:
                    raise RuntimeError("RTC request cannot start after the current chunk is exhausted")
                predicted_delay = latency.predicted_ticks(maximum=len(prefix))
                observation = runtime.add_rtc_request(
                    observation,
                    action_prefix=prefix,
                    inference_delay=predicted_delay,
                )
            else:
                predicted_delay = None
            request = worker.submit(
                observation,
                request_tick=chunk_buffer.executed_total,
            )
            inflight_rtc = (
                None
                if not keep or not rtc_enabled
                else {"prefix_rows": len(prefix), "inference_delay": int(predicted_delay)}
            )
            print(
                "[POLICY] request",
                request.request_id,
                f"tick={request.request_tick}",
                f"hand_state={hand_source}",
                f"rtc_delay={predicted_delay}",
            )

        action = chunk_buffer.next_action()
        arm_q, hand_q = runtime.split_action(action)
        if hold is not None:
            # Applied before submission, so the state proxy below reports what was sent.
            planned = hold.leading_open_run(chunk_buffer.remaining[:, runtime.ARM_DIM :])
            hand_q = hold.apply(hand_q, planned_open_run=planned)
            if hold.engaged != last_hold_engaged:
                last_hold_engaged = hold.engaged
                print(f"[HAND-HOLD] {'engaged' if hold.engaged else 'released'} tick={completed_steps}")

        arm_events = None
        if offline_dagger is not None:
            if not hand_backend.enabled:
                raise RuntimeError("Offline hand backend is not enabled")
            # ArmCommandSent carries the post-limiter command and its send time,
            # one control tick after the publish; None means the backend has no sender report.
            drain = getattr(arm_backend, "drain_command_events", None)
            if drain is not None:
                arm_events = drain()
                # These reports belong to earlier ticks, so they are kept even when none records a row.
                offline_dagger.record_arm_events(arm_events)
            observation, _ = _make_observation(
                arm_backend=arm_backend,
                hand_state_proxy=hand_state_proxy,
                head_camera=head_camera,
                wrist_camera=wrist_camera,
                image_tools=image_tools,
                prompt=args.prompt,
                resize_images=False,
                include_offline_frames=True,
                hand_driver=hand_driver,
                hand_state_source=hand_state_source,
                hand_state_stamp=hand_state_stamp,
            )
            # The health of this tick is read from the very samples the observation was built from:
            # the state the policy was shown and the health it is judged by are of one sample of each
            # device, and that sample's own time is its age.
            observation["_offline_device_health"] = _device_health(
                arm_backend,
                hand_backend,
                time.monotonic_ns,
                arm_feedback=observation.pop("_offline_arm_feedback"),
                hand_feedback=observation.pop("_offline_hand_feedback"),
            )
            # Which inference request the action of this tick comes from, and which row of its chunk.
            observation["_offline_policy_source"] = chunk_buffer.last_action_source
            observation.pop("_offline_observation_ns", None)
            selected = np.asarray(
                offline_dagger.select(time.monotonic_ns(), np.concatenate((arm_q, hand_q)), observation),
                dtype=np.float64,
            )
            if selected.shape != (17,) or not np.isfinite(selected).all():
                raise RuntimeError("Invalid offline hand selection")
            if not np.array_equal(selected[:6], arm_q):
                raise RuntimeError("G7 has no arm command authority")
            hand_q = selected[6:]
            # The selection took time. Whether the devices still take a command is read again from
            # their live state before anything is sent: a device that stopped meanwhile, by its own
            # watchdog or by a stop, gets no command from this tick.
            if not arm_backend.enabled or getattr(arm_backend, "sender_alive", True) is not True:
                raise RuntimeError("RM65 is not streaming; this tick's command is not sent")
            if not hand_backend.enabled:
                raise RuntimeError("hand backend is not enabled; this tick's command is not sent")

        # Arm values are RM65 radians. Hand values remain in the checkpoint's
        # SG100 SDK-user-radian domain through the vendor API boundary.
        if offline_dagger is not None:
            arm_publish_stamp = time.monotonic_ns()
            arm_backend.send_joint_target(arm_q, command_bundle_id=completed_steps)
        else:
            arm_backend.send_joint_target(arm_q)
        if hand_backend.enabled:
            hand_result = hand_backend.submit(
                hand_q,
                tracking_received_ns=now_ns,
                now_ns=now_ns,
                dt_s=period_s,
            )
            if hand_result.accepted:
                hand_state_proxy[:] = hand_result.effective_checkpoint_qcmd_rad
                last_hand_reason = None
                if offline_dagger is not None:
                    # After the acknowledgement: the hand state the next observation carries is this
                    # command, established now, after it was sent.
                    hand_state_stamp = time.monotonic_ns()
                    offline_dagger.committed(
                        hand_result,
                        arm_q,
                        tick=completed_steps,
                        arm_publish_stamp=arm_publish_stamp,
                        arm_events=arm_events,
                    )
            elif offline_dagger is not None:
                raise RuntimeError(f"Offline hand command rejected: {hand_result.reason}")
            elif hand_result.reason != last_hand_reason:
                print("[REAL-HAND] command rejected:", hand_result.reason)
                last_hand_reason = hand_result.reason

        if chunk_buffer.hold_count != last_hold_count:
            last_hold_count = chunk_buffer.hold_count
            print("[POLICY] action chunk exhausted; holding its final absolute target")

        completed_steps += 1
        if completed_steps % int(CONTROL_HZ) == 0:
            print(
                "[CONTROL]",
                f"steps={completed_steps}",
                f"arm_enabled={arm_backend.enabled}",
                f"hand_enabled={hand_backend.enabled}",
                f"inflight={worker.inflight}",
                f"holds={chunk_buffer.hold_count}",
                f"hand_hold={hold.engaged if hold is not None else None}",
            )


def _stop_devices(arm_backend, hand_backend, hand_driver, emit=print) -> list[BaseException]:
    """The motion stop of both devices: ``emergency_stop.stop_devices``. Motion is refused in memory
    on both sides before any device call; then the hand's stop and the arm's stop each run in a
    thread of their own, the hand first by a short grace, so a stop that blocks never holds the
    other. A stop that has not returned is unconfirmed, never reported as stopped.

    The report is what these calls returned: the console may call the robot stopped on it, never on
    the exit of this process alone. It is not evidence that either device stands still.
    """
    _, failures = stop_devices(arm_backend, hand_backend, hand_driver, emit=emit)
    return failures


def _release_devices(
    arm_backend, hand_driver, emit=print, timeout_s=DEVICE_STOP_TIMEOUT_S
) -> tuple[dict, list[BaseException]]:
    """Let go of both devices, each in a thread of its own and bounded. This comes after the stop.

    Returns what each device's disconnect said (``ok``, ``failed``, ``unconfirmed`` or
    ``not_connected``) and what failed. A disconnect that has not returned within ``timeout_s`` is
    unconfirmed: whether the device was released is then unknown, and the run does not end as a
    clean stop.
    """
    failures: list[BaseException] = []
    released = {"hand": "not_connected", "arm": "not_connected"}

    def release(side, call):
        try:
            call()
        except Exception as exc:
            released[side] = "failed"
            failures.append(exc)
            emit(f"[REAL-{side.upper()}] disconnect failed: {exc}", flush=True)
        else:
            released[side] = "ok"
            emit(f"[REAL-{side.upper()}] disconnected", flush=True)

    threads = []
    if hand_driver is not None:
        released["hand"] = "unconfirmed"
        threads.append(
            (
                "hand",
                threading.Thread(
                    target=release, args=("hand", hand_driver.disconnect), name="hand-release", daemon=True
                ),
            )
        )
    if arm_backend is not None:
        released["arm"] = "unconfirmed"
        threads.append(
            (
                "arm",
                threading.Thread(target=release, args=("arm", arm_backend.disconnect), name="arm-release", daemon=True),
            )
        )
    for _, thread in threads:
        thread.start()
    for side, thread in threads:
        thread.join(timeout_s)
        if thread.is_alive():
            problem = (
                f"{side}: the disconnect did not return within {timeout_s:g} s; whether it was released is unknown"
            )
            emit("[WEB-CONTROL] release_unconfirmed " + json.dumps({"side": side, "error": problem}), flush=True)
            failures.append(RuntimeError(problem))
    return released, failures


def _wrap_up_recording(
    dagger, arm_backend, report, emit=print, timeout_s=RECORDING_WRAPUP_TIMEOUT_S
) -> list[BaseException]:
    """The takeover's recording once the devices were stopped and released: on a thread of its own,
    under one bound over all of it.

    The last published target's send report is collected first, from the backend's memory. Then the
    runner ends the recording and closes. A wrap-up that has not ended by ``timeout_s`` is left as
    the daemon threads it is: nothing else waits for it, and the recording says it is incomplete.
    """
    failures: list[BaseException] = []

    def wrap_up():
        hook = getattr(dagger, "hook", None)
        try:
            drain = getattr(arm_backend, "drain_command_events", None)
            if drain is not None and hook is not None:
                # The last published target is reported after its send; nothing sends any more.
                dagger.record_arm_events(drain())
        except Exception as exc:
            failures.append(exc)
            emit(f"[G7-DAGGER] the last send reports were not kept: {exc}", flush=True)
        try:
            dagger.devices_stopped(report)
            dagger.close()
        except Exception as exc:
            failures.append(exc)
            emit(f"[G7-DAGGER] close failed: {exc}", flush=True)

    thread = threading.Thread(target=wrap_up, name="g7-dagger-recording", daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        emit(
            f"[G7-DAGGER] the recording did not finish within {timeout_s:g} s; it is left as it is, incomplete",
            flush=True,
        )
    return failures


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    # The named AVP-SG100 checkout comes first: the G7 argument checks import from it.
    _bootstrap_import_paths(args.avp_root)
    _validate_args(args)
    # The motion interlock is off by default: this run checks nothing about another sender, a
    # reboot or a released hand. --station-lock is the station owner's explicit choice to take it;
    # --no-station-lock is accepted and ignored so older start commands keep working.
    if args.station_lock:
        print(
            "[STATION] motion interlock on (--station-lock): another sender, a reboot and a "
            "released hand are checked before motion in this run",
            flush=True,
        )
    else:
        # The waiver needs the AVP package; a pure-inference environment that never installed it
        # has no interlock and no driver that would take one, so there is nothing to waive.
        try:
            from sg100_teleop.control.station_authority import waive_station_lock

            waive_station_lock()
        except ImportError:
            pass
        print(
            "[STATION] motion interlock off (default): nothing checks for another sender, a "
            "reboot or a released hand in this run; pass --station-lock to require it",
            flush=True,
        )
    if args.g7_dagger and args.hand_hold:
        # The hold would overwrite the takeover's hand target after the session chose it.
        args.hand_hold = False
        print("[G7-DAGGER] hand hold is off: the glove owns the hand during a takeover")

    authority = None
    chunk_buffer = None
    worker: runtime.AsyncPolicyWorker | None = None
    head_camera = None
    wrist_camera = None
    arm_backend = None
    hand_driver = None
    hand_backend = None
    hand_state_proxy = None
    dagger = None
    stopped: dict = {}  # what the devices' stop said, when the emergency stop did it before the cleanup

    def devices_stopped(report, failures):
        stopped["report"], stopped["failures"] = report, failures

    previous_emergency_handler = signal.signal(signal.SIGUSR1, request_emergency_stop)
    # A termination signal ends the run the way the emergency button does: the devices are stopped
    # first. Left to its default action it would end the process with the arm on its last target.
    previous_termination = {
        number: signal.signal(number, request_emergency_stop) for number in (signal.SIGTERM, signal.SIGHUP)
    }

    try:
        if args.camera_url:
            print("[WEB-CONTROL] emergency_ready", flush=True)
        deps = _load_runtime_dependencies(args.avp_root)
        if args.station_lock:
            from sg100_teleop.control.station_authority import require_motion

            authority = require_motion("inference")
        client_class = deps["WebsocketClientPolicy"]
        worker = runtime.AsyncPolicyWorker(lambda: client_class(args.server_host, args.server_port))
        worker.start()
        metadata = worker.wait_ready()
        rtc_enabled = validate_server_metadata(metadata)
        action_horizon = int(metadata.get("action_horizon", runtime.ACTION_HORIZON))
        if metadata.get("execution_horizon") is not None:
            args.open_loop_horizon = int(metadata["execution_horizon"])
        if not 1 <= args.open_loop_horizon < action_horizon:
            raise ValueError(f"--open-loop-horizon must be in [1,{action_horizon - 1}] for this server")
        resize_images = bool(metadata.get("resize_images", True))
        hand_state_source = metadata.get("hand_state_source", "checkpoint_command_proxy")
        family = metadata.get("model_family", "pi05")
        # The takeover's mode, once, while the task is prepared: before a camera or a device is opened.
        choose_dagger_mode(args, metadata, interactive=bool(sys.stdin and sys.stdin.isatty()))
        hold = None
        if args.hand_hold:
            # The presets are the motor task-1 ones; leave every other model family unchanged.
            if family == "pi05":
                hold = hand_hold.HandHold(hand_hold.HandHoldConfig(release_ticks=args.hand_hold_release_ticks))
                print(f"[HAND-HOLD] enabled: {hold.config}")
            else:
                print(f"[HAND-HOLD] not applied: presets are from the pi05 motor task, got model_family={family!r}")
        print(
            "[POLICY] connected",
            f"ws://{args.server_host}:{args.server_port}",
            f"rtc={rtc_enabled}",
            f"metadata={metadata}",
        )

        camera_class = deps["RealSenseCamera"]
        if args.camera_url:
            from functools import partial

            from scripts.biyi_web.camera import RemoteCamera

            camera_class = partial(RemoteCamera, base_url=args.camera_url)
        head_camera = camera_class(
            role="head",
            serial=args.head_serial,
            expected_model="RealSense D455",
            width=640,
            height=480,
            fps=30,
            enable_depth=False,
        )
        wrist_camera = camera_class(
            role="right_wrist",
            serial=args.wrist_serial,
            expected_model="RealSense D405",
            width=640,
            height=480,
            fps=30,
            enable_depth=False,
        )
        head_camera.start()
        wrist_camera.start()
        print("[CAMERA] D455 head + D405 right_wrist RGB READY")

        def arm_event(name: str, detail: str) -> None:
            print(f"[REAL-ARM] {name}: {detail}")

        # Exact parameters used by AVP-SG100's current real runner:
        # PROFILE_10, low follow, 100 Hz sender, 150/200 ms watchdogs,
        # 20-degree gross follow error, motion warning without auto-stop.
        arm_backend = deps["RM65RealBackend"](
            args.arm_ip,
            args.arm_port,
            send_hz=100.0,
            follow="low",
            radio=0,
            qdot_max_rad_s=0.5,
            qddot_max_rad_s2=2.0,
            target_timeout_s=0.150,
            feedback_timeout_s=ARM_FEEDBACK_MAX_AGE_NS / 1e9,
            gross_follow_error_rad=np.deg2rad(20.0),
            arm_not_moving_stop=False,
            on_event=arm_event,
            # Nothing drains the command archive on the policy's own path (latest_command_sent
            # stays available); a G7 takeover records every send and drains it each tick.
            record_command_events=bool(args.g7_dagger),
        )
        arm_backend.connect()

        hand_driver = deps["SG100SDKDriver"](
            args.hand_port,
            baudrate=args.hand_baudrate,
            sdk_dir=args.hand_sdk_dir,
        )
        hand_backend = CheckpointSG100Backend(
            hand_driver,
            stale_tracking_s=5.00,
            max_velocity_rad_s=4.0,
            # Replanned checkpoint chunks may legitimately disagree at their
            # splice point. Do not latch the hand off on that discontinuity;
            # the velocity slew below still approaches the new absolute target.
            max_cycle_delta_rad=None,
            crc_storm_delta=30_000_000,
        )
        hand_driver.connect()
        hand_driver.start()
        hand_driver.enter_realtime()
        print("[REAL-HAND] connected; realtime MODE_NULL hold")

        startup_hand_q = _make_startup_hand_q()
        print(
            "[STARTUP] applying AVP-SG100 verified pose: hand thumb_j2=-31 deg, "
            "others=0; then RM65 planned startup move"
        )
        startup_result = hand_backend.send_startup_target(startup_hand_q)
        if not startup_result.accepted:
            raise RuntimeError("SG100 rejected the AVP-SG100 startup hand target")
        arm_backend.movej_blocking(
            REAL_STARTUP_ARM_Q_RAD,
            speed_percent=REAL_STARTUP_ARM_SPEED_PERCENT,
        )
        arm_backend.start()

        anchor_result = hand_backend.anchor(startup_hand_q)
        if not anchor_result.accepted:
            raise RuntimeError(f"SG100 MODE7 zero-output anchor failed: {anchor_result.reason}")
        hand_state_proxy = np.asarray(
            anchor_result.effective_checkpoint_qcmd_rad,
            dtype=np.float64,
        ).copy()
        print("[REAL-HAND] startup target anchored with MODE7 zero output")

        if args.g7_dagger:
            # Before the robot is enabled: the glove and the console socket must be up, and the
            # takeover's home is the arm state the policy starts from.
            from scripts.biyi_real import g7_dagger

            measured = arm_backend.joint_state()
            home_arm = (
                np.asarray(measured.q_rad, dtype=np.float64)
                if measured is not None and measured.valid
                else np.asarray(REAL_STARTUP_ARM_Q_RAD, dtype=np.float64)
            )
            dagger = g7_dagger.start(
                args,
                hand_backend=hand_backend,
                hand_sdk_user=hand_state_proxy,
                home_arm=home_arm,
                server_declared_mode=declared_grasp_mode(metadata),
            )

        initial_observation, hand_source = _make_observation(
            arm_backend=arm_backend,
            hand_state_proxy=hand_state_proxy,
            head_camera=head_camera,
            wrist_camera=wrist_camera,
            image_tools=deps["image_tools"],
            prompt=args.prompt,
            resize_images=resize_images,
            hand_driver=hand_driver,
            hand_state_source=hand_state_source,
            include_offline_frames=args.g7_dagger,
            wrist_rotation_deg=args.wrist_input_rotation_deg,
        )
        initial_frames = initial_observation.pop("_offline_camera_frames", ())
        initial_serials = initial_observation.pop("_offline_camera_serials", None)
        initial_observed_ns = initial_observation.pop("_offline_observation_ns", None)
        for key in OFFLINE_KEYS:
            initial_observation.pop(key, None)  # the policy server is sent none of the recorder's fields
        initial_request = worker.submit(initial_observation, request_tick=0)
        print(
            "[POLICY] waiting for initial action chunk with hardware command authority disabled;",
            f"hand_state={hand_source}",
        )
        initial_result = worker.wait_result()
        initial_actions = runtime.result_actions(initial_result, action_horizon)
        if initial_result.request.request_id != initial_request.request_id:
            raise RuntimeError("Initial policy response ID mismatch")

        chunk_buffer = runtime.ActionChunkBuffer(action_horizon)
        chunk_buffer.install_initial(
            initial_actions,
            source=None
            if not args.g7_dagger
            else policy_request_info(
                initial_result, initial_frames, observation_ns=initial_observed_ns, serials=initial_serials
            ),
        )
        latency = runtime.LatencyEstimator(CONTROL_HZ)
        latency.observe(initial_result.latency_s)
        print(
            "[POLICY] initial chunk READY",
            f"round_trip_ms={initial_result.latency_s * 1000:.1f}",
            f"actions={initial_actions.shape}",
        )

        if args.camera_url:
            print("[WEB-CONTROL] ready_to_enable", flush=True)
        input(
            "已完成相机、推理、初始位姿和 SG100 anchor。"
            "按 Enter 执行 AVP-SG100 的 A-enable, 开始 30 Hz 真机动作; Ctrl-C 停止:"
        )
        _enable_streaming(arm_backend, hand_backend, dagger)
        print(f"[REAL] ARMED; {metadata.get('model_family', 'pi05')} now owns RM65 + SG100 command authority")

        way = (
            "as the HF dataset's wrist images"
            if args.wrist_input_rotation_deg == WRIST_INPUT_ROTATION_DEG
            else "NOT the HF dataset's way round: --wrist-input-rotation-deg"
        )
        print(
            f"[POLICY] wrist input for the policy: turned {args.wrist_input_rotation_deg} degrees ({way}); "
            "archives and exports are not affected",
            flush=True,
        )
        _run_control_loop(
            args=args,
            worker=worker,
            wrist_rotation_deg=args.wrist_input_rotation_deg,
            rtc_enabled=rtc_enabled,
            chunk_buffer=chunk_buffer,
            latency=latency,
            arm_backend=arm_backend,
            hand_backend=hand_backend,
            hand_state_proxy=hand_state_proxy,
            head_camera=head_camera,
            wrist_camera=wrist_camera,
            image_tools=deps["image_tools"],
            resize_images=resize_images,
            hand_driver=hand_driver,
            hand_state_source=hand_state_source,
            hold=hold,
            offline_dagger=dagger,
        )
    except EmergencyStopRequested:
        try:
            # The devices' stop is in there, before the snapshot is saved and before the Ctrl-C.
            finish_emergency_stop(
                arm_backend=arm_backend,
                hand_backend=hand_backend,
                hand_driver=hand_driver,
                hand_command=hand_state_proxy,
                directory=args.emergency_snapshot_dir,
                on_stopped=devices_stopped,
            )
        except KeyboardInterrupt:
            print("\n[REAL] Emergency handler finished; Ctrl-C received; stopping", flush=True)
    except KeyboardInterrupt:
        print("\n[REAL] Ctrl-C received; stopping")
    except Exception as exc:
        # A console stop or emergency stop ends the run the way Ctrl-C does; anything else is a fault.
        if dagger is None or not dagger.console_stop(exc):
            raise
        print(f"\n[G7-DAGGER] console ended the run ({exc}); stopping", flush=True)
    finally:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        # A second Ctrl-C must not cut the cleanup short; every wait in it is bounded.
        previous_interrupt = signal.signal(signal.SIGINT, signal.SIG_IGN)
        failures: list[BaseException] = []
        try:
            # 1. Motion stops first. Nothing about the recording, the console, the glove or the
            #    station lease comes before it, and a device whose stop blocks never holds the other.
            #    An emergency stop already did it, before anything here: it is not done twice.
            if "report" in stopped:
                report, failures = stopped["report"], list(stopped["failures"])
            else:
                report, failures = stop_devices(arm_backend, hand_backend, hand_driver)
            # 2. Let go of the devices, each in a thread of its own and bounded.
            released, release_failures = _release_devices(arm_backend, hand_driver)
            failures += release_failures
            # 3. Only now the lease, carrying what the stop and the release said. The devices are
            #    stopped and released even if its storage failed; a lease that could not say so
            #    stays as it is on disk, taken, and the run does not end as a clean stop.
            try:
                if authority is not None:
                    try:
                        authority.begin_release(devices_stopped=report, released=released)
                    finally:
                        # The lock itself is let go whatever became of the state: what stays is the
                        # state on disk, which nobody can take without the recovery.
                        close_lease = getattr(authority, "close", None)
                        if callable(close_lease):
                            close_lease()
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                print(f"[STATION] recovery required: {exc}", flush=True)
                failures.append(exc)
            # 4. The takeover's recording, console socket and glove: after all of that, on a thread
            #    of its own under one bound. A recording that does not finish holds nothing up.
            if dagger is not None:
                failures += _wrap_up_recording(dagger, arm_backend, report)
            if chunk_buffer is not None:
                chunk_buffer.discard()
            if wrist_camera is not None:
                wrist_camera.stop()
            if head_camera is not None:
                head_camera.stop()
            if worker is not None:
                worker.close()
        finally:
            signal.signal(signal.SIGINT, previous_interrupt)
            signal.signal(signal.SIGUSR1, previous_emergency_handler)
            for number, handler in previous_termination.items():
                signal.signal(number, handler)
        if failures:
            # A device the cleanup could not stop or release: the run does not end as a clean stop.
            raise failures[0]


if __name__ == "__main__":
    main()
