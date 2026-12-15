"""Execute pi05/g05 physical 17D action chunks on RM65 + SG100 hardware.

The policy server stays in its OpenPI or TestVLA environment. This client runs in the
AVP-SG100 environment and imports its already-validated hardware backends.
It accepts either the standard or RTC server; RTC is detected from server
metadata and uses asynchronous prefix alignment automatically.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np

from scripts.biyi_real import hand_hold
from scripts.biyi_real import runtime
from scripts.biyi_real.checkpoint_hand_backend import CheckpointSG100Backend
from scripts.biyi_real.emergency_stop import DEFAULT_SNAPSHOT_DIR
from scripts.biyi_real.emergency_stop import EmergencyStopRequested
from scripts.biyi_real.emergency_stop import finish_emergency_stop
from scripts.biyi_real.emergency_stop import request_emergency_stop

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
DAGGER_ONLY_ARGUMENTS = ("glove_port", "aperture_neutral_mm", "aperture_active_mm", "dagger_socket", "dagger_raw")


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
    parser.add_argument("--no-station-lock", action="store_true",
                        help="Run without the station motion interlock (the station owner's choice: nothing then "
                             "checks for another sender, a reboot or a released hand)")
    # Live G7 hand takeover. Described here so that parsing never needs the AVP-SG100 package;
    # scripts/biyi_real/g7_dagger.py, loaded only when --g7-dagger is given, checks them.
    group = parser.add_argument_group("live G7 hand takeover", "Off unless --g7-dagger is given")
    group.add_argument("--g7-dagger", action="store_true",
                       help="Let a G7 glove take over the SG100 hand from the console and record the episode")
    group.add_argument("--glove-port", help="G7 serial port, separate from --hand-port")
    group.add_argument("--glove-sdk-dir", type=Path,
                       default=Path(os.environ.get("G7_SDK_DIR", str(Path.home() / "G7_sdk_1.2.8.7_linux_x86_64"))),
                       help="G7 SDK directory (default: $G7_SDK_DIR or ~/G7_sdk_1.2.8.7_linux_x86_64)")
    group.add_argument("--glove-baudrate", type=int, default=921600)
    group.add_argument("--aperture-neutral-mm", type=float, help="Thumb tip - index tip distance of the open hand")
    group.add_argument("--aperture-active-mm", type=float, help="The same for the pinched hand")
    group.add_argument("--dagger-mode", choices=DAGGER_MODE_KEYS, default="5",
                       help="Grasp mode the hand is taken over in (default 5, PINCH)")
    group.add_argument("--dagger-socket", type=Path, help="Private Unix socket for the console; must not exist")
    group.add_argument("--dagger-raw", type=Path, help="Directory the takeover episodes are recorded under")
    return parser


def _bootstrap_import_paths(avp_root: Path) -> None:
    avp_root = avp_root.expanduser().resolve()
    if not (avp_root / "sg100_teleop").is_dir():
        raise FileNotFoundError(f"AVP-SG100 package not found under {avp_root}")
    openpi_client_src = REPO_ROOT / "packages" / "openpi-client" / "src"
    for path in (openpi_client_src, avp_root):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def _load_runtime_dependencies() -> dict[str, Any]:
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

    g7_dagger.validate_arguments(args)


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
    elif hand_state_source != "checkpoint_command_proxy":
        raise ValueError(f"Unsupported hand_state_source: {hand_state_source!r}")

    head = head_camera.latest_before(now_ns)
    wrist = wrist_camera.latest_before(now_ns)
    if head is None or wrist is None:
        raise RuntimeError("D455/D405 RGB frames are not available at the observation timestamp")

    state = np.concatenate([arm_q, hand_q]).astype(np.float32, copy=False)
    observation = {
        "state": state,
        "images": {
            # Client-side resize is the same helper used by official OpenPI
            # examples and avoids sending two full 640x480 frames.
            "head": image_tools.resize_with_pad(head.color_rgb, 224, 224) if resize_images else head.color_rgb.copy(),
            "wrist": image_tools.resize_with_pad(wrist.color_rgb, 224, 224)
            if resize_images
            else wrist.color_rgb.copy(),
        },
        "prompt": prompt,
    }
    if include_offline_frames:
        observation["_offline_camera_frames"] = (head, wrist)
        # When the measured arm state the policy is shown had arrived; the DAgger recorder keeps it.
        observation["_offline_arm_state_stamp"] = getattr(arm_feedback, "received_monotonic_ns", None)
    return observation, hand_source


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
    try:
        _execute_control_loop(offline_dagger=offline_dagger, **kwargs)
    finally:
        if offline_dagger is not None:
            # The last published target is reported after its send; collect it before closing.
            drain = getattr(kwargs["arm_backend"], "drain_command_events", None)
            if drain is not None:
                offline_dagger.record_arm_events(drain())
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
) -> None:
    period_ns = round(1e9 / CONTROL_HZ)
    period_s = 1.0 / CONTROL_HZ
    next_tick_ns = time.monotonic_ns()
    completed_steps = 0
    last_hand_reason: str | None = None
    last_hold_count = 0
    last_hold_engaged = False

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
            )
            policy_timing = (inference_result.response or {}).get("policy_timing", {})
            print(
                "[POLICY] installed chunk",
                f"request={inference_result.request.request_id}",
                f"round_trip_ms={inference_result.latency_s * 1000:.1f}",
                f"discarded_rows={actual_delay}",
                f"policy_timing={policy_timing}",
            )

        if not worker.inflight and chunk_buffer.request_due(args.open_loop_horizon):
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
            )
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
            )
            selected = np.asarray(
                offline_dagger.select(time.monotonic_ns(), np.concatenate((arm_q, hand_q)), observation),
                dtype=np.float64,
            )
            if selected.shape != (17,) or not np.isfinite(selected).all():
                raise RuntimeError("Invalid offline hand selection")
            if not np.array_equal(selected[:6], arm_q):
                raise RuntimeError("G7 has no arm command authority")
            hand_q = selected[6:]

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


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    _validate_args(args)
    _bootstrap_import_paths(args.avp_root)
    if args.no_station_lock:
        from sg100_teleop.control.station_authority import waive_station_lock

        waive_station_lock()
        print("[STATION] motion interlock waived by --no-station-lock: nothing checks for another "
              "sender, a reboot or a released hand in this run", flush=True)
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
    previous_emergency_handler = signal.signal(signal.SIGUSR1, request_emergency_stop)

    try:
        if args.camera_url:
            print("[WEB-CONTROL] emergency_ready", flush=True)
        deps = _load_runtime_dependencies()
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
            feedback_timeout_s=0.200,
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
            home_arm = (np.asarray(measured.q_rad, dtype=np.float64) if measured is not None and measured.valid
                        else np.asarray(REAL_STARTUP_ARM_Q_RAD, dtype=np.float64))
            dagger = g7_dagger.start(args, hand_backend=hand_backend, hand_sdk_user=hand_state_proxy,
                                     home_arm=home_arm)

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
        )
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
        chunk_buffer.install_initial(initial_actions)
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
        # Same enable order as the AVP-SG100 A-key path.
        hand_backend.set_enabled(True)
        arm_backend.set_enabled(True)
        print(f"[REAL] ARMED; {metadata.get('model_family', 'pi05')} now owns RM65 + SG100 command authority")

        _run_control_loop(
            args=args,
            worker=worker,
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
            finish_emergency_stop(
                arm_backend=arm_backend,
                hand_backend=hand_backend,
                hand_driver=hand_driver,
                hand_command=hand_state_proxy,
                directory=args.emergency_snapshot_dir,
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
        if dagger is not None:
            # Recording, socket and glove go first, while the hand still holds its last command.
            try:
                dagger.close()
            except Exception as exc:  # noqa: BLE001 - cleanup continues to the devices
                print(f"[G7-DAGGER] close failed: {exc}", flush=True)
        if chunk_buffer is not None:
            chunk_buffer.discard()
        # Cleanup must still run if persistent authority storage has failed.
        try:
            if authority is not None:
                authority.begin_release()
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(f"[STATION] recovery required: {exc}", flush=True)
        # Preserve AVP-SG100's shutdown order and methods exactly.
        if hand_driver is not None:
            try:
                if hand_backend is not None:
                    hand_backend.set_enabled(False)
            finally:
                try:
                    hand_driver.stop()
                finally:
                    hand_driver.disconnect()
            print("[REAL-HAND] disconnected")
        if arm_backend is not None:
            try:
                arm_backend.set_enabled(False)
                arm_backend.stop_smooth()
            finally:
                arm_backend.disconnect()
            print("[REAL-ARM] disconnected")
        if wrist_camera is not None:
            wrist_camera.stop()
        if head_camera is not None:
            head_camera.stop()
        if worker is not None:
            worker.close()
        signal.signal(signal.SIGUSR1, previous_emergency_handler)


if __name__ == "__main__":
    main()
