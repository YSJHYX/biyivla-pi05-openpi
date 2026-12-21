"""RAW v4 episode of a recorded hand takeover, for the data-engineering pipeline.

The DAgger hook records a takeover as ``frames.jsonl``, ``arm_commands.jsonl`` and RGB media.
The data-engineering UI takes batches of AVP RAW v4 episodes only, and so does the AVP curator
that keeps ``expert_action_mask``; this writes that episode from a finished hook recording. The
live runner does it in a background thread, because the control loop keeps running afterwards.

The pi0.5 loop has no AVP telemetry publisher, so the episode is filled from what it recorded:

* the 17D state: the arm half is measured feedback, with the time it arrived; the hand half is
  the backend's last acknowledged command, with the time the loop took that acknowledgement (this
  loop has no measured hand feedback, and the episode says so rather than calling it measured);
* the 17D command (the policy's arm request, the acknowledged SDK-user hand command), the expert
  mask, the mode generation, the camera frames with their receive times, and the arm and hand send
  times;
* the curator's validity flags say what the loop checked on that tick: a recorded row exists only
  inside a takeover with a healthy session and a valid arm state (``motion_enabled``,
  ``tracking_valid``, ``telemetry_valid``), and a fault ends the episode before its row
  (``estop_latched``); ``avp_anchored`` is the glove being the hand's input;
* one sample per control tick, so every sequence number is that tick's index; each tick's
  ``timestamp_ns`` follows the later of its arm send report and its hand send, and never precedes
  the tick before it;
* declared, with no source in this loop: SG100 feedback modes (7), the sender rate and channel,
  the arm status, the camera model and serial. The sidecar says so in ``provenance_note``;
* how the takeover ended (``takeover_finish_basis``, ``takeover_physical_confirmation``) and whether
  its grasp mode stood on a trusted reading (``takeover_mode_source_trusted``), from the recorder's
  status; the sidecar beside the media carries the same in full. ``training_ready`` is false as
  recorded, whatever the end stood on: a deployment that measures no hand posture lets a takeover
  finish on the session's confirmation and this request's acknowledgement (the user's requirement of
  2026-12-17), and that is said here, never passed off as a measured finish.

A live takeover is written as hardware-executed; a simulated one as synthetic, which the
data-engineering publisher refuses.

    python -m scripts.biyi_real.dagger_raw <episode recording dir> --raw-root <directory>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import uuid

import numpy as np
from PIL import Image
from sg100_teleop.data_collection import source_contract as contract
from sg100_teleop.data_collection.vla_raw_schema import DATASET_STATUS
from sg100_teleop.data_collection.vla_raw_schema import HAND_ACTION_DOMAIN
from sg100_teleop.data_collection.vla_raw_schema import ROBOT_JOINT_NAMES
from sg100_teleop.data_collection.vla_raw_schema import SCHEMA_NAME
from sg100_teleop.data_collection.vla_raw_schema import SCHEMA_VERSION
from sg100_teleop.data_collection.vla_raw_schema import FixedRateTimeline
from sg100_teleop.data_collection.vla_raw_schema import FreshnessThresholds
from sg100_teleop.data_collection.vla_raw_schema import scan_next_episode_index
from sg100_teleop.data_collection.vla_raw_validator import telemetry_rate_diagnostics
from sg100_teleop.data_collection.vla_raw_validator import validate_episode
from sg100_teleop.data_collection.vla_raw_writer import save_episode_atomic
from sg100_teleop.robot.sg100_driver import SG100HardwareMap

from scripts.biyi_real import offline_dagger

ARM_COMMAND_MAX_AGE_NS = 100_000_000  # RAW max_arm_command_age_ns
YES, NO = np.ones((), dtype=bool), np.zeros((), dtype=bool)  # the stored flags


CAPTURE_SOURCE = "pi05_g7_dagger"
HAND_MAP = SG100HardwareMap()
ROLES = (("head", "head"), ("right_wrist", "wrist"))
NOTE = (
    "Written from the DAgger hook's own record of a pi0.5 control-loop takeover. The validity "
    "flags are derived from what that loop checked per tick; there is no AVP telemetry. Sequence "
    "numbers are control tick indices. The arm state is measured RM65 feedback. The hand state is "
    "the backend's last acknowledged position command, not measured feedback; its source time is "
    "when the loop took that acknowledgement. SG100 feedback modes, the sender rate and channel, "
    "the arm status and the camera model and serial are declared constants, not measured."
)
QPOS_SEMANTICS = (
    "RM65 arm: measured joint feedback; SG100 hand: the backend's last acknowledged position "
    "command, not measured feedback (SG100 feedback map F_FB_PENDING)"
)
HAND_STATE_SOURCE = "sg100_acknowledged_command"
ARM_STATE_SOURCE = "rm65_measured_feedback"


def load_recording(directory):
    """The manifest and rows of a complete hook recording; an incomplete one is refused."""
    directory = Path(directory)
    for name in ("manifest.json", "frames.jsonl"):
        if not (directory / name).is_file():
            raise ValueError(f"{directory}: no hook recording, {name} is missing")
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError(f"{directory}: the takeover recorded no row")
    # The recorder says how the takeover ended (offline_dagger.OfflineDagger.status). Only a
    # complete recording becomes an episode; one that faulted, was stopped, or whose media or send
    # reports did not complete stays what it is.
    status_path = directory / offline_dagger.STATUS_FILE
    if not status_path.is_file():
        raise ValueError(f"{directory}: the recording never ended (no {offline_dagger.STATUS_FILE})")
    status = json.loads(status_path.read_text())
    if status.get("complete") is not True:
        raise ValueError(f"{directory}: incomplete recording: {status.get('reason')}")
    if (
        manifest.get("hardware_execution") is True
        and manifest.get("arm_effective_source", "publish_proxy") == "publish_proxy"
    ):
        # A live recording kept only what was published to the arm, never what its sender reported
        # sending: that is not a record of the arm's commands, and it is not made an episode.
        raise ValueError(f"{directory}: a hardware-executed recording without the arm sender's own reports")
    if int(manifest.get("recording_format", 1)) < offline_dagger.RECORDING_FORMAT:
        raise ValueError(
            f"{directory}: recorded in format {manifest.get('recording_format', 1)}, before every row "
            f"carried what format {offline_dagger.RECORDING_FORMAT} records of each tick (its cameras' "
            "roles, clock domains, identities and reuse, when its hand state was established, and which "
            "inference request each action came from); it is not re-read as if it had"
        )
    return manifest, rows


def join_arm_commands(rows, manifest, sidecar):
    """Per recorded tick: the sender's post-limiter report, else the publish as a labelled proxy."""
    publish = np.array([row["arm_publish_stamp"] for row in rows], dtype=np.int64)
    requested = np.array([row["action"][:6] for row in rows], dtype=np.float64)
    source = str(manifest.get("arm_effective_source", "publish_proxy"))
    stamp, command, valid = publish.copy(), requested.copy(), np.ones(len(rows), dtype=bool)
    if sidecar.is_file():
        # A promised report that is missing, late, or of another command leaves the tick without an
        # arm command. A tick the sender reports more than once keeps its earliest send.
        sent = {}
        for line in sidecar.read_text().splitlines():
            event = json.loads(line)
            tick = int(event["tick"])
            if tick not in sent or int(event["sent_monotonic_ns"]) < int(sent[tick]["sent_monotonic_ns"]):
                sent[tick] = event
        command, valid = np.full((len(rows), 6), np.nan), np.zeros(len(rows), dtype=bool)
        for index, row in enumerate(rows):
            event = sent.get(int(row["tick"]))
            if event is None:
                continue
            if not np.array_equal(np.asarray(event["limiter_input_q_rad"], dtype=np.float64), requested[index]):
                raise ValueError(
                    f"the arm send report of tick {int(row['tick'])} is of another command than the loop published"
                )
            if 0 <= int(event["sent_monotonic_ns"]) - publish[index] <= ARM_COMMAND_MAX_AGE_NS:
                stamp[index] = int(event["sent_monotonic_ns"])
                command[index] = event["q_rad"]
                valid[index] = True
    elif source != "publish_proxy":
        raise ValueError(f"arm commands were promised from {source}, but the sidecar is missing")
    return stamp, command, valid


def build_arrays(directory, manifest, rows, episode_index):
    """The complete RAW v4 array set of one recorded takeover."""
    n = len(rows)
    k = np.arange(n, dtype=np.int64)
    live = manifest.get("hardware_execution") is True
    hz = float(manifest.get("dataset_hz") or 30.0)

    def column(key, dtype):
        values = [row.get(key) for row in rows]
        if any(value is None for value in values):
            raise ValueError(f"every recorded row needs {key}")
        return np.asarray(values, dtype=dtype)

    state_stamp = column("stamp", np.int64)  # when the tick's observation was taken
    hand_stamp = column("action_stamp", np.int64)  # when the hand command was sent
    arm_stamp, arm_command, arm_valid = join_arm_commands(rows, manifest, Path(directory) / "arm_commands.jsonl")
    # The tick is stamped after both command components were sent, and never before the tick before
    # it. The sender reports in order, so the second clause only guards against report stamps that
    # are not: a report stamped after the next tick's own pushes that tick's stamp, whose ages then
    # read older than they were.
    timestamp = np.maximum.accumulate(np.maximum(hand_stamp, arm_stamp) - k) + k + 1
    arm_state_stamp = np.array([int(row.get("arm_state_stamp") or row["stamp"]) for row in rows], dtype=np.int64)
    # The hand state is the backend's last acknowledged command. Its source time is when the loop
    # took that acknowledgement: after that command was sent, before the next tick. A row whose
    # hand state has no such time is not a valid row.
    hand_state_stamp = np.array(
        [int(row["hand_state_stamp"]) if row.get("hand_state_stamp") is not None else 0 for row in rows],
        dtype=np.int64,
    )
    hand_feedback_valid = hand_state_stamp > 0
    if np.any(hand_feedback_valid & ((hand_state_stamp > state_stamp) | (hand_state_stamp > hand_stamp))):
        raise ValueError("a row's hand state was established after the tick it belongs to")
    observation = np.array([row["observation"] for row in rows], dtype=np.float64)  # canonical
    action = np.array([row["action"] for row in rows], dtype=np.float64)  # policy arm + SDK-user hand
    hand = np.array([row["hand"] for row in rows], dtype=np.float64)  # canonical hand target
    policy_state = np.array([row["policy_state"] for row in rows], dtype=np.float64)
    for name, value, width in (
        ("observation", observation, 17),
        ("action", action, 17),
        ("hand", hand, 11),
        ("policy_state", policy_state, 17),
    ):
        if value.shape != (n, width) or not np.isfinite(value).all():
            raise ValueError(f"recorded {name} must be finite [{n},{width}]")
    mask = np.array([row["expert_mask"] for row in rows], dtype=bool)
    generation = column("generation", np.int64)
    camera_stamp = np.array([row["camera_stamp"] for row in rows], dtype=np.int64)
    camera_index = column("camera_frame", np.int64)
    # The cameras' own numbers and times as they were recorded, each row by role. Nothing stands in
    # for a missing one: no row index for a frame number, no NaN for a device time.
    roles = np.array([row.get("camera_role") or [None, None] for row in rows])
    if not np.all(roles == [role for role, _ in ROLES]):
        raise ValueError("every recorded row needs the camera roles head and right_wrist, in that order")
    camera_number = column("camera_frame_number", np.int64)
    camera_device_ms = column("camera_device_ms", np.float64)
    if (camera_number < 0).any():
        raise ValueError("every recorded row needs both cameras' frame numbers")
    if not np.isfinite(camera_device_ms).all():
        raise ValueError("every recorded row needs both cameras' device timestamps")
    clocks = np.array([row.get("camera_clock") or [None, None] for row in rows])
    if any(len(set(clocks[:, position])) != 1 or not clocks[0, position] for position in range(2)):
        raise ValueError("every recorded row needs each camera's clock domain, the same for the whole episode")
    # Which camera, by role: the serial every row of the episode names, or UNRECORDED when the
    # rows name none (a recording made without it says so; nothing is guessed).
    serials = np.array(
        [[str(value) if value is not None else "" for value in row.get("camera_serial") or ["", ""]] for row in rows]
    )
    if any(len(set(serials[:, position])) > 1 for position in range(2)):
        raise ValueError("a camera's serial changed within the episode")

    arm_sent = arm_command.copy()
    arm_sent[~arm_valid] = np.nan
    # The exact inverse of the command the hand acknowledged (the map takes one hand at a time).
    hand_effective = np.array([HAND_MAP.actual_to_canonical(a) for a in action[:, 6:]], dtype=np.float64)
    hand_goal = hand
    arm_goal = action[:, :6]
    qpos17, qcmd17, desired17 = (
        observation,
        np.concatenate((arm_sent, action[:, 6:]), axis=1),
        np.concatenate((arm_goal, hand_goal), axis=1),
    )
    timeline = FixedRateTimeline(hz, int(state_stamp[0]))
    ones = np.ones(n, dtype=bool)
    arrays = {
        "timestamp_ns": timestamp,
        "timestamp_relative_ns": timestamp - timestamp[0],
        "sampler_wakeup_timestamp_ns": state_stamp,
        "sampler_jitter_ns": state_stamp - np.array([timeline.tick_ns(i) for i in range(n)], dtype=np.int64),
        "arm_q_goal_rad": arm_goal,
        "arm_qcmd_sent_rad": arm_sent,
        "arm_qcmd_source_timestamp_ns": arm_stamp,
        "arm_qcmd_age_ns": timestamp - arm_stamp,
        "arm_qcmd_sequence": k,
        "arm_command_valid": arm_valid,
        "arm_qpos_rad": observation[:, :6],
        "arm_qpos_source_timestamp_ns": arm_state_stamp,
        "arm_qpos_age_ns": timestamp - arm_state_stamp,
        "arm_feedback_sequence": k,
        "arm_feedback_valid": ones,
        "arm_controller_error": np.zeros(n, dtype=np.int64),
        "arm_status": np.zeros(n, dtype=np.int64),
        "arm_feedback_channel": np.asarray(["PI05_CHECKPOINT_BACKEND"] * n),
        "arm_sender_hz": np.full(n, hz),
        "hand_qcmd_retargeted_canonical_rad": hand_goal,
        "hand_qcmd_effective_canonical_rad": hand_effective,
        "hand_qcmd_sdk_deg": np.rad2deg(action[:, 6:]),
        "hand_qcmd_source_timestamp_ns": hand_stamp,
        "hand_qcmd_age_ns": timestamp - hand_stamp,
        "hand_command_sequence": k,
        "hand_command_valid": ones,
        "hand_feedback_sdk_rad": policy_state[:, 6:],  # the hand state the policy was shown
        "hand_feedback_modes": np.full((n, 11), 7, dtype=np.int16),
        "hand_feedback_source_timestamp_ns": hand_state_stamp,
        "hand_feedback_age_ns": np.where(hand_feedback_valid, timestamp - hand_state_stamp, -1),
        "hand_feedback_sequence": k,
        "hand_feedback_valid": hand_feedback_valid,
        "hand_qpos_canonical_rad": observation[:, 6:],
        "hand_feedback_canonical_valid": hand_feedback_valid,
        "robot_qcmd_17d_rad": qcmd17,
        "robot_qcmd_17d_valid": arm_valid,  # the hand acknowledgement is always finite 11D
        "robot_desired_qcmd_17d_rad": desired17,
        "robot_desired_qcmd_17d_valid": ones,
        "robot_qpos_17d_rad": qpos17,
        "robot_qpos_17d_valid": hand_feedback_valid,  # the arm half is always measured
        "tracking_valid": ones,
        "avp_anchored": ones,
        "motion_enabled": ones,
        "estop_latched": np.zeros(n, dtype=bool),
        "telemetry_valid": ones,
        "telemetry_age_ns": timestamp - state_stamp,
        "telemetry_publish_sequence": k,
        "telemetry_publish_timestamp_ns": state_stamp,
        "human_correction_sequence": k + 1,  # the AVP recorder numbers the whole takeover window
        "expert_action_mask": mask,
        "hand_mode_generation": generation,
        "writer_backlog": np.zeros(n, dtype=np.int64),
        "writer_drop_count": np.zeros(n, dtype=np.int64),
    }
    for position, (role, prefix) in enumerate(ROLES):
        arrays.update(
            {
                f"{prefix}_camera_host_timestamp_ns": camera_stamp[:, position],
                f"{prefix}_camera_device_timestamp_ms": camera_device_ms[:, position],
                f"{prefix}_camera_frame_number": camera_number[:, position],
                f"{prefix}_camera_age_ns": timestamp - camera_stamp[:, position],
                f"{prefix}_camera_valid": ones,
                f"{prefix}_rgb_frame_index": camera_index,
                # The role this camera had, and the clock its device timestamps run on.
                f"{prefix}_camera_role": np.asarray(role),
                f"{prefix}_camera_device_clock": np.asarray(str(clocks[0, position])),
            }
        )
    for _, prefix in ROLES:
        arrays.update(
            {
                f"{prefix}_depth_host_timestamp_ns": np.full(n, -1, dtype=np.int64),
                f"{prefix}_depth_device_timestamp_ms": np.full(n, np.nan),
                f"{prefix}_depth_frame_number": np.full(n, -1, dtype=np.int64),
                f"{prefix}_depth_age_ns": np.full(n, -1, dtype=np.int64),
                f"{prefix}_depth_valid": np.zeros(n, dtype=bool),
                f"{prefix}_depth_frame_index": np.full(n, -1, dtype=np.int64),
            }
        )
    width, height = None, None
    first = Path(directory) / "media" / "head" / "rgb" / f"{int(camera_index[0]):06d}.jpg"
    with Image.open(first) as image:
        width, height = image.size
    for position, (_, prefix) in enumerate(ROLES):
        arrays.update(
            {
                f"{prefix}_camera_present": YES,
                f"{prefix}_depth_present": NO,
                f"{prefix}_camera_model": np.asarray("UNRECORDED"),
                f"{prefix}_camera_serial": np.asarray(serials[0, position] or "UNRECORDED"),
                f"{prefix}_camera_width": np.asarray(int(width), dtype=np.int32),
                f"{prefix}_camera_height": np.asarray(int(height), dtype=np.int32),
                f"{prefix}_camera_fps": np.asarray(0, dtype=np.int32),
                f"{prefix}_depth_scale": np.asarray(np.nan),
                f"{prefix}_color_intrinsics": np.full((3, 3), np.nan),
                f"{prefix}_depth_intrinsics": np.full((3, 3), np.nan),
                f"{prefix}_color_format": np.asarray("RGB8"),
                f"{prefix}_depth_format": np.asarray(""),
                f"{prefix}_color_stream_profile": np.asarray(""),
                f"{prefix}_depth_stream_profile": np.asarray(""),
                f"{prefix}_depth_aligned_to": np.asarray("DISABLED"),
                f"{prefix}_extrinsics_to_robot": np.asarray("UNAVAILABLE / NOT CALIBRATED"),
            }
        )
    arrays.update(
        {
            "schema_name": np.asarray(SCHEMA_NAME),
            "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int32),
            "episode_index": np.asarray(int(episode_index), dtype=np.int64),
            "language_instruction": np.asarray(str(manifest.get("language_instruction", ""))),
            "dataset_hz": np.asarray(hz, dtype=np.float64),
            "episode_start_monotonic_ns": np.asarray(int(state_stamp[0]), dtype=np.int64),
            "episode_start_wall_ns": np.asarray(int(manifest.get("started_wall_ns") or 0), dtype=np.int64),
            "episode_stop_request_monotonic_ns": np.asarray(int(timestamp[-1]) + 1, dtype=np.int64),
            "robot_joint_names": np.asarray(ROBOT_JOINT_NAMES),
            "robot_desired_qcmd_semantics": np.asarray(
                "policy desired absolute joint position command before backend safety limiting"
            ),
            "robot_effective_qcmd_semantics": np.asarray(
                "final accepted backend command after safety/limiting/allowlist; "
                "SG100 hand uses SDK user-angle radians"
            ),
            "robot_qcmd_hand_domain": np.asarray(HAND_ACTION_DOMAIN),
            "robot_qpos_semantics": np.asarray(QPOS_SEMANTICS),
            "hand_state_source": np.asarray(HAND_STATE_SOURCE),
            "arm_state_source": np.asarray(ARM_STATE_SOURCE),
            "dataset_status": np.asarray(DATASET_STATUS if live else "SYNTHETIC_TEST_ONLY"),
            "training_ready": NO,
            "hardware_execution": np.asarray(live, dtype=bool),
            "robot_telemetry_present": YES,
            "required_cameras": np.asarray([role for role, _ in ROLES]),
            "camera_modalities": np.asarray("rgb"),
            "record_depth": NO,
            "camera_configuration_mode": np.asarray("DUAL_PRODUCTION"),
            "dual_camera_synchronization": np.asarray("HOST MONOTONIC SOFTWARE ALIGNMENT"),
            "camera_device_clock_domains_shared": NO,
            "sg100_feedback_map_status": np.asarray("F_FB_PENDING"),
            "media_writer_max_backlog": np.asarray(0, dtype=np.int64),
            "media_writer_drop_count": np.asarray(0, dtype=np.int64),
            "media_writer_error_count": np.asarray(0, dtype=np.int64),
            "telemetry_received_packets": np.asarray(n, dtype=np.int64),
            "telemetry_sequence_gap_count": np.asarray(0, dtype=np.int64),
            "telemetry_publish_hz_requested": np.asarray(hz, dtype=np.float64),
            "capture_source": np.asarray(CAPTURE_SOURCE),
        }
    )
    arrays["telemetry_publish_hz_effective"] = np.asarray(
        telemetry_rate_diagnostics(arrays)["telemetry_effective_hz"], dtype=np.float64
    )
    # How the takeover ended and what its grasp mode stood on, in the arrays themselves: the curator and
    # the export read them here, where the RAW identity's digest of the arrays covers them, and compare
    # them with the sidecar beside the media. A takeover is never training-ready as recorded; whether its
    # end was confirmed by a measured posture (``measured_posture``) or only by the session and this
    # request's acknowledgement is what decides its formal use later, and it is stated, not inferred.
    finish = _status(directory).get("finish") or {}
    arrays.update(
        {
            "takeover_finish_basis": np.asarray(str(finish.get("finish_basis") or "none")),
            "takeover_physical_confirmation": np.asarray(str(finish.get("physical_state") or "unknown")),
            "takeover_mode_source_trusted": np.asarray(
                (manifest.get("grasp_mode_source") or {}).get("trusted") is True, dtype=bool
            ),
        }
    )
    arrays.update(FreshnessThresholds().as_metadata())
    return arrays


def _status(directory):
    """The recorder's status of the recording under ``directory``, or an empty dict without one."""
    path = Path(directory) / offline_dagger.STATUS_FILE if directory is not None else None
    return json.loads(path.read_text()) if path is not None and path.is_file() else {}


def sidecar(manifest, directory=None):
    """What the AVP curator reads from the media directory; real and simulated takeovers differ in two flags."""
    return {
        "episode_tags": ["dagger"],
        "episode_source": "online_takeover",
        "label_contract": "hand_only_v1",
        "input_source": "glove",
        "input_device": "forsense_g7",
        "simulation": manifest.get("simulation") is not False,
        "hardware_execution": manifest.get("hardware_execution") is True,
        "robot_qcmd_hand_domain": HAND_ACTION_DOMAIN,
        "state_hand_domain": "canonical_rad",
        "hand_state_source": HAND_STATE_SOURCE,
        "arm_state_source": ARM_STATE_SOURCE,
        "state_semantics": QPOS_SEMANTICS,
        "capture_source": CAPTURE_SOURCE,
        "arm_effective_source": manifest.get("arm_effective_source"),
        # The inference request each recorded action came from, when the recording kept them.
        "policy_request_log": "policy_requests.jsonl"
        if (Path(directory) / "policy_requests.jsonl").is_file()
        else None,
        "camera_time_contract": manifest.get("camera_time_contract"),
        # What the grasp mode stood on and how the end of the takeover was confirmed, in the recorder's
        # own words. A live takeover that started without a trusted reading, or finished without a
        # measured posture, says so here (by the user's requirement of 2026-12-17 it is not refused).
        "grasp_mode_source": manifest.get("grasp_mode_source"),
        "finish": _status(directory).get("finish"),
        "provenance_note": NOTE,
    }


def write_raw_episode(directory, raw_root):
    """Write one finished hook recording as the next RAW v4 episode under ``raw_root``."""
    directory, raw_root = Path(directory), Path(raw_root)
    manifest, rows = load_recording(directory)
    if not str(manifest.get("language_instruction", "")).strip():
        raise ValueError(f"{directory}: the recording has no language instruction")
    episode_index = scan_next_episode_index(raw_root)
    arrays = build_arrays(directory, manifest, rows, episode_index)
    raw_root.mkdir(parents=True, exist_ok=True)
    pending = raw_root / f".pending_media_{uuid.uuid4().hex}"
    try:
        shutil.copytree(directory / "media", pending)
        report = validate_episode(
            arrays,
            media_root=pending,
            writer_drop_count=0,
            writer_error_count=0,
            telemetry_sequence_gap_count=0,
        )
        if report.errors:
            raise ValueError(f"{directory}: not a valid RAW v4 episode: " + "; ".join(report.errors))
        arrays["validation_quality"] = np.asarray(report.quality)
        (pending / "metadata.json").write_text(json.dumps(sidecar(manifest, directory), ensure_ascii=False) + "\n")
        requests = directory / "policy_requests.jsonl"
        if requests.is_file():  # the inference requests of the recorded actions, next to the media
            shutil.copy2(requests, pending / requests.name)
        raw, media = save_episode_atomic(raw_root, episode_index, arrays, pending)
    finally:
        shutil.rmtree(pending, ignore_errors=True)
    # The identity of the recording, taken as it completes: what the curator, the export and the merge
    # compare this RAW episode with from here on (sg100_teleop.data_collection.source_contract). A change
    # to it afterwards is a refusal there, never a new identity.
    identity = {
        **contract.raw_identity(raw, media),
        "stage": "recording",
        "established_by": "scripts.biyi_real.dagger_raw.write_raw_episode",
        "dataset_status": str(arrays["dataset_status"]),
        "hardware_execution": manifest.get("hardware_execution") is True,
        "simulation": manifest.get("simulation") is not False,
    }
    contract.recording_identity_path(raw).write_text(json.dumps(identity, sort_keys=True) + "\n")
    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recording", type=Path, help="an episode directory of the DAgger hook")
    parser.add_argument("--raw-root", type=Path, required=True, help="where data-engineering finds the batch")
    args = parser.parse_args(argv)
    print(write_raw_episode(args.recording, args.raw_root))


if __name__ == "__main__":
    main()
