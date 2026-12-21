"""Lifecycle adapter between the canonical G7 session and the runner.

Used by the offline rehearsal with simulated devices and, with ``live=True``, by the
runner started with ``--g7-dagger``. ``live`` says the episode ran on real hardware; it
is still not training-ready.

The session and its feedback are canonical radians; the checkpoint hand backend
takes SG100 SDK-user radians. The outbound hardware map (``SG100HardwareMap``,
the same F_cmd the AVP line applies once at the vendor boundary) converts at
that boundary only. Live, the conversion also clips to the backend's own SDK-user
range: the canonical range is wider than the vendor's at seven joint corners, and a
command the backend clipped itself would come back acknowledged differently. Rows
keep the canonical state and target next to the SDK-user action, and the arm side
keeps the backend's own ``ArmCommandSent`` events. RAW media uses the AVP bounded
writer. The manifest marks no episode training-ready.
"""

import json
from pathlib import Path
import time

import numpy as np

ARM_COMMAND_MAX_AGE_NS = 100_000_000  # RAW max_arm_command_age_ns


class OfflineDagger:
    def __init__(
        self,
        session,
        feedback_provider,
        directory,
        *,
        live=False,
        sdk_user_range_rad=None,
        language_instruction="",
        dataset_hz=None,
    ):
        self.session = session
        self.feedback_provider = feedback_provider
        self.directory = Path(directory)
        self.live = bool(live)
        # Kept in the manifest: the task and the rate the control loop ran at, for the RAW episode.
        self.language_instruction = str(language_instruction)
        self.dataset_hz = None if dataset_hz is None else float(dataset_hz)
        if self.live and sdk_user_range_rad is None:
            raise ValueError("a live recorder needs the hand backend's SDK-user range")
        self.sdk_low_rad = self.sdk_high_rad = None
        if sdk_user_range_rad is not None:
            self.sdk_low_rad, self.sdk_high_rad = (np.asarray(bound, dtype=np.float64) for bound in sdk_user_range_rad)
        if self.directory.exists():
            raise ValueError("episode must not already exist")
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        # Readiness probe contains no observations, images or actions.
        probe = self.directory.parent / ("." + self.directory.name + ".probe")
        with probe.open("x"):
            pass
        probe.unlink()
        # Resolved here rather than on the first recorded tick, which is latency bounded.
        from sg100_teleop.control.g7_intervention import expert_mask
        from sg100_teleop.data_collection.vla_raw_writer import BoundedMediaWriter
        from sg100_teleop.robot.sg100_driver import SG100HardwareMap

        self.map = SG100HardwareMap()
        self.expert_mask = expert_mask
        self.media_writer = BoundedMediaWriter
        self.media = None
        self.file = None
        self.arm_file = None
        self.first_tick = None
        self.last_tick = None
        self.pending = None
        self.rows = []
        self.closed = False
        self.key = ""

    def to_checkpoint(self, canonical):
        """Canonical hand command -> SG100 SDK-user radians, converted once here."""
        sdk_user = self.map.canonical_to_actual(np.asarray(canonical, dtype=np.float64))
        if self.sdk_low_rad is not None:
            sdk_user = np.clip(sdk_user, self.sdk_low_rad, self.sdk_high_rad)
        return sdk_user

    def to_canonical(self, checkpoint):
        """Mock device only: the exact algebraic inverse of the outbound map."""
        return self.map.actual_to_canonical(np.asarray(checkpoint, dtype=np.float64))

    def select(self, now, policy, observation):
        if self.closed:
            raise RuntimeError("recorder closed")
        if self.media and self.media.error_count:
            raise RuntimeError("camera writer failed")
        frames = observation.get("_offline_camera_frames", ())
        if len(frames) != 2 or any(not 0 <= now - frame.host_receive_monotonic_ns <= 100_000_000 for frame in frames):
            raise RuntimeError("stale or unstamped camera frames")
        feedback = self.feedback_provider(now)
        before = len(self.session.rows)
        canonical = np.asarray(self.session.tick(now, policy, feedback, self.key), dtype=np.float64)
        self.key = ""
        policy_state = np.asarray(observation["state"], dtype=np.float64)
        if policy_state.shape != (17,) or not np.isfinite(policy_state).all():
            raise RuntimeError("policy observation must be finite 17D")
        # The row is labelled with what the policy saw, so it has to be this tick's state.
        if not (
            np.allclose(policy_state[:6], feedback.state[:6], atol=1e-6, rtol=0)
            and np.allclose(policy_state[6:], self.to_checkpoint(feedback.state[6:]), atol=1e-6, rtol=0)
        ):
            raise RuntimeError("policy observation differs from the session state")
        submitted = canonical.copy()
        submitted[6:] = self.to_checkpoint(canonical[6:])
        self.pending = (self.session.rows[before:], observation, submitted, policy_state, now)
        return submitted

    def record_arm_events(self, events):
        """Keep post-limiter arm sends of recorded ticks; the exporter joins them by tick."""
        if self.arm_file is None or not events:
            return
        latest = max(int(event.command_bundle_id) for event in events)
        for event in events:
            tick = int(event.command_bundle_id)
            if self.first_tick <= tick <= self.last_tick:
                self.arm_file.write(
                    json.dumps(
                        {
                            "tick": tick,
                            "command_sequence": int(event.command_sequence),
                            "sent_monotonic_ns": int(event.sent_monotonic_ns),
                            "source_timestamp_ns": int(event.source_timestamp_ns),
                            "target_sequence": int(event.target_sequence),
                            "q_rad": np.asarray(event.q_rad, dtype=np.float64).tolist(),
                            "limiter_input_q_rad": np.asarray(event.limiter_input_q_rad, dtype=np.float64).tolist(),
                        }
                    )
                    + "\n"
                )
        self.arm_file.flush()
        if self.closed and self.last_tick is not None and latest >= self.last_tick:
            # Rows are complete and the last recorded tick has its send report.
            self.arm_file.close()
            self.arm_file = None

    def committed(self, result, arm, *, tick, arm_publish_stamp, arm_events=None):
        if self.pending is None:
            raise RuntimeError("no selected command")
        rows, observation, submitted, policy_state, now = self.pending
        self.pending = None
        self.last_tick = tick
        effective = np.asarray(result.effective_checkpoint_qcmd_rad, dtype=np.float64)
        if effective.shape != (11,) or not np.isfinite(effective).all():
            raise RuntimeError("hand acknowledgement must be finite 11D")
        # A simulated hand echoes its command exactly. The real backend converts through
        # degrees and slews by the session's own step, so live allows rounding noise only.
        tolerance = 1e-9 if self.live else 0.0
        if not np.allclose(effective, submitted[6:], atol=tolerance, rtol=0):
            raise RuntimeError("hand command acknowledgement differs")
        arm = np.asarray(arm, dtype=np.float64)
        if not np.array_equal(arm, submitted[:6]):
            raise RuntimeError("arm command differs")
        for source_row in rows:
            if not self.rows and not source_row["supervised"]:
                continue
            if self.media is None:
                self.directory.mkdir()
                self.media = self.media_writer(self.directory / "media", camera_modalities=("rgb",))
                self.file = (self.directory / "frames.jsonl").open("x")
                if arm_events is not None:  # only a backend with a sender report gets a sidecar
                    self.arm_file = (self.directory / "arm_commands.jsonl").open("x")
                self.first_tick = tick
                (self.directory / "manifest.json").write_text(
                    json.dumps(
                        {
                            "episode_source": "online_takeover",
                            "input_source": "g7",
                            "simulation": not self.live,
                            "hardware_execution": self.live,
                            "training_ready": False,
                            "label_contract": "hand_only",
                            "coordinate_mapping": "canonical_to_sdk_user",
                            "robot_qcmd_hand_domain": "sdk_user_rad",
                            "state_hand_domain": "canonical_rad",
                            "policy_state_hand_domain": "sdk_user_rad",
                            "arm_effective_source": (
                                "arm_commands.jsonl" if arm_events is not None else "publish_proxy"
                            ),
                            "language_instruction": self.language_instruction,
                            "dataset_hz": self.dataset_hz,
                            "started_wall_ns": time.time_ns(),
                        }
                    )
                )
            mask = np.array(self.expert_mask(source_row, self.session.shape.index_of))
            index = len(self.rows)
            frames = observation["_offline_camera_frames"]
            if not self.media.enqueue(index, *frames):
                raise RuntimeError("camera queue full")
            row = dict(
                source_row,
                tick=tick,
                policy_state=policy_state.copy(),
                # Arm: the policy's request, kept as a record. Hand: the effective SDK-user command.
                action=np.concatenate((arm, effective)),
                actual_arm=arm.copy(),
                expert_mask=mask,
                camera_stamp=[frame.host_receive_monotonic_ns for frame in frames],
                camera_frame_number=[int(frame.frame_number) for frame in frames],
                camera_device_ms=[float(frame.device_timestamp_ms) for frame in frames],
                camera_frame=index,
                action_stamp=getattr(result, "sent_monotonic_ns", None),
                arm_publish_stamp=arm_publish_stamp,
                # When the measured arm state the policy was shown had arrived.
                arm_state_stamp=observation.get("_offline_arm_state_stamp"),
            )
            self.file.write(json.dumps(row, default=lambda a: a.tolist()) + "\n")
            self.file.flush()
            self.rows.append(row)

    def finish(self):
        """Rows and media are complete; the last tick's send report is still in flight."""
        self.closed = True
        self.pending = None
        if self.file:
            self.file.close()
            self.file = None
        if self.media:
            self.media.close()
            self.media.wait_written(len(self.rows))
            self.media = None

    def close(self):
        self.finish()
        if self.arm_file:
            self.arm_file.close()
            self.arm_file = None


def export_mock_windows(directory, horizon):
    """Local acceptance interface only, always ineligible for real training."""
    directory = Path(directory)
    if horizon < 1:
        raise ValueError("horizon must be positive")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("simulation") is not True or manifest.get("training_ready") is not False:
        raise ValueError("only explicitly synthetic test episodes accepted")
    rows = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    windows = []
    for start in range(len(rows) - horizon + 1):
        chunk = rows[start : start + horizon]
        if all(
            row["supervised"]
            and row["mode"] == chunk[0]["mode"]
            and row["hand_source"] == "g7"
            and row.get("generation") == chunk[0].get("generation")
            for row in chunk
        ):
            windows.append(chunk)
    return {
        "episode_source": manifest["episode_source"],
        "simulation": True,
        "training_ready": False,
        "windows": windows,
    }
