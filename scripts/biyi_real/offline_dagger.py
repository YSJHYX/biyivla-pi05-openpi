"""Lifecycle adapter between the canonical G7 session and the runner.

Used by the offline rehearsal with simulated devices and, with ``live=True``, by the
runner started with ``--g7-dagger``. ``live`` says the episode ran on real hardware; it
is still not training-ready.

The session and its feedback are canonical radians; the checkpoint hand backend
takes SG100 SDK-user radians. The outbound hardware map (``SG100HardwareMap``,
the same F_cmd the AVP line applies once at the vendor boundary) converts at
that boundary only. Live, the conversion also clips to the backend's own SDK-user
range: the canonical range is wider than the vendor's at a few joint corners, and a
command the backend clipped itself would come back acknowledged differently. Rows
keep the canonical state and target next to the SDK-user action, and the arm side
keeps the backend's own ``ArmCommandSent`` events. RAW media uses the AVP bounded
writer. The manifest marks no episode training-ready.

Lifecycle, in the order a run ends:

* the control thread never writes a file: it hands each row and each send report to a writer
  thread through a bounded queue, so a slow or stuck disk holds up a recording, never a tick or a stop;
* ``finish()`` says the rows are complete, in memory; the writer closes the frames file after the
  rows it still holds, and keeps the arm sidecar for the last tick's send report;
* ``end()`` appends nothing more, and after the devices were stopped it waits, bounded by
  ``RECORDING_DRAIN_TIMEOUT_S``, for the writer to write what it holds and close; a writer that
  does not finish leaves the recording incomplete;
* ``drain_media()`` waits for the JPEG writer, bounded by ``MEDIA_DRAIN_TIMEOUT_S``; a writer
  that has not finished by then is stuck and the recording stays incomplete;
* ``finalize()`` is both plus ``status.json``, which says whether the recording is complete.

A takeover that finished normally runs ``finalize()`` in the runner's archive thread, off the
control thread. An unfinished one is finalized by the cleanup, after the devices were stopped.
Only a complete recording is written as a RAW episode.
"""

import json
import os
from pathlib import Path
import queue
import shutil
import tempfile
import threading
import time

import numpy as np

from scripts.biyi_real.checkpoint_hand_backend import explain_acceptance

ARM_COMMAND_MAX_AGE_NS = 100_000_000  # RAW max_arm_command_age_ns
# Lines the writer may owe the control thread (about two per tick). A backlog that stays full for
# RECORDING_BACKLOG_WAIT_S is a fault of the recording: the control thread waits that long for a
# slot at the very most, and never longer.
RECORDING_BACKLOG_MAX = 4096
RECORDING_BACKLOG_WAIT_S = 0.25
# After the devices were stopped, how long the end of a recording waits for its writer.
RECORDING_DRAIN_TIMEOUT_S = 10.0
# A writer that has not written every queued frame by then is stuck. Nothing waits longer.
MEDIA_DRAIN_TIMEOUT_S = 30.0
STATUS_FILE = "status.json"
# What a recorded tick needs of its two cameras, and what may be compared with what, is said by
# CAMERA_TIME_CONTRACT below.
CAMERA_ROLES = ("head", "right_wrist")
# Versions of the hook recording. 2 carries each camera's role and clock domain on every row and
# the manifest's ``recording_format``; 3 also when each row's hand state was established; 4 also
# which inference request and chunk row each action comes from (``policy_requests.jsonl``), what the
# backend made of each hand command, and the camera time contract. A recording of an older format is
# not re-read as if it had.
RECORDING_FORMAT = 4


# A device time is a verified one only with the clock it runs on. These say nothing and stand for
# nothing: a frame that reports one of them is refused for a recording.
UNVERIFIED_CLOCKS = ("", "unknown", "unrecorded", "none", "null", "nan")
DEVICE_TIME_MAX_MS = 1e13  # about 317 years in milliseconds: beyond it is not a timestamp
FRAME_REUSE_MAX_TICKS = 2  # one frame may serve this many ticks in a row; more and it is stale
# The thresholds below are engineering bounds. None of them has been validated against the real
# cameras' age and skew distribution; they need a measurement on the station.
CAMERA_MAX_AGE_NS = 100_000_000
CAMERA_MAX_SKEW_NS = 50_000_000
CAMERA_TIME_CONTRACT = {
    "device_timestamp_unit": "ms",
    "host_clock": "monotonic",
    "comparable_directly": (
        "host_receive_monotonic_ns: one clock for both cameras, the control loop and the hand and arm sends"
    ),
    "comparable_within_one_camera_only": (
        "device_timestamp_ms: each camera's own clock (its device_clock); two cameras' device "
        "milliseconds are never compared with each other"
    ),
    "frame_age_max_ms": CAMERA_MAX_AGE_NS // 1_000_000,
    "skew_max_ms": CAMERA_MAX_SKEW_NS // 1_000_000,
    "frame_reuse_max_consecutive_ticks": FRAME_REUSE_MAX_TICKS,
    "thresholds_validated_on_real_hardware": False,
}


def frame_serial(frame, position, serials):
    """Which camera ``frame`` came from: its own serial when it carries one, else the one the loop
    kept beside it (``serials``, per frame), else nothing."""
    own = getattr(frame, "serial", None)
    if own is not None:
        return str(own)
    if serials is not None and position < len(serials) and serials[position] is not None:
        return str(serials[position])
    return None


def camera_fault(
    frames, now, previous, *, identities=None, clocks=None, reuse=None, serials=None, require_identity=False
):
    """Why the frames of a tick cannot be recorded, or None.

    Both cameras, by role: the head and the wrist, each fresh by this host's clock, the two no
    further apart than a frame and a half, numbered, stamped in milliseconds on a clock the frame
    names, and from the camera they were configured as. A frame without its camera's own time, or
    whose clock is not named, is refused: nothing stands in for it, not this host's clock, a zero,
    the word "unknown" or an estimate. The camera's time and frame number never run backwards, its
    identity and its clock never change within a recording, and one frame may serve at most
    ``FRAME_REUSE_MAX_TICKS`` ticks in a row. The device times of the two cameras are not compared:
    they run on different clocks. Which camera a frame came from is its own ``serial`` or, for a
    frame that carries none, ``serials[position]``. ``require_identity`` (a live recording) refuses
    a frame whose camera is not named: which camera it came from could then be neither recorded nor
    checked for a change.
    """
    if len(frames) != len(CAMERA_ROLES):
        return f"stale or unstamped camera frames: {len(frames)} frames, need the head and the wrist"
    roles = tuple(getattr(frame, "role", None) for frame in frames)
    if roles != CAMERA_ROLES:
        return f"stale or unstamped camera frames: roles {roles}, need {CAMERA_ROLES}"
    for position, frame in enumerate(frames):
        age = now - int(frame.host_receive_monotonic_ns)
        if not 0 <= age <= CAMERA_MAX_AGE_NS:
            return f"stale or unstamped camera frames: {frame.role} is {age / 1e6:.1f} ms old"
        device = getattr(frame, "device_timestamp_ms", None)
        if device is None or not np.isfinite(float(device)):
            return (
                f"camera frames without a device timestamp: {frame.role}; the camera server gives "
                "none, and nothing may stand in for it"
            )
        if not 0.0 <= float(device) < DEVICE_TIME_MAX_MS:
            return f"camera frames with a device time that is not a timestamp: {frame.role} {device!r} ms"
        number = getattr(frame, "frame_number", None)
        if not isinstance(number, int | np.integer) or number < 0:
            return f"camera frames without a frame number: {frame.role}"
        clock = str(getattr(frame, "device_clock", "") or "").strip()
        if clock.strip().lower() in UNVERIFIED_CLOCKS:
            return (
                f"camera frames without a verified clock domain: {frame.role} reports {clock!r}; the "
                "device timestamp has no clock it can be read on"
            )
        if clocks is not None:
            known = clocks.get(frame.role)
            if known is None:
                clocks[frame.role] = clock
            elif known != clock:
                return f"camera {frame.role} changed its clock domain within the recording: {known!r} to {clock!r}"
        identity = frame_serial(frame, position, serials) or ""
        if require_identity and not identity:
            return (
                f"camera frames without a serial: {frame.role} does not say which camera it came from; "
                "its identity can be neither recorded nor checked"
            )
        if identities is not None:
            known = identities.get(frame.role)
            if known is None:
                identities[frame.role] = identity
            elif known != identity:
                return f"camera {frame.role} changed identity within the recording: {known!r} to {identity!r}"
        before = previous.get(frame.role)
        if before is not None and (float(device) < before[0] or int(number) < before[1]):
            return f"camera {frame.role} time or frame number went backwards"
        if reuse is not None:
            # How many ticks in a row this frame has served, this one included.
            same = before is not None and int(number) == before[1]
            reuse[frame.role] = reuse.get(frame.role, 0) + 1 if same else 1
            if reuse[frame.role] > FRAME_REUSE_MAX_TICKS:
                return f"camera {frame.role} frame {int(number)} served {reuse[frame.role]} ticks in a row"
    skew = abs(int(frames[0].host_receive_monotonic_ns) - int(frames[1].host_receive_monotonic_ns))
    if skew > CAMERA_MAX_SKEW_NS:
        return f"stale or unstamped camera frames: the head and the wrist are {skew / 1e6:.1f} ms apart"
    return None


def _delivered(sdk_user_rad):
    """A hand command as the SDK frame carries it: float32 degrees."""
    return np.rad2deg(np.asarray(sdk_user_rad, dtype=np.float64)).astype(np.float32)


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
        hand_slew_rad_s=4.0,
        mode_source=None,
        allow_simulated_sources=False,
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
        self.first_tick = None
        self.last_tick = None
        self.pending = None
        self.rows = []
        self.closed = False
        self.key = ""
        # The arm command published on each recorded tick, by tick: a send report of that tick
        # must be of exactly that command.
        self.published = {}
        self.last_effective = None  # the last acknowledged hand command as the SDK frame carries it
        self.last_effective_rad = None  # the same in float64, as the backend acknowledged it
        self.hand_slew_rad_s = float(hand_slew_rad_s)  # the backend's velocity limit
        self.dt_s = 1.0 / float(dataset_hz) if dataset_hz else 1.0 / 30.0
        self.mode_source = dict(mode_source or {"kind": None})  # what the grasp mode was read from
        self.allow_simulated_sources = bool(allow_simulated_sources)
        self.finish_confirmation = None  # what the end of the takeover stood on, set by the runner
        self.media_status = None  # what drain_media() found, once it ran
        self.finalized = False
        self.camera_stamp = {}  # per role: the device time and frame number last recorded
        self.camera_identity = {}  # per role: the camera's serial, as first recorded
        self.camera_clock = {}  # per role: the clock its device time runs on, as first recorded
        self.camera_reuse = {}  # per role: how many ticks in a row the same frame has served
        self.chunks = {}  # per installed chunk: the inference request that produced it (one record)
        self.row_ticks = []  # the tick of each row, as the sidecar's reports name ticks
        self.publish_ns = {}  # per recorded tick: when its arm target was published
        self.late_ticks = set()  # recorded ticks the sender reports sending too late to be their command
        self.loop_end = None  # why the control loop ended, as the loop itself said (memory only)
        self.stop_report = None  # the devices' stop report, once the devices were stopped
        # The control thread never writes a file. It hands the rows and the send reports to a writer
        # thread through a bounded queue, so a slow or stuck disk holds up a recording, never a control
        # tick or a stop. The writer owns the files; these tell what became of what it was handed.
        self._queue = queue.Queue(maxsize=RECORDING_BACKLOG_MAX)
        self._writer = None
        self._rows_ended = threading.Event()
        self._end_requested = threading.Event()
        self._written = threading.Event()  # set by the writer when it has ended
        self.file = self.arm_file = self.requests = None  # the writer's, while it has them open
        self.manifest_written = False
        self.sidecar_promised = False  # the first row came from a backend that reports its sends
        self.reported_ticks = set()  # recorded ticks with a send report received
        self.multi_send_ticks = set()  # ... sent more than once (the sender streams faster than the loop)
        self.duplicate_report_ticks = set()  # ... with the same send report received twice
        self._report_ids = set()  # (tick, command sequence) of every report received
        self.last_report_tick = None  # the newest recorded tick whose report was received
        self.arm_reports_complete = False  # set by the writer once the sidecar is closed, every report in
        self.write_error = None  # why the writer could not write, as text
        self.writer_stuck = False  # the writer did not end within the bound

    def _enqueue(self, *items):
        """Hand lines to the writer. A backlog that stays full for the bound is a fault of the
        recording; the control thread never waits longer than that, and never for a file."""
        try:
            for item in items:
                self._queue.put(item, timeout=RECORDING_BACKLOG_WAIT_S)
        except queue.Full:
            raise RuntimeError(
                f"recording backlog full ({RECORDING_BACKLOG_MAX} lines unwritten for "
                f"{RECORDING_BACKLOG_WAIT_S:g} s): the writer does not write"
            ) from None
        if self._writer is None:
            self._writer = threading.Thread(target=self._write, name="dagger-recording-writer", daemon=True)
            self._writer.start()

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
        serials = observation.get("_offline_camera_serials")
        fault = camera_fault(
            frames,
            now,
            self.camera_stamp,
            identities=self.camera_identity,
            clocks=self.camera_clock,
            reuse=self.camera_reuse,
            serials=serials,
            require_identity=self.live,
        )
        if fault:
            raise RuntimeError(fault)
        if self.media is None and self.first_tick is None and not self.rows:
            # The takeover's first tick: its writer is running before anything of the takeover is
            # applied, so a recording that cannot be made refuses the takeover instead of failing
            # once the hand has changed hands.
            self._open_media()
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
        for frame in frames:
            self.camera_stamp[frame.role] = (float(frame.device_timestamp_ms), int(frame.frame_number))
        # Which inference request the policy's action of this tick comes from, as the loop knows it.
        source = observation.pop("_offline_policy_source", None)
        self.pending = (
            self.session.rows[before:],
            observation,
            submitted,
            policy_state,
            now,
            source,
            np.asarray(policy, dtype=np.float64).copy(),
        )
        return submitted

    def policy_request(self, source, tick):
        """Keep one record of the request whose action ``source`` comes from, the first time a tick
        executes one of its rows.

        One record a request, however many rows execute its actions. ``before_recording`` says the
        request was made before the first recorded tick: the policy was already running, and a
        request from before the recording's first row is marked, not passed off as made during it.
        What it keeps of that time is this one record (the state and the frames' identity), no
        image and no history. A chunk installed without any record of its request says so
        (``request_known`` false); nothing is put in the request's place.
        """
        index = int(source["chunk"])
        if index in self.chunks:
            return
        request = source.get("request")
        if request is None:
            record = {
                "chunk": index,
                "request_known": False,
                "before_recording": True,
                "policy_request_id": source.get("policy_request_id"),
                "note": "installed without a record of its request; nothing is put in its place",
            }
        else:
            first = self.first_tick  # the recording's first recorded tick; set before any row is
            record = dict(
                request,
                chunk=index,
                discarded_rows=int(source.get("discarded_rows") or 0),
                first_recorded_tick=tick,
                request_known=True,
                before_recording=bool(first is None or int(request["request_tick"]) < int(first)),
            )
        self.chunks[index] = record
        self._enqueue(("request", json.dumps(record)))

    def _open_media(self):
        """The recording directory and its JPEG writer, ready before anything is recorded."""
        self.directory.mkdir()
        try:
            self.media = self.media_writer(self.directory / "media", camera_modalities=("rgb",))
        except BaseException:
            shutil.rmtree(self.directory, ignore_errors=True)  # nothing is recorded: leave nothing
            raise

    def record_arm_events(self, events):
        """Keep post-limiter arm sends of recorded ticks; the exporter joins them by tick.

        Memory only: what is kept is handed to the writer. A report of a tick this loop published
        must be of exactly that command. Which recorded ticks got a report, and which got more than
        one, is remembered tick by tick: the last one alone says nothing about the others.
        """
        for event in events:
            published = self.published.get(int(event.command_bundle_id))
            if published is not None and not np.array_equal(
                np.asarray(event.limiter_input_q_rad, dtype=np.float64), published
            ):
                # The sender sent something else than what this loop published on that tick.
                raise RuntimeError("arm send report differs from the published command")
        if not self.sidecar_promised or self.finalized or self.arm_reports_complete:
            # The backend that recorded the first row reports no sends, or the recording is over
            # with its sidecar closed: a report that comes now belongs to no row that needs it.
            return
        lines = []
        for event in events:
            tick = int(event.command_bundle_id)
            if self.first_tick is not None and self.first_tick <= tick <= (self.last_tick or -1):
                identity = (tick, int(event.command_sequence))
                if identity in self._report_ids:
                    self.duplicate_report_ticks.add(tick)
                    continue  # the same send, reported twice, is not a second send
                self._report_ids.add(identity)
                if tick in self.reported_ticks:
                    self.multi_send_ticks.add(tick)  # the 100 Hz sender sends a 30 Hz target more than once
                elif int(event.sent_monotonic_ns) - self.publish_ns[tick] > ARM_COMMAND_MAX_AGE_NS:
                    # The sender sent this tick's target too late for it to be that tick's command. (A
                    # report drained late says when it was sent, and that time is what is judged.)
                    self.late_ticks.add(tick)
                # Counted at once: a second report of the same tick in this batch is a second send.
                self.reported_ticks.add(tick)
                lines.append(
                    (
                        "arm",
                        (
                            tick,
                            json.dumps(
                                {
                                    "tick": tick,
                                    "command_sequence": int(event.command_sequence),
                                    "sent_monotonic_ns": int(event.sent_monotonic_ns),
                                    "source_timestamp_ns": int(event.source_timestamp_ns),
                                    "target_sequence": int(event.target_sequence),
                                    "q_rad": np.asarray(event.q_rad, dtype=np.float64).tolist(),
                                    "limiter_input_q_rad": np.asarray(
                                        event.limiter_input_q_rad, dtype=np.float64
                                    ).tolist(),
                                }
                            )
                            + "\n",
                        ),
                    )
                )
                self.last_report_tick = max(self.last_report_tick or -1, tick)
        if lines:
            self._enqueue(*lines)

    def loop_ending(self, reason):
        """The control loop is ending. Memory only: nothing is written, nothing waits."""
        self.loop_end = str(reason)

    def archive_ready(self):
        """Whether the recording can be written as a RAW episode now, by what the control thread knows:
        the rows are complete, and every sidecar report the last tick needs has been received."""
        return (
            self.closed
            and bool(self.rows)
            and self.last_tick is not None
            and (
                not self.sidecar_promised
                or (self.last_report_tick is not None and self.last_report_tick >= self.last_tick)
            )
        )

    @staticmethod
    def _open_lines(path):
        """A recording file opened for writing; it must not exist yet."""
        return path.open("x")

    def _write(self):
        """The writer thread. It alone opens, writes, flushes and closes the recording's files.

        It ends when the end is requested and the queue is empty. A write that fails is remembered
        as text and the recording cannot be complete; the writer goes on, so the queue is freed.
        """
        written_reports = set()
        last_written_report = None

        def fail(exc):
            self.write_error = f"{type(exc).__name__}: {exc}"
            print(f"[G7-DAGGER] recording could not be written: {self.write_error}", flush=True)

        def close_frames():
            for name in ("file", "requests"):
                handle = getattr(self, name)
                if handle is not None:
                    handle.close()
                    setattr(self, name, None)

        def close_sidecar():
            nonlocal last_written_report
            if self.arm_file is not None:
                self.arm_file.close()
                self.arm_file = None
            self.arm_reports_complete = (
                self.write_error is None
                and last_written_report is not None
                and last_written_report >= (self.last_tick or -1)
            )

        while True:
            try:
                kind, payload = self._queue.get(timeout=0.02)
            except queue.Empty:
                if self._end_requested.is_set():
                    break
                if self._rows_ended.is_set():
                    # Everything handed over before the rows ended is written. While rows still come,
                    # the newest tick's report is in on every tick: that closes nothing.
                    close_frames()
                    if (
                        self.arm_file is not None
                        and last_written_report is not None
                        and last_written_report >= (self.last_tick or -1)
                    ):
                        close_sidecar()
                continue
            try:
                if kind == "manifest":
                    (self.directory / "manifest.json").write_text(payload)
                    self.manifest_written = True
                elif kind == "request":
                    if self.requests is None:
                        self.requests = self._open_lines(self.directory / "policy_requests.jsonl")
                    self.requests.write(payload + "\n")
                    self.requests.flush()
                elif kind == "row":
                    if self.file is None:
                        self.file = self._open_lines(self.directory / "frames.jsonl")
                    self.file.write(json.dumps(payload, default=lambda a: a.tolist()) + "\n")
                    self.file.flush()
                elif kind == "arm":
                    tick, line = payload
                    if self.arm_file is None:
                        self.arm_file = self._open_lines(self.directory / "arm_commands.jsonl")
                    self.arm_file.write(line)
                    self.arm_file.flush()
                    written_reports.add(tick)
                    # The newest tick written, not the last line: a report drained late is written
                    # after the reports of later ticks.
                    last_written_report = max(last_written_report or -1, tick)
            except Exception as exc:
                fail(exc)
        close_frames()
        close_sidecar()
        self._written.set()

    def committed(self, result, arm, *, tick, arm_publish_stamp, arm_events=None, posture=None):
        """Record what became of the selected command. Returns how the acknowledged hand command
        differs from the submitted one (``{"difference": None | "range" | "slew" | ...}``), for the
        session to continue from what was accepted."""
        if self.pending is None:
            raise RuntimeError("no selected command")
        rows, observation, submitted, policy_state, now, source, policy = self.pending
        self.pending = None
        self.last_tick = tick
        self.publish_ns[tick] = int(arm_publish_stamp)  # when this tick's arm target was published
        effective = np.asarray(result.effective_checkpoint_qcmd_rad, dtype=np.float64)
        if effective.shape != (11,) or not np.isfinite(effective).all():
            raise RuntimeError("hand acknowledgement must be finite 11D")
        # A simulated hand echoes its command exactly. The real backend clips to the hand's range
        # and slews by one velocity step; an acknowledgement that is exactly what those two leave
        # is taken with its cause recorded, and any other difference is refused.
        if self.live:
            acceptance = explain_acceptance(
                effective,
                submitted[6:],
                self.last_effective_rad,
                max_step_rad=self.hand_slew_rad_s * self.dt_s,
                low=self.sdk_low_rad,
                high=self.sdk_high_rad,
                slew_limited=bool(getattr(result, "slew_limited", False)),
                range_clipped=bool(getattr(result, "range_clipped", False)),
            )
        else:
            if not np.allclose(effective, submitted[6:], atol=0.0, rtol=0):
                raise RuntimeError("hand command acknowledgement differs")
            acceptance = {"difference": None, "largest_gap_rad": 0.0}
        self.last_effective_rad = effective.copy()
        arm = np.asarray(arm, dtype=np.float64)
        if not np.array_equal(arm, submitted[:6]):
            raise RuntimeError("arm command differs")
        # What the hand was last asked for, in the units the SDK frame carries (float32 degrees).
        previous, self.last_effective = self.last_effective, _delivered(effective)
        for source_row in rows:
            # A correction is expert only if the command the hand received moved: a request that the
            # backend's range or slew left where it was taught nothing. The recording starts there.
            moved = previous is None or not np.array_equal(self.last_effective, previous)
            supervised_row = dict(source_row, supervised=bool(source_row["supervised"]) and moved)
            if not self.rows and not supervised_row["supervised"]:
                continue
            if self.first_tick is None:
                if arm_events is not None:  # only a backend with a sender report gets a sidecar
                    self.sidecar_promised = True
                self.first_tick = tick
                self._enqueue(
                    (
                        "manifest",
                        json.dumps(
                            {
                                "episode_source": "online_takeover",
                                "input_source": "g7",
                                "simulation": not self.live,
                                "hardware_execution": self.live,
                                "training_ready": False,
                                "label_contract": "hand_only",
                                "recording_format": RECORDING_FORMAT,
                                "coordinate_mapping": "canonical_to_sdk_user",
                                "robot_qcmd_hand_domain": "sdk_user_rad",
                                "state_hand_domain": "canonical_rad",
                                "policy_state_hand_domain": "sdk_user_rad",
                                "arm_effective_source": (
                                    "arm_commands.jsonl" if arm_events is not None else "publish_proxy"
                                ),
                                "language_instruction": self.language_instruction,
                                "dataset_hz": self.dataset_hz,
                                # Where the grasp mode of this takeover was read from. "simulated" marks
                                # an offline check's recording, whatever its devices were.
                                "grasp_mode_source": dict(self.mode_source),
                                # What the rows' observation fields are, and where the policy's own is.
                                "observation_fields": (
                                    "policy_state and camera_* are the tick's own observation, read for the "
                                    "correction; the observation of the inference request each action comes "
                                    "from is in policy_requests.jsonl, by policy_chunk and policy_action_index"
                                ),
                                "camera_time_contract": CAMERA_TIME_CONTRACT,
                                # Which camera, on which clock, as first recorded; refused if either changes.
                                "camera_serials": dict(self.camera_identity),
                                "camera_clocks": dict(self.camera_clock),
                                "started_wall_ns": time.time_ns(),
                            }
                        ),
                    )
                )
            mask = np.array(self.expert_mask(supervised_row, self.session.shape.index_of))
            index = len(self.rows)
            clipped = not np.array_equal(
                submitted[6:], self.map.canonical_to_actual(np.asarray(supervised_row["hand"], dtype=np.float64))
            )
            slewed = bool(np.any(np.abs(effective - submitted[6:]) > 1e-12))
            frames = observation["_offline_camera_frames"]
            serials = observation.get("_offline_camera_serials")
            if not self.media.enqueue(index, *frames):
                raise RuntimeError("camera queue full")
            self.published[tick] = arm.copy()
            row = dict(
                supervised_row,
                tick=tick,
                policy_state=policy_state.copy(),
                # Arm: the policy's request, kept as a record. Hand: the effective SDK-user command.
                action=np.concatenate((arm, effective)),
                actual_arm=arm.copy(),
                expert_mask=mask,
                # The hand command in the three forms it took: the session's target (canonical, the
                # requested ``hand``), what was submitted to the backend (SDK-user, after the vendor
                # range), and what the backend acknowledged (``action``, the one that went out);
                # whether the range or the slew changed it, and whether it moved the hand at all.
                hand_submitted_sdk=submitted[6:].tolist(),
                hand_clipped_by_range=clipped,
                hand_slewed=slewed,
                hand_moved=moved,
                # What the backend made of the request, as its own limits explain it: the stages
                # the hand command went through, as far as this loop can see them.
                hand_accepted_sdk=effective.tolist(),
                hand_acceptance=acceptance["difference"],
                hand_acceptance_gap_rad=acceptance["largest_gap_rad"],
                hand_saturated=list(supervised_row.get("saturated", [])),
                # Each camera by its role: the host's receive time, the camera's own time (ms),
                # the clock that time runs on, and the frame's number.
                camera_stamp=[int(frame.host_receive_monotonic_ns) for frame in frames],
                camera_frame_number=[int(frame.frame_number) for frame in frames],
                camera_device_ms=[float(frame.device_timestamp_ms) for frame in frames],
                camera_role=[str(frame.role) for frame in frames],
                camera_clock=[str(frame.device_clock) for frame in frames],
                camera_serial=[frame_serial(frame, position, serials) for position, frame in enumerate(frames)],
                # Whether this tick's frame is the one the tick before recorded: allowed for a
                # bounded number of ticks, and said, never hidden.
                camera_reused=[self.camera_reuse.get(frame.role, 1) > 1 for frame in frames],
                camera_frame=index,
                action_stamp=getattr(result, "sent_monotonic_ns", None),
                arm_publish_stamp=arm_publish_stamp,
                # When the measured arm state the policy was shown had arrived, and when its hand
                # state (the backend's last acknowledged command) was established.
                arm_state_stamp=observation.get("_offline_arm_state_stamp"),
                hand_state_stamp=observation.get("_offline_hand_state_stamp"),
                # A mode switch in its stages: requested and applied by the session (``mode_event``),
                # the command accepted by the hand at this tick, and the measured posture, which
                # this loop does not have and so does not claim.
                mode_accepted_stamp=(
                    getattr(result, "sent_monotonic_ns", None) if supervised_row.get("mode_event") else None
                ),
                # The measured posture, when a source of one is connected and it is of a kind this
                # run takes; otherwise nothing is put in its place and the reason says why.
                mode_measured=None if posture is None else posture["sdk_user_rad"],
                mode_measured_kind=None if posture is None else posture["kind"],
                mode_measured_reason=(
                    None
                    if posture is not None
                    else (
                        "no validated measured hand posture in this loop (SG100 feedback map F_FB_PENDING)"
                        if supervised_row.get("mode_event")
                        else None
                    )
                ),
                # The policy's own 17D action of this tick, before the takeover replaced its hand
                # half, and which inference request and chunk row it is (policy_requests.jsonl).
                policy_action=policy.tolist(),
                policy_chunk=None if source is None else int(source["chunk"]),
                policy_action_index=None if source is None else int(source["action_index"]),
                policy_action_held=None if source is None else bool(source["held"]),
            )
            if source is not None:
                self.policy_request(source, tick)
            self.rows.append(row)
            self.row_ticks.append(tick)
            self._enqueue(("row", row))  # the writer serializes, writes and flushes it
            return acceptance
        return None  # no row of this tick came out of the correction: there is no acceptance to report

    def _discard_unstarted(self):
        """No correction was ever recorded: nothing is a recording, and what was made ready for one
        goes, so that no recording exists before the first correction."""
        media, self.media = self.media, None
        media.close()  # nothing was queued
        shutil.rmtree(self.directory)

    def finish(self):
        """Rows are complete. Memory only: the writer closes the frames file once it has written the
        rows it holds, and keeps the arm sidecar for the last tick's send report."""
        self.closed = True
        self.pending = None
        if self.rows:
            self._rows_ended.set()

    def end(self):
        """Nothing is appended any more, whatever became of the takeover.

        Called after the devices were stopped: it waits, bounded by ``RECORDING_DRAIN_TIMEOUT_S``,
        for the writer to write what it holds and close the files. A writer that does not finish is
        left as the daemon thread it is and the recording stays incomplete.
        """
        self.finish()
        if self._writer is None or self.writer_stuck:
            return  # nothing was ever handed to the writer, or it was already given its bound
        self._end_requested.set()
        self._writer.join(RECORDING_DRAIN_TIMEOUT_S)
        if self._writer.is_alive():
            self.writer_stuck = True
            print(f"[G7-DAGGER] rows: the writer did not finish within {RECORDING_DRAIN_TIMEOUT_S:g} s", flush=True)

    def drain_media(self, timeout_s=None):
        """Wait, bounded, until the writer has written every queued frame, then stop it.

        Returns ``"ok"``, or why the media of this recording cannot be trusted. A stuck writer is
        left as the daemon thread it is: nothing else waits for it.
        """
        if self.media_status is not None:
            return self.media_status
        media, self.media = self.media, None
        if media is None:
            self.media_status = "ok" if self.rows else "no_media"
            return self.media_status
        expected = len(self.rows)
        limit = MEDIA_DRAIN_TIMEOUT_S if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + limit
        while media.written_ticks + media.drop_count + media.error_count < expected:
            if time.monotonic() >= deadline:
                self.media_status = f"media: the camera writer did not finish within {limit:g} s"
                print(f"[G7-DAGGER] {self.media_status}", flush=True)
                return self.media_status
            time.sleep(0.01)
        if media.error_count or media.drop_count or media.written_ticks != expected:
            self.media_status = (
                f"media: {media.written_ticks} frames written, {media.drop_count} dropped, "
                f"{media.error_count} failed"
            )
            print(f"[G7-DAGGER] {self.media_status}", flush=True)
            return self.media_status
        try:
            media.close()  # the queue is empty: this returns at once
        except RuntimeError as exc:  # the writer thread did not end
            self.media_status = f"media: {exc}"
            print(f"[G7-DAGGER] {self.media_status}", flush=True)
        else:
            self.media_status = "ok"
        return self.media_status

    def status(self, reason=None):
        """What the recording is. Complete only for a takeover that finished, with every frame
        written and every recorded tick's send report in.

        A live takeover is complete when its end stood on something (``finish.finish_basis``): a measured
        posture at Mode 2, or -- in a deployment that measures no hand posture -- the session's own
        confirmation and the acknowledgement of that request, by the user's requirement
        (grasp_mode_source.USER_REQUIREMENT), recorded as unconfirmed by a measurement. A posture that
        was measured and is not there, a measurement that should be there and is not usable (a feedback
        fault), or a finish without this request's acknowledgement leaves the recording incomplete.
        """
        finished = self.session.phase == "finished"
        if reason is None:
            if self.writer_stuck:
                reason = f"rows: the writer did not finish within {RECORDING_DRAIN_TIMEOUT_S:g} s"
            elif self.write_error:
                reason = f"rows: could not be written ({self.write_error})"
            elif not finished:
                reason = f"takeover ended in phase {self.session.phase!r}"
            elif self.media_status != "ok":
                reason = self.media_status
            elif self.sidecar_promised and not self.arm_reports_complete:
                reason = "the last recorded tick has no arm send report"
            elif self.live and (self.finish_confirmation or {}).get("finish_basis") is None:
                # A live takeover is complete only when its end stood on something: a measured posture at
                # Mode 2, or the session's confirmation and this request's acknowledgement where nothing
                # in the deployment measures a posture. Anything else is said, not passed as complete.
                finish = self.finish_confirmation or {}
                reason = "finished with no confirmation of the hand at Mode 2 ({}): {}".format(
                    finish.get("physical_state") or "unconfirmed", finish.get("reason") or finish.get("physical_reason")
                )
        recorded = set(self.row_ticks)
        finish = self.finish_confirmation or {}
        return {
            "complete": bool(finished and reason is None),
            "reason": reason,
            "rows": len(self.rows),
            "media": self.media_status,
            "simulation": not self.live,
            "training_ready": False,
            # How the run ended, as the loop and the devices' stop said; None while it still runs.
            "loop_end": self.loop_end,
            "devices_stopped": self.stop_report,
            # How the end of the takeover was confirmed and what the grasp mode stood on: two different
            # states, kept apart. A takeover with no trusted mode source and one with no measured posture
            # each say so by itself.
            "finish": self.finish_confirmation,
            "grasp_mode_source": dict(self.mode_source),
            "finish_basis": finish.get("finish_basis"),
            "physical_confirmation_state": finish.get("physical_state"),
            "mode_source_trusted": (self.mode_source or {}).get("trusted") is True,
            # The arm's send reports, tick by tick. The last tick's report alone says nothing about
            # the others: which recorded ticks have one, which have none, which were sent more than
            # once (the sender streams at 100 Hz for a 30 Hz loop), which had one report twice, and
            # which came too late to be that tick's send.
            "arm_send_reports": {
                "recorded_ticks": len(recorded),
                "reported_ticks": len(recorded & self.reported_ticks),
                "all_reported": not (recorded - self.reported_ticks),
                "last_tick_reported": self.last_tick in self.reported_ticks,
                "missing_ticks": sorted(recorded - self.reported_ticks),
                "multi_send_ticks": sorted(self.multi_send_ticks),
                "duplicate_report_ticks": sorted(self.duplicate_report_ticks),
                "late_ticks": sorted(self.late_ticks),
                "written": self.arm_reports_complete or (not self.sidecar_promised and self._written.is_set()),
                # True only when every recorded tick has its own send report, in time, and the
                # sidecar is closed. The last tick's report alone says nothing about the others.
                "every_tick_has_send_evidence": bool(
                    recorded
                    and not (recorded - self.reported_ticks)
                    and not self.late_ticks
                    and (self.arm_reports_complete or (not self.sidecar_promised and self._written.is_set()))
                ),
                # The same in a word, for whoever reads one field: what this recording's arm
                # commands are evidenced by.
                "evidence": (
                    "every_recorded_tick"
                    if (
                        recorded
                        and not (recorded - self.reported_ticks)
                        and not self.late_ticks
                        and (self.arm_reports_complete or (not self.sidecar_promised and self._written.is_set()))
                    )
                    else "incomplete"
                ),
            },
            # The inference requests the recorded actions came from: one record each, in
            # policy_requests.jsonl. Those made before the recording began are marked so.
            "policy_requests": {
                "chunks": len(self.chunks),
                "before_recording": sum(1 for record in self.chunks.values() if record.get("before_recording")),
                "rows_with_request": sum(1 for row in self.rows if row.get("policy_chunk") is not None),
            },
        }

    def write_status(self, reason=None, **extra):
        """Say what the recording is, atomically. A takeover that recorded no row left nothing."""
        record = dict(self.status(reason), **extra)
        if not self.rows:
            return record
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.directory, suffix=".tmp", delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(record, output, ensure_ascii=False, indent=2)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.directory / STATUS_FILE)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return record

    def finalize(self, timeout_s=None, reason=None):
        """The recording is over: end it, drain the media within the bound, and say what it is."""
        if self.finalized:
            return self.media_status
        self.finalized = True
        self.end()
        if not self.rows and self.media is not None:
            self._discard_unstarted()
            return None
        media = self.drain_media(timeout_s)
        self.write_status(reason)
        if self.writer_stuck or self.write_error:
            # The rows are not on disk as recorded: no media status makes this a complete recording.
            return self.status()["reason"]
        return media

    def loop_finished(self):
        """The control loop is done with this recorder. A recorder that owns no device finishes
        here; the live runner overrides this, because its devices are stopped only afterwards."""
        self.finalize()

    def close(self):
        self.finalize()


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
