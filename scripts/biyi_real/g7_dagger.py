"""Live G7 hand takeover inside the production control loop; off unless started with --g7-dagger.

The policy keeps the RM65 arm the whole time. On the console's takeover the SG100 hand
changes hands: a human wearing the G7 glove corrects it through the real
OfflineIntervention session while the loop records what the policy saw and what was
sent. Until then nothing changes: the hook passes the policy's 17D through untouched.

Boundaries, as in the offline rehearsal of this path:

* the session speaks canonical radians, the checkpoint hand backend SG100 SDK-user
  radians; SG100HardwareMap converts once in each direction, here only, and clips
  to the backend's own range so an acknowledged command is exactly the submitted one;
* the hand state is the command the backend acknowledged, not measured feedback;
* the console reaches the runner over a private Unix socket with the rehearsal's
  token, ownership and sequence rules.

Once a takeover has finished and the last arm send report is in, the recording is also
written as a RAW v4 episode (``scripts/biyi_real/dagger_raw.py``) under ``<raw>/raw/``, the
batch the data-engineering UI takes. That runs in a background thread: the policy keeps
running meanwhile. A takeover that did not finish is not archived.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import secrets
import socketserver
import threading
import time

import numpy as np
from sg100_teleop.control.g7_intervention import MODE_KEYS
from sg100_teleop.control.g7_intervention import Feedback
from sg100_teleop.control.g7_web_sim import Handler
from sg100_teleop.control.g7_web_sim import Runner
from sg100_teleop.control.grasp_mode import PINCH_J2_TRAVEL_RAD
from sg100_teleop.robot.sg100_driver import SG100HardwareMap

from scripts.biyi_real.offline_dagger import OfflineDagger

PROTOCOL = "g7-dagger-live-v1"
HEARTBEAT_NS = 2_500_000_000  # without a console status request for this long, a takeover ends
CONNECTION_TIMEOUT_S = 30.0
HAND_MAP = SG100HardwareMap()
INDEX_J2 = HAND_MAP.software_joint_order.index("index_j2")  # the joint every mode's closure drives


class RunnerStoppedError(RuntimeError):
    pass


def validate_arguments(args) -> None:
    """The arguments of an enabled takeover; a ValueError names the first bad one."""
    if args.dagger_mode not in MODE_KEYS:
        raise ValueError(f"--dagger-mode must be one of {sorted(MODE_KEYS)}")
    if args.glove_baudrate <= 0:
        raise ValueError("--glove-baudrate must be positive")
    if not args.glove_port:
        raise ValueError("--g7-dagger requires --glove-port")
    if args.aperture_neutral_mm is None or args.aperture_active_mm is None:
        raise ValueError("--g7-dagger requires both --aperture-neutral-mm and --aperture-active-mm")
    if not (
        np.isfinite([args.aperture_neutral_mm, args.aperture_active_mm]).all()
        and 0.0 <= args.aperture_active_mm < args.aperture_neutral_mm
    ):
        raise ValueError("aperture calibration needs 0 <= active < neutral, in millimetres")
    if args.dagger_socket is None or args.dagger_raw is None:
        raise ValueError("--g7-dagger requires --dagger-socket and --dagger-raw")
    if Path(args.glove_port).resolve() == Path(args.hand_port).resolve():
        raise ValueError("G7 and SG100 must use different serial ports")


def build_glove(args, *, timeout_s=0.1):
    """The chain the rehearsal tool validated on hardware: live G7 frames and the tip-distance closure."""
    from sg100_teleop.calibration.io import load_calibration
    from sg100_teleop.control.joint_command_filter import JointCommandFilter
    from sg100_teleop.retargeting.sg100_retargeter import DEFAULT_SEMANTICS_PATH
    from sg100_teleop.retargeting.sg100_retargeter import SG100Retargeter
    from sg100_teleop.run_hand_teleop import DEFAULT_CALIBRATION
    from sg100_teleop.tracking.avp_adapter import AVPHandAdapter
    from sg100_teleop.tracking.g7_pinch_closure import ApertureClosureController
    from sg100_teleop.tracking.g7_pinch_closure import G7PinchClosure
    from sg100_teleop.tracking.g7_source import G7HandSource

    controller = ApertureClosureController(
        AVPHandAdapter(load_calibration(DEFAULT_CALIBRATION)),
        SG100Retargeter(DEFAULT_SEMANTICS_PATH),
        JointCommandFilter(11),
        closure=G7PinchClosure(neutral_m=args.aperture_neutral_mm / 1000.0, active_m=args.aperture_active_mm / 1000.0),
        timeout_s=timeout_s,
    )
    source = G7HandSource(
        args.glove_sdk_dir,
        args.glove_port,
        baud=args.glove_baudrate,
        max_frame_age_s=timeout_s,
        connection_timeout=CONNECTION_TIMEOUT_S,
    )
    return source, controller


class LiveDaggerRunner(Runner):
    """The console's takeover runner around devices that are not simulated."""

    live = True

    def __init__(
        self,
        raw,
        *,
        source,
        controller,
        home_arm,
        hand_sdk_user,
        sdk_user_range_rad,
        mode="5",
        language_instruction="",
        dataset_hz=None,
    ):
        super().__init__(raw, start_thread=False, source=source, controller=controller, home=home_arm)
        hand = HAND_MAP.actual_to_canonical(np.asarray(hand_sdk_user, dtype=np.float64))
        self.feedback = Feedback(
            0, np.r_[self.home, hand], hand.copy(), MODE_KEYS[mode], canonical_valid=True, healthy=True
        )
        self.sdk_user_range_rad = sdk_user_range_rad
        self.language_instruction, self.dataset_hz = str(language_instruction), dataset_hz
        self.hook = None
        self.loop_lock = False
        self.at_home = False
        self.refused = None
        self.socket = None
        self.closed = False
        self.raw_episode, self.raw_error = None, None  # the archived RAW v4 episode, once written
        self.archiving, self.archive_thread = False, None

    def glove_status(self):
        # A status request may arrive before the glove has produced anything; it must never fail.
        now = time.monotonic_ns()
        aperture = getattr(self.controller, "last_aperture_m", None)
        closure = getattr(self.controller, "index_flexion", None)
        return {
            "fresh": bool(self.controller.fresh(now)),
            "closure": None if closure is None else float(closure),
            "aperture_mm": None if aperture is None else aperture * 1000.0,
        }

    def snapshot(self):
        # Nothing here builds a grasp controller: a status request may land between two ticks.
        result = super().snapshot()
        glove = self.glove_status()
        result.update(
            protocol=PROTOCOL,
            simulation=False,
            live_ready=True,
            at_home=self.at_home,
            glove=glove,
            hand_closure=float(self.feedback.effective_hand[INDEX_J2] / PINCH_J2_TRAVEL_RAD),
            refused=self.refused,
            raw_episode=None if self.raw_episode is None else str(self.raw_episode),
            raw_error=self.raw_error,
        )
        result["can_start"] &= glove["fresh"] and self.cycles >= 3
        return result

    def request(self, message):
        with self.lock:
            result = super().request(message)
            if message.get("op") == "start":
                try:
                    # Readiness and session activation occur under the same lock.
                    self.hook = OfflineDagger(
                        self.session,
                        lambda now: self.feedback,
                        self.episode,
                        live=True,
                        sdk_user_range_rad=self.sdk_user_range_rad,
                        language_instruction=self.language_instruction,
                        dataset_hz=self.dataset_hz,
                    )
                    self.refused = None
                    self.raw_episode, self.raw_error = None, None
                    self.archiving, self.archive_thread = False, None
                except Exception:
                    # Nothing was sent or recorded: the policy keeps its run, only the takeover is refused.
                    self.hook, self.session, self.owner, self.sequence = None, None, None, 0
                    raise
            return result

    def _archive(self):
        """Write the finished takeover as a RAW v4 episode once nothing will be appended to it."""
        hook = self.hook
        if (
            self.archiving
            or hook is None
            or self.session is None
            or self.session.phase != "finished"
            or not hook.closed
            or hook.arm_file is not None
        ):
            return
        self.archiving = True
        directory, raw_root = hook.directory, self.raw / "raw"

        def write():
            from scripts.biyi_real.dagger_raw import write_raw_episode

            try:
                self.raw_episode = write_raw_episode(directory, raw_root)
                print(f"[G7-DAGGER] RAW episode {self.raw_episode}", flush=True)
            except Exception as exc:  # the policy keeps its run; the console reads why
                self.raw_error = f"{type(exc).__name__}: {exc}"
                print(f"[G7-DAGGER] RAW episode not written: {self.raw_error}", flush=True)

        # The policy keeps running: the copy and the compressed write stay off the control thread.
        self.archive_thread = threading.Thread(target=write, name="g7-dagger-raw", daemon=True)
        self.archive_thread.start()

    def close_recording(self):
        if getattr(self, "hook", None) is not None:
            self.hook.close()
            # Nothing drains the last send report any more; an unfinished takeover is left as recorded.
            self._archive()
            if self.archive_thread is not None:  # a run that ends mid-write still gets its episode
                self.archive_thread.join(timeout=300.0)
        super().close_recording()

    def _ingest_glove(self, now):
        # Only while nobody has taken over: a session polls and ingests the glove itself.
        sample = self.source.poll()
        if sample is not None:
            self.controller.ingest(sample, max(now, sample.received_monotonic_ns))

    def select(self, now, policy, observation):
        self.lock.acquire()
        self.loop_lock = True
        try:
            if self.state != "running" or self.done.is_set():
                raise RunnerStoppedError("runner stopped")
            if self.session and self.session.phase != "finished" and now - self.last_heartbeat > HEARTBEAT_NS:
                raise RuntimeError("Web heartbeat lost; recovery required")
            self.cycles += 1
            self.stable += 1
            # What the policy saw this tick: the arm it was shown and the hand command it was shown.
            self.feedback.stamp = now
            self.feedback.state[:6] = np.asarray(observation["state"], dtype=np.float64)[:6]
            self.at_home = bool(self.session and self.session.at_home(self.feedback.state[:6]))
            if not self.session:
                self._ingest_glove(now)
                return policy
            if self.session.phase == "finished":
                selected = policy.copy()
                selected[6:] = self.hook.to_checkpoint(self.feedback.effective_hand)
                return selected
            self.intervention_cycles += 1
            self.hook.key = self.key
            self.key = ""
            try:
                return self.hook.select(now, policy, observation)
            except Exception as exc:
                if self.session.phase != "fault" or "applied_stamp" in self.session.takeover:
                    raise
                return self._refuse(exc, policy)
        except RunnerStoppedError:
            self.loop_lock = False
            self.lock.release()
            raise
        except BaseException as exc:
            # A takeover fault ends the run through the control loop's own cleanup; latch for anyone who asks.
            if self.state == "running":
                self.state, self.error = "fault", str(exc)
            self.loop_lock = False
            self.lock.release()
            raise

    def _refuse(self, exc, policy):
        """The session refused on its first tick: nothing was sent or recorded, so only the
        takeover is refused and the policy keeps its run. The console reads why in ``refused``."""
        self.refused = str(exc)
        print(f"[G7-DAGGER] takeover refused: {self.refused}", flush=True)
        self.hook.close()
        self.hook, self.session, self.owner, self.sequence = None, None, None, 0
        return policy

    def committed(self, result, arm, *, tick, arm_publish_stamp, arm_events=None):
        try:
            # The hand state is the acknowledged command, converted back once. The policy's posture
            # is what a takeover inherits, so this runs before any takeover as well.
            self.feedback.effective_hand = HAND_MAP.actual_to_canonical(
                np.asarray(result.effective_checkpoint_qcmd_rad, dtype=np.float64)
            )
            self.feedback.state[6:] = self.feedback.effective_hand
            if self.hook and self.hook.pending is not None:
                self.hook.committed(result, arm, tick=tick, arm_publish_stamp=arm_publish_stamp, arm_events=arm_events)
                self.feedback.mode = self.session.shape.mode
                if self.session.phase == "finished":
                    self.hook.finish()  # the arm sidecar stays open for the last tick's send report
            self.writer_threads.add(threading.get_ident())
            if len(self.writer_threads) != 1:
                raise RuntimeError("multiple device writers")
            self.sends += 1
        finally:
            self.loop_lock = False
            self.lock.release()

    def record_arm_events(self, events):
        if getattr(self, "hook", None) is not None:
            self.hook.record_arm_events(events)
            self._archive()  # once the last recorded tick has its send report

    def console_stop(self, exc):
        """Whether ``exc`` ended the control loop because the console stopped or emergency-stopped it."""
        return isinstance(exc, RunnerStoppedError)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.close_recording()
        finally:
            if self.loop_lock:
                self.loop_lock = False
                self.lock.release()
            if self.socket is not None:
                self.socket.close()
                self.socket = None
            close_source = getattr(self.source, "close", None)
            if close_source is not None:
                close_source()


class DaggerSocket:
    """A private Unix socket in a private directory; the token is the only credential."""

    def __init__(self, runner, path):
        self.path = Path(path)
        self.token_path = Path(str(path) + ".token")
        parent = self.path.parent
        info = parent.stat()  # the caller creates the directory; it must already be private
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("socket directory must be private (0700)")
        self.token = secrets.token_urlsafe(32)
        with self.token_path.open("x") as file:
            os.chmod(file.name, 0o600)
            file.write(self.token)
        try:
            self.server = socketserver.ThreadingUnixStreamServer(str(self.path), Handler)
        except OSError:
            self.token_path.unlink()
            raise
        os.chmod(self.path, 0o600)
        self.server.token = self.token
        self.server.runner = runner
        self.thread = threading.Thread(target=self.server.serve_forever, name="g7-dagger-ipc", daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        for path in (self.path, self.token_path):
            with contextlib.suppress(FileNotFoundError):
                path.unlink()


def start(args, *, hand_backend, hand_sdk_user, home_arm):
    """Open the glove, then the console socket. Any failure here happens before the robot is enabled."""
    from scripts.biyi_real.run_pi05_real import CONTROL_HZ

    source, controller = build_glove(args)
    source.start()
    try:
        runner = LiveDaggerRunner(
            args.dagger_raw,
            source=source,
            controller=controller,
            home_arm=home_arm,
            hand_sdk_user=hand_sdk_user,
            sdk_user_range_rad=hand_backend.sdk_user_range_rad,
            mode=args.dagger_mode,
            language_instruction=args.prompt,
            dataset_hz=CONTROL_HZ,
        )
        runner.socket = DaggerSocket(runner, args.dagger_socket)
    except BaseException:
        source.close()
        raise
    print(
        f"[G7-DAGGER] glove on {args.glove_port}; console socket {args.dagger_socket}; "
        f"mode {args.dagger_mode}; episodes under {args.dagger_raw}, RAW under {args.dagger_raw}/raw",
        flush=True,
    )
    return runner
