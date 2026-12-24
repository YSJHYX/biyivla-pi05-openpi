"""Private IPC harness around the actual production control loop, mock devices only.

The rehearsal of a takeover runs the production decision path too: when the takeover has
finished and its last send report is in, the recording stops for the operator's review
(``scripts/biyi_real/dagger_review.py``, the module the live runner uses), and a keep writes a
RAW episode into this rehearsal's ``--raw`` directory. A rehearsal recording is marked synthetic
in its own manifest, and so is the RAW episode written from it; the data-engineering publisher
refuses that, as it should.
"""

import argparse
import os
from pathlib import Path
import secrets
import socketserver
import threading
import time
from types import SimpleNamespace

import numpy as np
from sg100_teleop.camera.realsense_camera import RealSenseFrame
from sg100_teleop.control.g7_web_sim import Handler
from sg100_teleop.control.g7_web_sim import Runner
from sg100_teleop.robot.sg100_driver import SG100HardwareMap
from sg100_teleop.tracking.hand_source import HandInputSample

from scripts.biyi_real import dagger_review
from scripts.biyi_real import run_pi05_real
from scripts.biyi_real import runtime
from scripts.biyi_real.offline_dagger import OfflineDagger

# Same outbound map as the real boundary: the session speaks canonical radians,
# the checkpoint hand backend speaks SG100 SDK-user radians.
HAND_MAP = SG100HardwareMap()
SENDER_DELAY_NS = 10_000_000  # the 100 Hz sender picks a target up within one period
# The rehearsal's task instruction, in the recording's manifest and in the RAW a keep writes; a
# RAW episode of an empty instruction is refused, rehearsal or not.
REHEARSAL_INSTRUCTION = "offline G7 motor"
REHEARSAL_HZ = 30.0


class LoopStoppedError(RuntimeError):
    pass


class LoopRunner(Runner):
    def __init__(self, raw, *, missing_g7=False, recorder_failure=False, stale_g7=False, disconnect_after=0):
        super().__init__(raw, missing_g7=missing_g7, recorder_failure=recorder_failure, start_thread=False)
        self.hook = None
        self.stale_g7 = stale_g7
        self.disconnect_after = disconnect_after
        self.loop_lock = False
        self.current_policy_arm = np.zeros(6)
        self.at_home = False
        # The finished takeover's recording, from its finalization to the operator's decision --
        # the same object the live runner holds, so the rehearsal decides as production does.
        self.review = None
        self.thread = threading.Thread(target=self.run_policy, daemon=True)
        self.thread.start()

    def snapshot(self):
        result = super().snapshot()
        sample = self.source.frame
        fresh = sample is not None and 0 <= time.monotonic_ns() - sample.received_monotonic_ns <= 100_000_000
        result.update(production_loop_mock=True, at_home=self.at_home)
        result["can_start"] &= fresh
        result["can_finish"] = bool(self.hook and self.session.phase != "finished")
        result["review"] = None if self.review is None else self.review.snapshot()
        # The page uses the same fields on both runners (refresh resume, refusal notices).
        result["sequence"] = self.sequence
        result["refusals"] = 0
        result["home_gap_rad"] = float(np.max(np.abs(self.feedback.state[:6] - self.home)))
        return result

    def request(self, message):
        with self.lock:
            op = message.get("op")
            if op in ("keep", "discard"):
                return self._decide(op, message)
            result = super().request(message)
            if op == "start":
                try:
                    # Readiness and session activation occur under the same lock.
                    self.hook = OfflineDagger(
                        self.session,
                        lambda now: self.feedback,
                        self.episode,
                        language_instruction=REHEARSAL_INSTRUCTION,
                        dataset_hz=REHEARSAL_HZ,
                    )
                    self.review = None
                except Exception:
                    self.state = "fault"
                    raise
            return result

    def _decide(self, op, message):
        """The operator's keep or discard, with the ownership, freshness and sequence rules of the
        runner's other session commands. A keep's RAW write runs in its own process; the rehearsal's
        RAW is marked synthetic, exactly as its recording is."""
        if not 0 <= time.monotonic_ns() - message.get("issued", 0) <= 100_000_000:
            raise ValueError("expired IPC command")
        if self.review is None:
            raise ValueError("no recording is waiting for a decision")
        if message.get("owner") != self.owner:
            raise ValueError("session ownership required")
        sequence = message.get("sequence")
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence != self.sequence + 1:
            raise ValueError("stale command")
        if self.state != "running":
            raise ValueError("runner safety latch is closed")
        allowed = dagger_review.MAY_KEEP if op == "keep" else dagger_review.MAY_DISCARD
        if self.review.state not in allowed:
            raise ValueError(
                f"the recording is {self.review.state}, not reviewable: "
                f"{self.review.error or 'its decision is made or being made'}"
            )
        self.sequence = sequence
        if op == "keep":
            # The console sends the data dir of this keep; the runner checks it for itself.
            reason = dagger_review.validate_data_dir(message.get("data_dir"))
            if reason is not None:
                raise ValueError(f"{dagger_review.DATA_DIR_MESSAGE}（{reason}）")
            data_dir = str(message["data_dir"])

            def write():
                self.review.keep(data_dir)

            self.review.thread = threading.Thread(target=write, name="g7-dagger-raw", daemon=True)
            self.review.state = dagger_review.ARCHIVING
            self.review.thread.start()
        else:
            self.review.discard()
        return self.snapshot()

    def close_recording(self):
        review = getattr(self, "review", None)
        if review is not None and review.thread is not None and review.thread.is_alive():
            review.thread.join(timeout=30)
        if getattr(self, "hook", None) is not None:
            self.hook.close()
        super().close_recording()

    def select(self, now, policy, observation):
        self.lock.acquire()
        self.loop_lock = True
        if self.state != "running" or self.done.is_set():
            raise LoopStoppedError("runner stopped")
        if self.session and self.session.phase != "finished" and now - self.last_heartbeat > 2_500_000_000:
            raise RuntimeError("Web heartbeat lost; recovery required")
        self.cycles += 1
        self.stable += 1
        self.feedback.stamp = now
        self.at_home = bool(self.session and self.session.at_home(self.feedback.state[:6]))
        age = 1_000_000_000 if self.stale_g7 else 0
        value = 0.2 + min(0.4, max(0, self.intervention_cycles - 1) * 0.025)
        disconnected = self.disconnect_after and self.cycles >= self.disconnect_after
        self.source.frame = (
            None if self.missing_g7 or disconnected else HandInputSample(value, (1, self.cycles), now - age)
        )
        if not self.session:
            return policy
        if self.session.phase == "finished":
            selected = policy.copy()
            selected[6:] = self.hook.to_checkpoint(self.feedback.effective_hand)
            return selected
        self.intervention_cycles += 1
        self.manual_finish = self.key == "stop"
        self.hook.key = "" if self.manual_finish else self.key
        self.key = ""
        return self.hook.select(now, policy, observation)

    def loop_ending(self, reason):
        """The control loop is ending. Memory only: the reason is latched for the recording's
        status, exactly as the live runner latches it."""
        hook = getattr(self, "hook", None)
        if hook is not None:
            hook.loop_ending(str(reason))

    def committed(self, result, arm, *, tick, arm_publish_stamp, arm_events=None):
        try:
            if self.hook and self.hook.pending is not None:
                self.hook.committed(result, arm, tick=tick, arm_publish_stamp=arm_publish_stamp, arm_events=arm_events)
                self.feedback.mode = self.session.shape.mode
                if self.hook.rows and (self.manual_finish or self.session.phase == "confirmed"):
                    self.session.phase = "finished"
                    self.hook.finish()  # the arm sidecar stays open for the last tick's send report
            self.arm_matches &= bool(np.array_equal(arm, self.current_policy_arm))
            self.writer_threads.add(threading.get_ident())
            if len(self.writer_threads) != 1:
                raise RuntimeError("multiple device writers")
            self.sends += 1
        finally:
            self.loop_lock = False
            self.lock.release()

    def record_arm_events(self, events):
        hook = getattr(self, "hook", None)
        if hook is not None:
            hook.record_arm_events(events)
            # Once the last recorded tick has its send report the recording stops for the operator's
            # review, as in the live runner; nothing is written under the raw root before a keep.
            if (
                self.session is not None
                and self.session.phase == "finished"
                and self.review is None
                and hook.archive_ready()
            ):
                self.review = dagger_review.RecordingReview(hook)
                self.review.start()

    def close(self):
        try:
            self.close_recording()
        finally:
            if self.loop_lock:
                self.loop_lock = False
                self.lock.release()

    def run_policy(self):
        owner = self

        class Arm:
            offline_simulation = True
            enabled = True

            def __init__(self):
                self.pending = []
                self.sequence = 0

            def joint_state(self):
                return SimpleNamespace(valid=True, q_rad=owner.feedback.state[:6].copy())

            def send_joint_target(self, q, *, command_bundle_id=None):
                if not np.array_equal(q, owner.current_policy_arm):
                    raise RuntimeError("mode key changed policy arm")
                owner.feedback.state[:6] = q
                self.pending.append((q.copy(), command_bundle_id, time.monotonic_ns()))

            def drain_command_events(self):
                # Like RM65RealBackend: a target is reported only after the sender emits it.
                pending, self.pending = self.pending, []
                events = []
                for q, bundle_id, published in pending:
                    self.sequence += 1
                    events.append(
                        SimpleNamespace(
                            q_rad=q,
                            limiter_input_q_rad=q,
                            sent_monotonic_ns=published + SENDER_DELAY_NS,
                            source_timestamp_ns=published,
                            target_sequence=self.sequence,
                            command_bundle_id=bundle_id,
                            command_sequence=self.sequence,
                        )
                    )
                return tuple(events)

        class Hand:
            offline_simulation = True
            enabled = True

            def __init__(self):
                self.sent = []

            def submit(self, q, **kwargs):
                # Acknowledged in the checkpoint domain; the session is told in canonical radians.
                self.sent.append(q.copy())
                owner.feedback.effective_hand = HAND_MAP.actual_to_canonical(q)
                owner.feedback.state[6:] = owner.feedback.effective_hand
                return SimpleNamespace(
                    accepted=True, effective_checkpoint_qcmd_rad=q.copy(), sent_monotonic_ns=time.monotonic_ns()
                )

        class Camera:
            offline_simulation = True

            def __init__(self, role):
                self.role = role

            def latest_before(self, now):
                # A simulated camera: its role and frame number are the loop's own, and its device
                # time is a simulated clock of its own, 30 frames a second, not this host's clock.
                return RealSenseFrame(
                    self.role,
                    now,
                    owner.cycles * 1000.0 / 30,
                    owner.cycles,
                    np.full((8, 8, 3), 25, dtype=np.uint8),
                    None,
                    device_clock="simulated",
                )

        class PolicyBuffer(runtime.ActionChunkBuffer):
            def next_action(self):
                result = super().next_action()
                # Predetermined mock policy, independent of UI or mode keys.
                arm = np.full(6, 0.01 + self.executed_total * 0.0001) if self.executed_total < 200 else np.zeros(6)
                result[:6] = arm
                owner.current_policy_arm = arm.copy()
                return result

        chunk = PolicyBuffer()
        chunk.install_initial(np.tile(np.r_[np.zeros(6), self.feedback.effective_hand], (50, 1)))
        try:
            run_pi05_real._run_control_loop(  # noqa: SLF001 - exercise the actual runner lifecycle
                offline_dagger=self,
                args=SimpleNamespace(max_control_steps=0, open_loop_horizon=50, prompt=REHEARSAL_INSTRUCTION),
                worker=SimpleNamespace(inflight=True, poll=lambda: None),
                rtc_enabled=False,
                chunk_buffer=chunk,
                latency=runtime.LatencyEstimator(30),
                arm_backend=Arm(),
                hand_backend=Hand(),
                hand_state_proxy=self.feedback.effective_hand.copy(),
                head_camera=Camera("head"),
                wrist_camera=Camera("right_wrist"),
                image_tools=None,
            )
        except LoopStoppedError:
            pass
        except Exception as exc:
            with self.lock:
                self.state, self.error = "fault", str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--missing-g7", action="store_true")
    parser.add_argument("--stale-g7", action="store_true")
    parser.add_argument("--recorder-failure", action="store_true")
    parser.add_argument("--disconnect-after", type=int, default=0)
    args = parser.parse_args()
    info = args.socket.parent.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        parser.error("socket directory must be private (0700)")
    token = secrets.token_urlsafe(32)
    with Path(str(args.socket) + ".token").open("x") as file:
        os.chmod(file.name, 0o600)
        file.write(token)
    with socketserver.ThreadingUnixStreamServer(str(args.socket), Handler) as server:
        os.chmod(args.socket, 0o600)
        server.token = token
        server.runner = LoopRunner(
            args.raw,
            missing_g7=args.missing_g7,
            stale_g7=args.stale_g7,
            recorder_failure=args.recorder_failure,
            disconnect_after=args.disconnect_after,
        )
        try:
            server.serve_forever()
        finally:
            server.runner.done.set()
            server.runner.thread.join(timeout=3)
            server.runner.close_recording()


if __name__ == "__main__":
    main()
