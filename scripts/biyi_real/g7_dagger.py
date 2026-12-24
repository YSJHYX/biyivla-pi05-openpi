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

Once a takeover has finished and the last arm send report is in, the recording stops for the
operator's review (``scripts/biyi_real/dagger_review.py``). After the local writers drain, a
separate process loads and validates the recording. Only the operator's ``keep`` request writes
RAW, also in a separate process. The policy keeps running meanwhile, and no control tick or
device stop waits for either job. An unfinished takeover or incomplete recording is never
archived: its ``status.json`` says it is incomplete. A run that ends with a recording still
waiting for its operator leaves it exactly there, unarchived, for the post-hoc write
(``python -m scripts.biyi_real.dagger_raw <recording> --raw-root <that run>/episodes/raw``).

Stopping. A console stop or emergency stop, a fault and the end of the run all leave the
devices to the runner's cleanup (``run_pi05_real.main``), which stops them first and ends
this runner's recording, bounded, only afterwards. A console stop is latched in memory and
nothing else, so no tick, no file and no lock holds it up; the devices are judged before
anything else on every tick, so a device fault ends the run before a takeover, during one
and after one finished. After a fault nothing hands the hand back to the policy's chunk or
to AVP: the runner latches, the run ends and the devices stop.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import secrets
import socketserver
import threading
import time
from types import SimpleNamespace

import numpy as np
from sg100_teleop.control.g7_intervention import MODE_KEYS
from sg100_teleop.control.g7_intervention import Feedback
from sg100_teleop.control.g7_intervention import OfflineIntervention
from sg100_teleop.control.g7_web_sim import Handler
from sg100_teleop.control.g7_web_sim import Runner
from sg100_teleop.control.grasp_mode import PINCH_J2_TRAVEL_RAD
from sg100_teleop.control.grasp_mode import GraspMode
from sg100_teleop.robot.sg100_driver import SG100HardwareMap

from scripts.biyi_real import dagger_review
from scripts.biyi_real import grasp_mode_source as mode_sources
from scripts.biyi_real.dagger_review import ARCHIVE_TIMEOUT_S
from scripts.biyi_real.offline_dagger import OfflineDagger

PROTOCOL = "g7-dagger-live-v1"
HEARTBEAT_NS = 2_500_000_000  # without a console status request for this long, a takeover ends
CONNECTION_TIMEOUT_S = 30.0
# A 100 Hz sender that has not reported for this long during a takeover is down: its last command
# is all the arm has, and nothing checks it any more.
SEND_REPORT_MAX_AGE_NS = 200_000_000
# How long a control tick waits for the runner's lock. The console's handlers take it briefly; one
# that stays under it (a recorder readiness probe on a disk that hangs) must not hold the loop, and
# with the loop the end of the run and the devices' stop.
RUNNER_LOCK_WAIT_S = 1.0
FEEDBACK_MAX_AGE_NS = 100_000_000  # the session's own bound on the arm feedback it acts on
HAND_MAP = SG100HardwareMap()
INDEX_J2 = HAND_MAP.software_joint_order.index("index_j2")  # the joint every mode's closure drives
# Where the human's closure comes from. ``index_flexion`` is the calibrated feature every AVP
# closure is taken from; ``aperture`` is the thumb tip - index tip distance, which is not the
# production default and never a fallback: it takes an explicit choice and its own calibration.
CLOSURE_SOURCES = ("index_flexion", "aperture")
CLOSURE_EVIDENCE_SCHEMA = "g7-closure-evidence-v1"
# What every replayed pinch must show of the closure before it may drive a real takeover, each for the
# closure source the takeover will use (the user's word of 2026-12-21, “修复好 make_closure_evidence.py
# 的问题”: a record is judged on the source it was made for, not on the other one):
#   * index_flexion: the calibrated closure follows the hand's closing (its rank correlation with the
#     thumb-index distance) and reaches both ends of its travel, dwelt at rather than touched once;
#   * aperture: the thumb tip - index tip distance of the same recording, put through the run's own two
#     endpoints the way sg100_teleop's g7_pinch_closure does (neutral -> 0, active -> 1, clipped),
#     reaches both ends and is dwelt at. The distance is the closure there, so there is no second
#     quantity it could fail to follow: the monotone check belongs to index_flexion alone.
CLOSURE_EVIDENCE_CHECKS = (
    "closure_follows_the_closing_monotonically",
    "reaches_the_open_end",
    "reaches_the_closed_end",
)
CLOSURE_EVIDENCE_CHECKS_OF = {
    "index_flexion": CLOSURE_EVIDENCE_CHECKS,
    "aperture": ("reaches_the_open_end", "reaches_the_closed_end"),
}
# Where the three numbers below come from. None of them is a validated hardware acceptance standard.
#   * MIN_SPEARMAN 0.95, END 0.02, DWELL 0.05: engineering candidates, chosen in round 1 (2026-12-16)
#     by no measurement on the real hand. They say what a replay must show before a takeover may
#     start; they do not say what the hardware was shown to do. They need the user's confirmation,
#     or replacement by numbers taken from a real G7 recording.
#   * From the user's requirements (not thresholds): one calibrated input, index_flexion, links
#     thumb_j2 and index_j2; thumb_j2 closes to -30 deg; the thumb tip - index tip distance is not
#     the production control; a failed calibration never falls back to aperture.
#   * From the existing calibration contract, used unchanged: the shipped AVP calibration file
#     (neutral_deg 14.97, active_deg 66.26) and the production conditioner (median window 5, latch
#     0.85 engage / 0.40 release, deadband 0.02).
# How many control ticks a takeover's first tick may keep failing on a moment's condition before
# it is refused: up to 15 (about 0.5 s at 30 Hz), with the policy's own 17D going out meanwhile.
FIRST_FRAME_TRANSIENT_RETRIES = 15
# The first-tick conditions a moment fixes, matched on the text the session or the hook raises
# (they raise RuntimeError with no better type information): a camera frame a little too old or
# too far from its partner, and -- with the glove near the motor, invalid frames come and go --
# anything the glove input reports as "G7 unavailable:" (no new frame, age, an invalid frame such
# as G7_STALE / G7_DISCONTINUITY / G7_OFFLINE), plus feedback that has not arrived in time.
TRANSIENT_FIRST_FRAME_REASONS = (
    ("stale or unstamped camera frames", " ms old"),
    ("stale or unstamped camera frames", " ms apart"),
    ("G7 unavailable:", None),
    ("unsafe or stale state", None),
)


def transient_first_frame_reason(exc):
    """The reason text when a first-tick failure is one that a moment fixes; None otherwise."""
    text = str(exc)
    for prefix, marker in TRANSIENT_FIRST_FRAME_REASONS:
        if text.startswith(prefix) and (marker is None or marker in text):
            return text
    return None


CLOSURE_EVIDENCE_MIN_SPEARMAN = 0.95
CLOSURE_EVIDENCE_END = 0.02  # the closure at an end of its travel
CLOSURE_EVIDENCE_DWELL = 0.05  # p05 at most this far from the open end, p95 at least this far from the closed one


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _measured(*values):
    """Whether every value is a finite number the report measured (not a missing one, a bool or a string)."""
    return not any(
        not isinstance(value, int | float) or isinstance(value, bool) or not np.isfinite(value) for value in values
    )


def closure_evidence_checks(report, *, closure_source="index_flexion", aperture=None):
    """What one replay report (``g7_mode5_replay_check.py``) shows of ``closure_source``: each check
    is True only on what the report measured. A synthetic replay shows nothing.

    ``aperture`` is the run's calibration of the distance, ``{"neutral_mm", "active_mm"}``; the
    aperture source's travel is put through it, so one recording can be judged for another pair of
    endpoints without being replayed again.
    """
    names = CLOSURE_EVIDENCE_CHECKS_OF[closure_source]
    nothing = dict.fromkeys(names, False)
    if report.get("synthetic") is not False:
        return nothing
    if closure_source == "aperture":
        travel = (report.get("travel") or {}).get("aperture_mm") or {}
        low, p05, p95, high = (travel.get(key) for key in ("min", "p05", "p95", "max"))
        ends = [None if aperture is None else aperture.get(key) for key in ("neutral_mm", "active_mm")]
        if not _measured(low, p05, p95, high, *ends):
            return nothing
        neutral_mm, active_mm = ends
        if not 0.0 <= active_mm < neutral_mm:  # not a calibration of the distance
            return nothing

        def closure(distance_mm):  # g7_pinch_closure's mapping before it clips: neutral -> 0, active -> 1
            return (neutral_mm - distance_mm) / (neutral_mm - active_mm)

        # The distance falls as the hand closes, so its largest values are the open end of the closure.
        return {
            "reaches_the_open_end": closure(high) <= CLOSURE_EVIDENCE_END and closure(p95) <= CLOSURE_EVIDENCE_DWELL,
            "reaches_the_closed_end": closure(low) >= 1.0 - CLOSURE_EVIDENCE_END
            and closure(p05) >= 1.0 - CLOSURE_EVIDENCE_DWELL,
        }
    direction = report.get("direction") or {}
    travel = (report.get("travel") or {}).get("closure_raw") or {}
    spearman = direction.get("spearman_closure_vs_closing")
    low, p05, p95, high = (travel.get(key) for key in ("min", "p05", "p95", "max"))
    if not _measured(spearman, low, p05, p95, high):
        return nothing
    return {
        "closure_follows_the_closing_monotonically": spearman >= CLOSURE_EVIDENCE_MIN_SPEARMAN,
        "reaches_the_open_end": low <= CLOSURE_EVIDENCE_END and p05 <= CLOSURE_EVIDENCE_DWELL,
        "reaches_the_closed_end": high >= 1.0 - CLOSURE_EVIDENCE_END and p95 >= 1.0 - CLOSURE_EVIDENCE_DWELL,
    }


def index_flexion_endpoints_deg(calibration):
    """The index_flexion endpoints of a calibration file, in degrees as a replay report names them."""
    from sg100_teleop.calibration.io import load_calibration
    from sg100_teleop.tracking.avp_adapter import AVPHandAdapter

    unidirectional = AVPHandAdapter(load_calibration(calibration)).calibration.unidirectional["index_flexion"]
    return [round(float(np.degrees(unidirectional.neutral)), 2), round(float(np.degrees(unidirectional.active)), 2)]


def load_closure_evidence(path, *, closure_source, calibration, aperture=None):
    """The record that the closure is calibrated for this hand, or a ValueError saying what is wrong.

    It is made from replays of recorded pinches through the very chain this run loads
    (``make_closure_evidence.py``, over the reports of ``g7_mode5_replay_check.py``). It counts
    only for the closure source it was made for and the calibration it names: the calibration file
    for index_flexion, the two endpoints for the aperture. Each report is judged on that source.
    Nothing in the record is taken on its word: every replay report is read again, must hash to what
    the record says, must have been replayed with that calibration, and must show every check of its
    source; a synthetic self-test is not evidence. A report named by a relative path is the one next
    to the record, so the two travel together (``scripts/biyi_real/closure_evidence/``).
    """
    record = json.loads(Path(path).read_text())
    if record.get("schema") != CLOSURE_EVIDENCE_SCHEMA:
        raise ValueError(f"closure evidence {path}: not a {CLOSURE_EVIDENCE_SCHEMA} record")
    if record.get("closure_source") != closure_source:
        raise ValueError(
            f"closure evidence {path}: made for {record.get('closure_source')!r}, not for {closure_source!r}"
        )
    if closure_source == "aperture":
        if record.get("aperture") != aperture:
            raise ValueError(f"closure evidence {path}: made for another aperture calibration than this run's")
        endpoints = None
    else:
        digest = file_digest(calibration)
        if record.get("calibration_sha256") != digest:
            raise ValueError(f"closure evidence {path}: made with another calibration file than {calibration}")
        endpoints = index_flexion_endpoints_deg(calibration)
    takes = record.get("takes") or []
    if not takes:
        raise ValueError(f"closure evidence {path}: it replays no recording")
    for take in takes:
        report_path = take.get("report")
        if not report_path or not take.get("report_sha256"):
            raise ValueError(f"closure evidence {path}: take {take.get('take')!r} names no hashed replay report")
        report_path = Path(path).parent / report_path  # as given: absolute, or relative to the record
        if file_digest(report_path) != take["report_sha256"]:
            raise ValueError(f"closure evidence {path}: the replay report {report_path} is not the one that was hashed")
        report = json.loads(Path(report_path).read_text())
        failed = [
            name
            for name, check in closure_evidence_checks(report, closure_source=closure_source, aperture=aperture).items()
            if check is not True
        ]
        if (
            endpoints is not None
            and [report.get("calibration", {}).get(key) for key in ("neutral_deg", "active_deg")] != endpoints
        ):
            failed.append("replayed_with_this_calibration")
        synthetic = report.get("synthetic") is not False or take.get("synthetic") is not False
        if synthetic or failed:
            raise ValueError(
                f"closure evidence {path}: the replay of {report_path} is not evidence "
                f"({'synthetic' if synthetic else ', '.join(failed)})"
            )
    return record


def effective_limits(sdk_user_range_rad):
    """What the hand backend accepts, in the session's canonical radians: the hardware map's range
    narrowed to the vendor's SDK-user range where that is smaller (a few joint corners, each by
    well under a degree)."""
    low, high = (np.asarray(bound, dtype=np.float64) for bound in sdk_user_range_rad)
    gain, offset = HAND_MAP.gain, HAND_MAP.offset_rad
    first, second = (low - offset) / gain, (high - offset) / gain
    lower, upper = np.minimum(first, second), np.maximum(first, second)
    return SimpleNamespace(
        lower_rad=np.maximum(lower, HAND_MAP.lower_rad), upper_rad=np.minimum(upper, HAND_MAP.upper_rad)
    )


class RunnerStoppedError(RuntimeError):
    pass


def validate_arguments(args) -> None:
    """The arguments of an enabled takeover; a ValueError names the first bad one."""
    if args.closure_source not in CLOSURE_SOURCES:
        raise ValueError(f"--closure-source must be one of {CLOSURE_SOURCES}")
    aperture = [args.aperture_neutral_mm, args.aperture_active_mm]
    if args.closure_source == "aperture":
        if aperture[0] is None or aperture[1] is None:
            raise ValueError("--closure-source aperture requires both --aperture-neutral-mm and --aperture-active-mm")
        if not (np.isfinite(aperture).all() and 0.0 <= args.aperture_active_mm < args.aperture_neutral_mm):
            raise ValueError("aperture calibration needs 0 <= active < neutral, in millimetres")
    elif any(value is not None for value in aperture):
        # The tip distance is never a fallback: beside the index_flexion source it is an error.
        raise ValueError("aperture arguments need --closure-source aperture")
    if args.dagger_mode is not None and args.dagger_mode not in MODE_KEYS:
        raise ValueError(f"--dagger-mode must be one of {sorted(MODE_KEYS)}")
    if args.glove_baudrate <= 0:
        raise ValueError("--glove-baudrate must be positive")
    if not args.glove_port:
        raise ValueError("--g7-dagger requires --glove-port")
    if args.dagger_socket is None or args.dagger_raw is None:
        raise ValueError("--g7-dagger requires --dagger-socket and --dagger-raw")
    if Path(args.glove_port).resolve() == Path(args.hand_port).resolve():
        raise ValueError("G7 and SG100 must use different serial ports")
    if args.closure_evidence is None:
        raise ValueError(
            "--g7-dagger requires --closure-evidence: the record that the closure source is calibrated "
            "for this hand (make_closure_evidence.py); without it no takeover starts"
        )
    from sg100_teleop.run_hand_teleop import DEFAULT_CALIBRATION

    load_closure_evidence(
        args.closure_evidence,
        closure_source=args.closure_source,
        calibration=args.closure_calibration or DEFAULT_CALIBRATION,
        aperture={"neutral_mm": args.aperture_neutral_mm, "active_mm": args.aperture_active_mm},
    )


def build_glove(args, *, timeout_s=0.1):
    """The glove, and where the human's closure comes from.

    Production is the calibrated ``index_flexion``: the AVP feature chain every closure is taken
    from, with this hand's calibration. The aperture is the explicit alternative, never a default
    and never a fallback.
    """
    from sg100_teleop.calibration.io import load_calibration
    from sg100_teleop.control.joint_command_filter import JointCommandFilter
    from sg100_teleop.retargeting.sg100_retargeter import DEFAULT_SEMANTICS_PATH
    from sg100_teleop.run_hand_teleop import DEFAULT_CALIBRATION
    from sg100_teleop.run_hand_teleop import DirectHandController
    from sg100_teleop.tracking.avp_adapter import AVPHandAdapter
    from sg100_teleop.tracking.g7_pinch_closure import ApertureClosureController
    from sg100_teleop.tracking.g7_pinch_closure import G7PinchClosure
    from sg100_teleop.tracking.g7_source import G7HandSource
    from sg100_teleop.tracking.hand_source import create_hand_retargeter

    adapter = AVPHandAdapter(load_calibration(args.closure_calibration or DEFAULT_CALIBRATION))
    # One retargeter definition with AVP's G7 hand teleop, which this takeover shares: the G7
    # input's own joint semantics (thumb_j2 reversed; index_j1 / little_j1 fixed at 0), not the
    # plain AVP mapping the raw semantics file would give.
    retargeter = create_hand_retargeter(SimpleNamespace(semantics=DEFAULT_SEMANTICS_PATH, hand_source="g7"))
    print(
        "[G7-DAGGER] glove retargeter: input_source=g7 reverse_base_joints=['thumb_j2'] " "fixed=index_j1,little_j1",
        flush=True,
    )
    source = G7HandSource(
        args.glove_sdk_dir,
        args.glove_port,
        baud=args.glove_baudrate,
        max_frame_age_s=timeout_s,
        connection_timeout=CONNECTION_TIMEOUT_S,
    )
    if args.closure_source == "aperture":
        controller = ApertureClosureController(
            adapter,
            retargeter,
            JointCommandFilter(11),
            closure=G7PinchClosure(
                neutral_m=args.aperture_neutral_mm / 1000.0, active_m=args.aperture_active_mm / 1000.0
            ),
            timeout_s=timeout_s,
        )
    else:
        controller = DirectHandController(adapter, retargeter, JointCommandFilter(11), timeout_s=timeout_s)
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
        mode=None,
        language_instruction="",
        dataset_hz=None,
        mode_source=None,
        posture_source=None,
        server_declared_mode=None,
        limits=None,
        closure_source=None,
        allow_simulated_sources=False,
        hand_slew_rad_s=4.0,
        relax_mode_source=True,
        finish_without_measured_posture=True,
    ):
        super().__init__(raw, start_thread=False, source=source, controller=controller, home=home_arm)
        self.hand_slew_rad_s = float(hand_slew_rad_s)  # the backend's velocity limit, for its acknowledgements
        hand = HAND_MAP.actual_to_canonical(np.asarray(hand_sdk_user, dtype=np.float64))
        # The grasp mode the policy's hand commands follow is read from a source and checked.
        # ``mode`` is --dagger-mode on this client and ``server_declared_mode`` what the policy
        # server forwarded of the console's: both are the operator's declarations. They are checked
        # against a trusted reading when one stands; without one they are what a live takeover starts
        # on, --dagger-mode first, and the recording says so. With neither there is no mode to start
        # from and a takeover is refused with the reason (nothing is defaulted).
        self.declared_mode, self.server_declared_mode = mode, server_declared_mode
        self.mode_source = mode_sources.NoModeSource() if mode_source is None else mode_source
        self.posture_source = mode_sources.NoPostureSource() if posture_source is None else posture_source
        # Only an offline check may start on a simulated reading; nothing started from the command
        # line sets this. A simulated reading says so on every row and in the manifest.
        self.allow_simulated_sources = bool(allow_simulated_sources)
        self.closure_source = closure_source
        # The user's requirement of 2026-12-17 (grasp_mode_source.USER_REQUIREMENT): a live takeover is
        # neither refused for want of a trusted grasp mode source nor left unfinished for want of a
        # measured hand posture. An offline check that wants the strict rule passes False.
        self.relax_mode_source = bool(relax_mode_source)
        self.finish_without_measured_posture = bool(finish_without_measured_posture)
        self.mode_decision = None  # the last decision, as ``decide_mode`` gave it
        # The mode the next takeover starts from, as it stands now; every start settles it again
        # (``request``), so a takeover never continues in the mode the one before it ended in.
        start_mode, _ = self.reading()
        self.feedback = Feedback(
            0, np.r_[self.home, hand], hand.copy(), start_mode or GraspMode.FREE, canonical_valid=True, healthy=True
        )
        self.limits = limits  # what the backend accepts, in canonical radians; None: the map's range
        self.sdk_user_range_rad = sdk_user_range_rad
        self.language_instruction, self.dataset_hz = str(language_instruction), dataset_hz
        self.last_accepted_sdk = np.asarray(hand_sdk_user, dtype=np.float64).copy()
        self.hook = None
        self.manual_finish = False
        self.loop_lock = False
        self.at_home = False
        self.refused = None
        self.refusals = 0  # how often a takeover was refused, this client process so far
        self.first_frame_failures = 0  # transient first-tick failures since the start was accepted
        self.socket = None
        self.closed = False
        self.raw_episode, self.raw_error = None, None  # the RAW v4 episode a keep wrote, once written
        self.archiving, self.archive_thread = False, None
        # The finished takeover's recording, from its finalization to the operator's decision; a
        # recording whose review never began (the last send report never arrived, the run ended
        # first) is left unarchived where it was recorded.
        self.review = None
        # The devices as the control loop last reported them, and when the arm sender last reported.
        self.interlock = "no device report yet"
        self._arm_stream_start_ns = None
        self.last_report_ns = None
        self.loop_end = None  # why the control loop ended, as the loop said (memory only)

    def start_arm_watchdog(self):
        """Start the first-report timeout at enable, after inference and operator confirmation."""
        if self._arm_stream_start_ns is not None:
            raise RuntimeError("arm sender watchdog already started")
        self._arm_stream_start_ns = time.monotonic_ns()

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

    def reading(self, now_ns=None):
        """``(the grasp mode a takeover may start from, or None; why not, or None)``.

        The source's reading, if it is of a kind this run takes and fresh; the operator's
        declarations, which must each name a grasp mode, agree and agree with it. Without such a
        reading a live takeover starts on the declarations, --dagger-mode first, and reports itself
        untrusted; with none either there is no mode and the reason says how to configure one.
        ``self.mode_decision`` holds what the mode stands on.
        """
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        self.mode_decision = mode_sources.decide_mode(
            self.mode_source.read(now_ns),
            declarations={"dagger_mode": self.declared_mode, "policy_server": self.server_declared_mode},
            now_ns=now_ns,
            live=self.live,
            allow_simulated=self.allow_simulated_sources,
            source_says=self.mode_source.describe().get("reason"),
            relax_live=self.relax_mode_source,
        )
        return self.mode_decision.mode, self.mode_decision.reason

    def mode_record(self):
        """What the grasp mode stood on at the last reading, for the recording: the source's own
        description, and with it the basis whenever the mode is not a trusted reading."""
        decision = self.mode_decision
        record = dict(self.mode_source.describe())
        if decision is not None:
            record.update(
                mode=None if decision.mode is None else decision.mode.value,
                trusted=decision.trusted,
                basis=decision.basis,
                decision_note=decision.note,
                relaxation=None if decision.trusted or decision.mode is None else mode_sources.USER_REQUIREMENT,
            )
        return record

    def mode_unready(self):
        """Why no takeover may start on the grasp mode: what the source reads, or why it reads nothing."""
        _, reason = self.reading()
        return reason

    def unready(self):
        """Why no takeover may start now: the grasp mode's source, the devices as last reported,
        then their feedback's age."""
        reason = self.mode_unready()
        if reason is not None:
            return reason
        if self.interlock is not None:
            return self.interlock
        if time.monotonic_ns() - self.feedback.stamp > FEEDBACK_MAX_AGE_NS:
            return "RM65 feedback is stale"
        return None

    def snapshot(self):
        # Nothing here builds a grasp controller: a status request may land between two ticks.
        result = super().snapshot()
        glove = self.glove_status()
        now = time.monotonic_ns()
        mode, reason = self.reading(now)
        finish = self.finish_evidence(now)
        result.update(
            protocol=PROTOCOL,
            simulation=False,
            live_ready=True,
            at_home=self.at_home,
            glove=glove,
            hand_closure=float(self.feedback.effective_hand[INDEX_J2] / PINCH_J2_TRAVEL_RAD),
            refused=self.refused,
            refusals=self.refusals,
            sequence=self.sequence,
            home_gap_rad=None
            if self.session is None
            else float(np.max(np.abs(self.feedback.state[:6] - self.session.home))),
            raw_episode=None if self.raw_episode is None else str(self.raw_episode),
            raw_error=self.raw_error,
            review=None if self.review is None else self.review.snapshot(),
            interlock=self.unready(),
            # The grasp mode: what the source reads, and what was declared against it.
            grasp_mode={
                "policy": mode.value if mode is not None else None,
                "trusted": self.mode_decision.trusted,
                "basis": self.mode_decision.basis,
                "note": self.mode_decision.note,
                "declared": {"dagger_mode": self.declared_mode, "policy_server": self.server_declared_mode},
                "source": self.mode_source.describe(),
                "reason": reason,
                "relaxation": self.mode_record().get("relaxation"),
            },
            closure_source=self.closure_source,
            # How the end of the takeover stands, in the order the product asks for it: by a measured
            # posture; or -- where the deployment measures none -- by the user's requirement, on the
            # session's confirmation and this request's acknowledgement (``finish_basis`` says which;
            # ``physical_state`` says whether a measurement confirmed it, was unavailable, or faulted).
            finish=finish,
            measured_posture_source=self.posture_source.describe(),
            # What this deployment can measure of the hand's posture, before any takeover: what a finish
            # will be confirmed by -- a measured posture, or, where nothing measures, the session's
            # confirmation and the request's acknowledgement (``finish.finish_basis``).
            measurement_capability=mode_sources.posture_capability(self.posture_source),
        )
        if self.hook is not None:
            result["rows"] = len(self.hook.rows)
        result["can_start"] &= glove["fresh"] and self.cycles >= 3 and self.unready() is None
        # The button ends a valid recording. Automatic completion still requires every check.
        result["can_finish"] = bool(
            self.session
            and self.session.phase != "finished"
            and self.hook
            and not self.hook.write_error
            and self.state == "running"
            and not self.done.is_set()
        )
        if self.hook and self.hook.finish_confirmation:
            result["finish"] = self.hook.finish_confirmation
        return result

    FINISH_KEY = mode_sources.KEYS[GraspMode.HAND]

    def finish_evidence(self, now_ns=None):
        """What the end of a takeover stands on, in the order the product asks for it.

        The correction is done; the arm is home on a fresh measured sample; the operator asked for
        Mode 2; Mode 2 was applied by the session's own transition, which converges only on the posture
        the backend acknowledged; the backend's acknowledgement of the last command stands and was
        given after that request; the hand's posture at the accepted command is confirmed; no fault
        stands; and the arm is still home. Each is recorded apart, and ``ok`` needs every one of them.
        The session's software mode alone never makes ``ok``.

        What confirms the posture depends on what the deployment can measure
        (``grasp_mode_source.posture_capability``, a property of the source this run connected):

        * ``confirmed`` -- a valid measurement is at the accepted Mode 2 command (``measured_posture``);
        * ``not_reached`` -- a valid measurement is not there: the finish is refused;
        * ``unavailable`` -- the deployment measures nothing usable (production today, F_FB_PENDING): by
          the user's requirement the finish stands on the session's own confirmation and this request's
          acknowledgement (``session_confirmation_and_backend_acknowledgement``) and is recorded as such,
          never as confirmed by a measurement;
        * ``feedback_fault`` -- the deployment measures, and the reading is missing, stale, invalid or
          of a kind this run takes no: nothing confirms the hand and the finish is refused. It is not
          taken for a deployment without measurement;
        * ``unacknowledged`` -- no acknowledged command to judge a posture against.

        The acknowledgement that counts is the one the backend gave to a command of this session after
        the Mode 2 request (``OfflineIntervention.commit`` keeps its time): one from before the request,
        or left over from a takeover before this one, completes nothing.
        """
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        session = self.session
        evidence = {
            "correction_done": False,
            "arm_home": False,
            "arm_home_stamp": None,
            "arm_feedback_age_ns": None,
            "mode_requested": None,
            "mode_applied": None,
            "command_acknowledged": None,
            "command_ack_stamp": None,
            "physical_confirmation": None,
            "physical_kind": None,
            "physical_gap_rad": None,
            "physical_reason": None,
            "physical_state": None,
            "measurement_capability": None,
            "finish_basis": None,
            "fault": None,
            "ok": False,
            "reason": None,
        }
        if session is None:
            evidence["reason"] = "no takeover"
            return evidence
        capability = evidence["measurement_capability"] = mode_sources.posture_capability(self.posture_source)
        evidence["correction_done"] = bool(session.finishing)
        evidence["arm_home"] = bool(self.at_home)
        evidence["arm_home_stamp"] = int(self.feedback.stamp)
        evidence["arm_feedback_age_ns"] = now_ns - int(self.feedback.stamp)
        asked = [event for event in session.events if event["key"] == self.FINISH_KEY]
        pending = getattr(session, "pending", None)
        requested = (
            asked[-1]["requested_stamp"]
            if asked
            else getattr(session, "requested", None)
            if pending == session.finish_mode
            else None
        )
        evidence["mode_requested"] = requested
        # Mode 2 is applied when the session's own transition to it converged -- which it does only on
        # the posture the backend acknowledged (g7_intervention.OfflineIntervention._step) -- and it was
        # the last switch asked for. The controller's mode by itself is a software state; it is not read.
        last = session.events[-1] if session.events else None
        evidence["mode_applied"] = bool(
            asked
            and last is not None
            and last["key"] == self.FINISH_KEY
            and session.shape.mode == session.finish_mode
            and session.phase in ("confirmed", "finished")
        )
        at_target = (
            session.last_accepted is not None
            and session.last_target is not None
            and bool(np.allclose(session.last_accepted, session.last_target, atol=1e-3, rtol=0))
        )
        ack_stamp = getattr(session, "accepted_ns", None)
        evidence["command_ack_stamp"] = None if ack_stamp is None else int(ack_stamp)
        # This request's acknowledgement: the backend accepted a command after the request was made, and
        # the last command it accepted is the last one this session asked for.
        evidence["command_acknowledged"] = bool(
            at_target and requested is not None and ack_stamp is not None and int(ack_stamp) > int(requested)
        )
        reading = self.posture_source.read(now_ns)
        evidence["physical_kind"] = None if reading is None else reading.kind
        why_not = mode_sources.check_posture_reading(
            reading,
            now_ns=now_ns,
            live=self.live,
            allow_simulated=self.allow_simulated_sources,
            source_says=self.posture_source.describe().get("reason"),
        )
        if capability == mode_sources.POSTURE_CAPABILITY_NONE:
            # Nothing in this deployment measures the posture. A reading that arrives all the same is of
            # no validated kind (the SG100 callback) and judges nothing; why it cannot is kept.
            evidence["physical_state"] = mode_sources.POSTURE_STATE_UNAVAILABLE
            evidence["physical_reason"] = why_not or "this deployment has no usable posture measurement"
        elif why_not is not None:
            # There is measurement, and this reading cannot be judged: a fault of the feedback.
            evidence["physical_state"] = mode_sources.POSTURE_STATE_FAULT
            evidence["physical_reason"] = why_not
        elif not at_target:
            evidence["physical_state"] = mode_sources.POSTURE_STATE_UNACKNOWLEDGED
            evidence["physical_reason"] = "the backend has not acknowledged the finish mode's command"
        else:
            reached, gap = mode_sources.posture_reaches(reading, self.last_accepted_sdk)
            evidence["physical_confirmation"], evidence["physical_gap_rad"] = reached, gap
            evidence["physical_state"] = (
                mode_sources.POSTURE_STATE_CONFIRMED if reached else mode_sources.POSTURE_STATE_NOT_REACHED
            )
            if not reached:
                evidence["physical_reason"] = (
                    f"the measured posture is {gap:.4f} rad from the accepted Mode 2 command "
                    f"(at most {mode_sources.POSTURE_TOLERANCE_RAD:g} rad is taken)"
                )
        if self.state != "running":
            evidence["fault"] = f"runner {self.state}: {self.error}"
        # What the end of the takeover is confirmed by: a measured posture at the accepted command, or --
        # nothing in the deployment being able to measure one -- by the user's requirement the session's
        # own confirmation and this request's acknowledgement, said to be so (``physical_confirmation``
        # stays None). Both need the session's own Mode 2 transition and the acknowledgement of this
        # request's final command: without them nothing confirms the end, whatever the posture reads.
        state = evidence["physical_state"]
        if not (evidence["mode_applied"] and evidence["command_acknowledged"]):
            evidence["finish_basis"] = None
        elif state == mode_sources.POSTURE_STATE_CONFIRMED:
            evidence["finish_basis"] = mode_sources.FINISH_BASIS_MEASURED
        elif state == mode_sources.POSTURE_STATE_UNAVAILABLE and self.finish_without_measured_posture:
            evidence["finish_basis"] = mode_sources.FINISH_BASIS_ACKNOWLEDGED
        if state == mode_sources.POSTURE_STATE_FAULT:
            unconfirmed = (
                "the hand's posture cannot be confirmed: the measurement this deployment makes is missing "
                f"or unusable (feedback fault): {evidence['physical_reason']}"
            )
        else:
            unconfirmed = f"no measured posture confirms the hand is in Mode 2: {evidence['physical_reason']}"
        for stands, why in (
            (evidence["correction_done"], "the correction is not done"),
            (evidence["arm_home"], "the arm is not at its initial position"),
            (
                0 <= evidence["arm_feedback_age_ns"] <= FEEDBACK_MAX_AGE_NS,
                f"the arm's measured feedback is {evidence['arm_feedback_age_ns'] / 1e6:.0f} ms old",
            ),
            (evidence["mode_requested"] is not None, f"Mode {self.FINISH_KEY} was not requested"),
            (evidence["mode_applied"], "Mode 2 is not applied"),
            (
                evidence["command_acknowledged"],
                "the backend has not acknowledged a command of this takeover's Mode 2 request",
            ),
            (evidence["finish_basis"] is not None, unconfirmed),
            (evidence["fault"] is None, evidence["fault"]),
        ):
            if not stands:
                evidence["reason"] = why
                return evidence
        evidence["ok"] = True
        return evidence

    def request(self, message):
        op = message.get("op")
        if op in ("stop", "emergency-stop"):
            return self._latch_stop(op)
        with self.lock:
            if op in ("keep", "discard"):
                return self._decide(op, message)
            if op == "start" and self.state == "running" and self.session is None:
                # Before anything of a takeover exists: a refusal names what is not ready.
                reason = self.unready()
                if reason is not None:
                    self.refusals += 1
                    self.refused = f"takeover refused: {reason}"
                    raise ValueError(self.refused)
            result = super().request(message)
            if message.get("op") == "start":
                try:
                    # Readiness and session activation occur under the same lock.
                    self._activate_takeover()
                    self.refused = None
                    self.raw_episode, self.raw_error = None, None
                    self.archiving, self.archive_thread = False, None
                    self.review = None
                    self.first_frame_failures = 0
                except Exception:
                    # Nothing was sent or recorded: the policy keeps its run, only the takeover is refused.
                    self.hook, self.session, self.owner, self.sequence = None, None, None, 0
                    raise
            return result

    def _activate_takeover(self):
        """The takeover's session and hook, fresh. Called under the lock, from the start request and
        again when a first-tick failure on the session's own side needs a rebuild. The takeover
        starts in the mode that was decided for it, never in the one the takeover before it ended
        in: the session takes the morphology of the feedback's mode on its first tick."""
        self.reading()  # the decision the takeover starts on, kept with the recording
        self.session = OfflineIntervention(self.source, self.controller, self.home)
        if self.limits is not None:
            self.session.limits = self.limits  # the range the backend accepts, in canonical radians
        self.feedback.mode = self.mode_decision.mode
        self.hook = OfflineDagger(
            self.session,
            lambda now: self.feedback,
            self.episode,
            live=True,
            sdk_user_range_rad=self.sdk_user_range_rad,
            language_instruction=self.language_instruction,
            dataset_hz=self.dataset_hz,
            mode_source=self.mode_record(),
            allow_simulated_sources=self.allow_simulated_sources,
            hand_slew_rad_s=self.hand_slew_rad_s,
        )

    def _latch_stop(self, op):
        """A console stop or emergency stop: latched in memory, nothing else.

        No lock that a control tick may hold, no file, no wait: the next tick sees the state and
        raises, the loop ends, and the run's cleanup stops the devices. The console gets the
        snapshot as it stands. A stop is never refused as stale: it can only be redundant.
        """
        self.state = "stopped" if op == "stop" else "estopped"
        self.key = ""
        return self.snapshot()

    # What the console is told when the recording was left without its review because the runner's
    # lock stayed held by a console handler.
    LOCK_HELD = "the runner's lock stayed held by the console; the RAW episode was not written"

    def _decide(self, op, message):
        """The operator's keep or discard of the finished takeover's recording, with the ownership,
        freshness and sequence rules of done / key / finish. One decision a recording: after it,
        every further keep and discard is refused. A keep's RAW write runs in another process: no
        control tick and no stop waits for it (``close`` gives it its bounded wait)."""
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
            # The console sends the data dir of this keep -- the operator may have changed it while
            # the client runs -- and the runner checks it for itself before anything is written.
            reason = dagger_review.validate_data_dir(message.get("data_dir"))
            if reason is not None:
                raise ValueError(f"{dagger_review.DATA_DIR_MESSAGE}（{reason}）")
            self.raw_error = None
            self.archiving = True
            review = self.review
            review.state = dagger_review.ARCHIVING
            data_dir = str(message["data_dir"])

            def write():
                review.keep(data_dir)
                self.raw_episode = review.raw_episode
                self.raw_error = review.error if review.state == dagger_review.KEEP_FAILED else None
                self.archiving = False

            self.archive_thread = threading.Thread(target=write, name="g7-dagger-raw", daemon=True)
            self.archive_thread.start()
        else:
            self.review.discard()
        return self.snapshot()

    def _begin_review(self, wait_s=0.0):
        """Stop the finished takeover's recording for the operator's review.

        The recorder drains off the control thread before a child reads and validates its files.
        Nothing is written under the raw root until the operator keeps it. The
        runner's lock is taken for an instant and never waited for on the control thread: a console
        handler that holds it is not waited for here, so nothing a console request does under that
        lock can hold up a tick or the stop a tick has to see. The review is tried once more by the
        cleanup (``end_recording``), which waits for the lock's bound there.
        Returns ``"started"``, ``"already"``, ``"not_ready"`` or ``"lock_held"``.
        """
        hook = self.hook
        if hook is None or self.session is None or self.session.phase != "finished" or self.review is not None:
            return "not_ready"
        if not self.lock.acquire(blocking=True, timeout=wait_s):
            return "lock_held"
        try:
            if self.review is not None:
                return "already"
            if not hook.archive_ready():
                return "not_ready"  # nothing was recorded, or the last tick's report is still missing
            self.review = dagger_review.RecordingReview(hook)
        finally:
            self.lock.release()
        self.review.start()
        return "started"

    def end_recording(self):
        """Nothing is recorded any more. What it waits for is bounded: the recorder's writer, then the
        review process. Called once the devices were stopped. An unfinished takeover
        is left as recorded, incomplete; a finished one whose last send report never arrived begins
        its review here, and is left unarchived for its operator either way."""
        hook = getattr(self, "hook", None)
        if hook is not None:
            hook.end()
            # Not the control thread: the runner's lock is waited for here, for its bound.
            if self._begin_review(wait_s=RUNNER_LOCK_WAIT_S) == "lock_held":
                self.raw_error = self.raw_error or self.LOCK_HELD
                print(f"[G7-DAGGER] RAW episode not written: {self.raw_error}", flush=True)
        super().close_recording()

    close_recording = end_recording  # the base runner's own loop

    def loop_finished(self):
        """The control loop is done with this runner. Memory only: the devices are stopped only
        afterwards, so the recording is ended by ``devices_stopped``, in the run's cleanup, never
        here."""

    def loop_ending(self, reason):
        """The control loop is ending. Memory only: the reason is latched for the recording's status."""
        self.loop_end = str(reason)
        hook = getattr(self, "hook", None)
        if hook is not None:
            hook.loop_ending(reason)

    def devices_stopped(self, report):
        """The devices were stopped. The report is latched for the recording's status; only now,
        with nothing moving on this process's command, is the recording ended and waited for."""
        hook = getattr(self, "hook", None)
        if hook is not None:
            hook.stop_report = dict(report)
        self.end_recording()

    def _ingest_glove(self, now):
        # Only while nobody has taken over: a session polls and ingests the glove itself.
        sample = self.source.poll()
        if sample is not None:
            self.controller.ingest(sample, max(now, sample.received_monotonic_ns))

    def select(self, now, policy, observation):
        if not self.lock.acquire(timeout=RUNNER_LOCK_WAIT_S):
            raise RuntimeError(f"runner lock held by another thread for over {RUNNER_LOCK_WAIT_S:g} s")
        self.loop_lock = True
        try:
            if self.state != "running" or self.done.is_set():
                raise RunnerStoppedError("runner stopped")
            if self.session and self.session.phase != "finished" and now - self.last_heartbeat > HEARTBEAT_NS:
                raise RuntimeError("Web heartbeat lost; recovery required")
            health = observation.get("_offline_device_health")
            if not isinstance(health, dict):
                raise RuntimeError("the control loop reported no device health")
            self.cycles += 1
            self.stable += 1
            # What the policy saw this tick: the arm it was shown and the hand command it was shown.
            # The feedback carries the arm measurement's own time, from the one sample the
            # observation was built from; the tick never refreshes it.
            received = health["arm"]["feedback_received_ns"]
            self.feedback.stamp = int(received) if received is not None else -1
            self.feedback.healthy = bool(health["healthy"])
            self.interlock = health.get("reason")
            self.feedback.state[:6] = np.asarray(observation["state"], dtype=np.float64)[:6]
            self.at_home = bool(self.session and self.session.at_home(self.feedback.state[:6]))
            # The devices come before everything else, in every phase: before a takeover, during
            # one and after one finished. A device that is not healthy, or an arm whose sender
            # stopped reporting, ends the run whoever owns the hand: nothing is refused and nothing
            # goes on as if the policy alone were still safe to run.
            if not health["healthy"]:
                raise RuntimeError(f"device interlock: {health['reason']}")
            since = self.last_report_ns if self.last_report_ns is not None else self._arm_stream_start_ns
            if since is None or now - since > SEND_REPORT_MAX_AGE_NS:
                raise RuntimeError("arm sender silent: no send report")
            if not self.session:
                self._ingest_glove(now)
                return policy
            if self.session.phase == "finished":
                # A finished recorder retains the hand: never the policy's old hand chunk.
                selected = policy.copy()
                selected[6:] = self.hook.to_checkpoint(self.feedback.effective_hand)
                return selected
            self.intervention_cycles += 1
            self.manual_finish = self.key == "stop"
            self.hook.key = "" if self.manual_finish else self.key
            self.key = ""
            try:
                # What is wrong with the takeover itself, and only that, may still be refused.
                return self.hook.select(now, policy, observation)
            except Exception as exc:
                if "applied_stamp" in self.session.takeover:
                    raise  # after the first applied tick the same error faults the whole run
                transient = transient_first_frame_reason(exc)
                if transient is None or self.first_frame_failures >= FIRST_FRAME_TRANSIENT_RETRIES:
                    # Not a moment's condition, or the retry window is over: refused, with the
                    # last reason the takeover gave.
                    return self._refuse(transient or exc, policy)
                # A moment's condition: this tick still sends the policy's own 17D -- nothing is
                # recorded and no takeover command goes out -- and the takeover is retried on the
                # next tick, within the window.
                self.first_frame_failures += 1
                if self.session.phase == "fault":
                    # The session raised, so it cannot be continued: rebuild it and its hook. The
                    # owner, the sequence and the episode path stay; the rebuild runs inside the
                    # control thread's lock, and this one tick may take longer for it.
                    self._discard_unstarted_hook()
                    self._activate_takeover()
                return policy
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
        """The takeover was refused before anything of it was applied: nothing of it was sent or
        recorded, so the policy keeps its run. The console reads why in ``refused`` and how often
        in ``refusals``. The hook's media writer and its empty recording directory go with it, so
        a refused takeover leaves nothing behind."""
        self.refusals += 1
        self.refused = str(exc)
        print(f"[G7-DAGGER] takeover refused: {self.refused}", flush=True)
        self._discard_unstarted_hook()
        self.session, self.owner, self.sequence = None, None, 0
        return policy

    def _discard_unstarted_hook(self):
        """End a hook that never applied anything and remove what it had made ready: its media
        writer and the empty recording directory go, so nothing is left on disk."""
        hook, self.hook = self.hook, None
        if hook is not None:
            hook.end()  # nothing was recorded; this never waits
            if not hook.rows:
                hook.discard_unstarted()

    def committed(self, result, arm, *, tick, arm_publish_stamp, arm_events=None):
        try:
            # The hand state is the acknowledged command, converted back once. The policy's posture
            # is what a takeover inherits, so this runs before any takeover as well.
            accepted = np.asarray(result.effective_checkpoint_qcmd_rad, dtype=np.float64)
            self.feedback.effective_hand = HAND_MAP.actual_to_canonical(accepted)
            self.feedback.state[6:] = self.feedback.effective_hand
            self.last_accepted_sdk = accepted.copy()
            observe = getattr(self.posture_source, "observe", None)
            if callable(observe):
                observe(accepted, time.monotonic_ns())  # a simulated hand follows what was accepted
            if self.hook and self.hook.pending is not None:
                now = time.monotonic_ns()
                posture = self.posture_source.read(now)
                # The recorder checks the acknowledgement against the request and the backend's own
                # limits, and says how the two differ; one they do not explain is refused there.
                acceptance = self.hook.committed(
                    result,
                    arm,
                    tick=tick,
                    arm_publish_stamp=arm_publish_stamp,
                    arm_events=arm_events,
                    posture=None
                    if posture is None
                    else {
                        "sdk_user_rad": posture.sdk_user_rad.tolist(),
                        "received_ns": posture.received_ns,
                        "kind": posture.kind,
                        "simulated": posture.simulated,
                        "sequence": posture.sequence,
                    },
                )
                self.feedback.mode = self.session.shape.mode
                if self.session.phase != "finished":
                    # The session continues from what the backend accepted, not from what it asked; and
                    # it keeps when the backend accepted it, so that the finish can tell this request's
                    # acknowledgement from one older than the request.
                    accepted_ns = int(getattr(result, "sent_monotonic_ns", 0) or 0) or time.monotonic_ns()
                    self.session.commit(self.feedback.effective_hand, acceptance, accepted_ns=accepted_ns)
                if self.manual_finish or self.session.phase == "confirmed":
                    self._finish_recording(now, manual=self.manual_finish)
            self.writer_threads.add(threading.get_ident())
            if len(self.writer_threads) != 1:
                raise RuntimeError("multiple device writers")
            self.sends += 1
        finally:
            self.loop_lock = False
            self.lock.release()

    def _finish_recording(self, now, *, manual):
        # Called under the tick lock after the final command acknowledgement.
        if self.session.phase == "finished" or self.done.is_set() or self.state != "running" or self.hook.write_error:
            return
        evidence = self.finish_evidence(now)
        if evidence["physical_state"] == mode_sources.POSTURE_STATE_FAULT:
            if manual:
                raise RuntimeError(evidence["physical_reason"])
            return
        if not evidence["ok"]:
            if not manual:
                return
            # Successful local recording, without claiming Mode 2 or a v5 training basis.
            evidence["finish_basis"] = "manual_recording_end"
        evidence["trigger"] = "manual" if manual else "automatic"
        evidence["automatic_conditions_met"] = evidence["ok"]
        if manual and not evidence["ok"]:
            evidence["automatic_condition_reason"] = evidence["reason"]
            evidence.update(ok=True, reason=None)
        self.session.phase = "finished"
        self.hook.finish_confirmation = evidence
        self.hook.finish()  # the arm sidecar stays open for the last report
        if not self.hook.rows:
            # A takeover that recorded nothing produces no recording: its media writer and empty
            # directory go now (the review will never see it), while the hook object stays for the
            # finished-session branch of ``select`` to keep holding the hand.
            self.hook.discard_unstarted()

    def record_arm_events(self, events):
        hook = getattr(self, "hook", None)
        if hook is not None:
            # Raises when a report is of another command than this loop published.
            hook.record_arm_events(events)
        if events:
            self.last_report_ns = max(self.last_report_ns or 0, *(int(event.sent_monotonic_ns) for event in events))
            if hook is not None:
                self._begin_review()  # once the last recorded tick has its send report

    def console_stop(self, exc):
        """Whether ``exc`` ended the control loop because the console stopped or emergency-stopped it."""
        return isinstance(exc, RunnerStoppedError)

    def close(self):
        """The run's cleanup, once the devices were stopped and released. A keep whose RAW write is
        in progress and a review still finalizing each get their bounded wait here; then the
        console socket and the glove close. Nothing in it precedes a device stop, and the whole of
        it runs under one bound (``_wrap_up_recording``). A recording the operator never decided is
        left exactly where it was recorded, unarchived."""
        if self.closed:
            return
        self.closed = True
        try:
            self.end_recording()
            hook = getattr(self, "hook", None)
            if hook is not None:
                if self.archive_thread is not None:
                    self.archive_thread.join(timeout=ARCHIVE_TIMEOUT_S)
                    if self.archive_thread.is_alive():
                        self.raw_error = self.raw_error or (
                            f"the RAW archive did not finish within {ARCHIVE_TIMEOUT_S:g} s"
                        )
                        print(f"[G7-DAGGER] {self.raw_error}", flush=True)
                if self.review is not None and self.review.thread is not None:
                    self.review.thread.join(timeout=ARCHIVE_TIMEOUT_S)
                    if self.review.thread.is_alive():
                        print(
                            f"[G7-DAGGER] the recording's review did not finish within {ARCHIVE_TIMEOUT_S:g} s",
                            flush=True,
                        )
                elif self.review is None:
                    # An unfinished takeover: bounded media drain, and the status says how it ended. A
                    # finished one whose review could not be started says that too. Neither is archived.
                    if self.raw_error == self.LOCK_HELD:
                        reason = f"raw episode not written: {self.raw_error}"
                    else:
                        reason = None if not self.error else f"fault: {self.error}"
                    hook.finalize(reason=reason)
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


class ConsoleServer(socketserver.ThreadingUnixStreamServer):
    # A handler that waits for the runner must never hold the close, nor the process at exit.
    daemon_threads = True
    block_on_close = False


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
            self.server = ConsoleServer(str(self.path), Handler)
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


def start(
    args,
    *,
    hand_backend,
    hand_sdk_user,
    home_arm,
    server_declared_mode=None,
    mode_source=None,
    posture_source=None,
    allow_simulated_sources=False,
    relax_mode_source=True,
    finish_without_measured_posture=True,
):
    """Open the glove, then the console socket. Any failure here happens before the robot is enabled.

    Started from the command line, this connects no grasp mode source and no posture source: the
    policy gives 17D actions only. By the user's requirement of 2026-12-17 that does not refuse the
    takeover: it starts on the operator's configured mode (--dagger-mode, else the console's
    --policy-grasp-mode), recorded as untrusted, and finishes on the session's confirmation plus this
    request's acknowledgement, recorded as unconfirmed by a measurement (``grasp_mode_source.USER_REQUIREMENT``).
    With no configured mode there is no mode to start from, and a takeover is refused with the reason;
    ``run_pi05_real.choose_dagger_mode`` settles the mode once while the task is prepared, so that it
    never comes to that on a configured task.
    ``mode_source`` and ``posture_source`` are for offline checks, and a simulated reading is taken
    only when ``allow_simulated_sources`` is set, which nothing on the command line does; so are
    ``relax_mode_source=False`` and ``finish_without_measured_posture=False``, the strict rule.
    """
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
            server_declared_mode=server_declared_mode,
            mode_source=mode_source,
            posture_source=posture_source,
            allow_simulated_sources=allow_simulated_sources,
            limits=effective_limits(hand_backend.sdk_user_range_rad),
            closure_source=args.closure_source,
            language_instruction=args.prompt,
            dataset_hz=CONTROL_HZ,
            hand_slew_rad_s=hand_backend.max_velocity_rad_s,
            relax_mode_source=relax_mode_source,
            finish_without_measured_posture=finish_without_measured_posture,
        )
        runner.socket = DaggerSocket(runner, args.dagger_socket)
    except BaseException:
        source.close()
        raise
    mode, why_not = runner.reading()
    print(
        f"[G7-DAGGER] glove on {args.glove_port}; console socket {args.dagger_socket}; "
        f"closure {args.closure_source}; grasp mode source: {runner.mode_source.describe().get('kind') or 'none'}; "
        f"declared: --dagger-mode {args.dagger_mode or '-'}, policy server {server_declared_mode or '-'}; "
        f"episodes under {args.dagger_raw}, RAW under {args.dagger_raw}/raw",
        flush=True,
    )
    decision = runner.mode_decision
    if mode is None:
        how = f"no takeover may start: {why_not}"
    elif decision.trusted:
        how = f"takeover may start in grasp mode {mode.value} (trusted reading: {decision.basis})"
    else:
        how = (
            f"takeover may start in grasp mode {mode.value} on the operator's configured mode: no trusted reading "
            f"stands ({decision.note}); {mode_sources.USER_REQUIREMENT}"
        )
    print(f"[G7-DAGGER] {how}", flush=True)
    capability = mode_sources.posture_capability(runner.posture_source)
    if runner.finish_without_measured_posture and capability == mode_sources.POSTURE_CAPABILITY_NONE:
        print(
            "[G7-DAGGER] this deployment measures no hand posture ("
            f"{runner.posture_source.describe().get('reason')}): a finish is taken on the session's confirmation "
            "and this request's backend acknowledgement, recorded as unconfirmed by a measurement",
            flush=True,
        )
    elif runner.finish_without_measured_posture:
        print(
            "[G7-DAGGER] a finish is confirmed by a measured posture at Mode 2; with measurement that is missing "
            "or unusable it is refused (a feedback fault is not taken for a deployment without measurement)",
            flush=True,
        )
    else:
        print("[G7-DAGGER] a finish is confirmed only by a measured posture", flush=True)
    return runner
