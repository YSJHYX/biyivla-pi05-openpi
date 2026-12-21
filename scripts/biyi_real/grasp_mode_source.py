"""Where a takeover may learn two things it cannot compute: the grasp mode the policy's hand
commands follow, and where the hand physically is.

π0.5 gives 17D actions and nothing else: no grasp mode, no mode event, no posture. The SG100
driver's MODE7 callback carries joint positions, but the map from those to the hand's joint angles
is not validated (``F_FB_PENDING``). In production today there is therefore no trusted source for
either. This module fixes the vocabulary and the checks. It provides no production source.

Six things get called "the mode". They are kept apart here:

1. the operator's declaration (``--dagger-mode``, ``--policy-grasp-mode``): what the operator
   expects. It is checked against a reading when one stands; without one, a live takeover starts
   on it and says so.
2. the policy task's mode: the grasp mode the task's demonstrations were collected in. A fact about
   the data the checkpoint was trained on; no π0.5 server reports it.
3. the grasp controller's effective mode: the mode the session's own ``GraspModeController`` is
   applying, set by the digit key the operator pressed. It says nothing about what the policy did.
4. the SG100 motor control mode (MODE7, MODE_NULL): how the motors are driven.
5. the position command the backend accepted: what was last sent, not where the hand is.
6. the measured physical posture.

A ``ModeReading`` is trusted only when its ``kind`` names where it came from and that kind is
admissible for the run. For a live takeover the only trusted kind is ``policy_output``, the policy
itself reporting the mode its hand chunk follows; no π0.5 server gives one today.

By the user's requirement of 2026-12-17 a live takeover is no longer refused for want of one
(``USER_REQUIREMENT``): it must be possible to test and to use the takeover on the real robot without a
trusted source holding it up. When no trusted reading stands, the mode is the operator's configured one
(``--dagger-mode`` first, then the console's ``--policy-grasp-mode``), and it is reported as untrusted
with its basis on the console, in the recording and in the RAW episode's sidecar, so that nothing later
mistakes it for a reading; what the source read instead, and what was declared against the mode used, is
reported with it. No mode is chosen on the operator's behalf: with no trusted reading and no configured
mode there is nothing to start from, and ``decide_mode`` says so. A run that has a terminal is asked
once, while the task is prepared and before the robot is enabled (``run_pi05_real.choose_dagger_mode``);
a run without one is refused at start with the hint. FREE is the mode of a takeover only when the
operator chose it.

The same requirement lets a live takeover finish without a measured posture where the deployment has
none to give (``LiveDaggerRunner.finish_evidence``). Whether it has is a property of the posture source a
run connected (``posture_capability``), never a conclusion drawn from one tick's missing reading: a
measurement that should be there and cannot be judged is a fault of the feedback, and the finish is
refused.
``simulated`` is a scripted source for offline checks: it is accepted only by a runner that was told to
accept it, never by one started from the command line, and it says so on every reading it produces.
``sg100_control_mode`` and ``posture_classification`` are never taken as readings: the first is not a
grasp mode, the second is a guess from joint angles that nothing has validated.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any, Protocol

import numpy as np
from sg100_teleop.control.grasp_mode import GraspMode

# The digit keys of the G7 session, as sg100_teleop.control.g7_intervention.MODE_KEYS has them.
MODE_KEYS = {
    "1": GraspMode.FREE,
    "2": GraspMode.HAND,
    "3": GraspMode.CLAW,
    "5": GraspMode.PINCH,
    "6": GraspMode.TWO_FINGER,
}
KEYS = {mode: key for key, mode in MODE_KEYS.items()}

# What a reading says it comes from.
DECLARED = "operator_declaration"
CONTROL_MODE = "sg100_control_mode"
POSTURE_CLASSIFICATION = "posture_classification"
SIMULATED = "simulated"
POLICY_OUTPUT = "policy_output"
KINDS = (DECLARED, CONTROL_MODE, POSTURE_CLASSIFICATION, SIMULATED, POLICY_OUTPUT)
NOT_A_SOURCE = {
    DECLARED: "an operator's declaration is not a trusted reading; without one it is what a live takeover starts from",
    CONTROL_MODE: "SG100 MODE7 and the like say how the motors are driven, not which grasp the hand has",
    POSTURE_CLASSIFICATION: "a grasp mode guessed from joint angles is not validated and is not taken",
}
LIVE_KINDS = (POLICY_OUTPUT,)
# How old a mode reading may be when a takeover starts. An engineering bound, not validated on hardware.
MODE_SOURCE_MAX_AGE_NS = 2_000_000_000
# What an untrusted mode of a live takeover stands on.
BASIS_DECLARATION = "operator_declaration"
# The user's requirement of 2026-12-17, reported wherever the relaxation applies: a live takeover is not
# refused, and its recording is not left incomplete, for want of a trusted grasp mode source or a measured
# hand posture. Neither is hidden: every such takeover says what its mode stood on and that its end was
# not confirmed by a measurement.
USER_REQUIREMENT = (
    "user requirement of 2026-12-17: a live takeover is not held up for want of a trusted grasp mode source "
    "or a measured hand posture"
)
# How to give a takeover its mode when no trusted reading gives it one.
HOW_TO_CONFIGURE = (
    f"pass --dagger-mode {{{', '.join(sorted(MODE_KEYS))}}} or choose the mode on the console "
    "(the AVP grasp shapes 1 FREE, 2 HAND, 3 CLAW, 5 PINCH, 6 TWO_FINGER; not SG100's MODE7)"
)

# What a posture reading says it comes from.
POSTURE_SIMULATED = "simulated"
POSTURE_SG100_CALLBACK = "sg100_mode7_callback"
POSTURE_KINDS = (POSTURE_SIMULATED, POSTURE_SG100_CALLBACK)
# None validated: the SDK callback's joint positions are not a measured hand posture until the map
# to the hand's joint angles is (F_FB_PENDING).
LIVE_POSTURE_KINDS: tuple[str, ...] = ()
# What a deployment can measure of the hand's posture: a property of the posture source a run connected,
# known when the runner is built. It is never concluded from one tick's missing reading -- a reading that
# does not arrive, or arrives late or invalid, is a fault of the feedback where there is something to
# measure with, not a deployment without measurement.
POSTURE_CAPABILITY_NONE = "none"  # nothing usable in this deployment (production today: F_FB_PENDING)
POSTURE_CAPABILITY_SIMULATED = "simulated"  # an offline check's scripted posture
POSTURE_CAPABILITY_MEASURED = "measured"  # a validated measured posture
POSTURE_CAPABILITIES = (POSTURE_CAPABILITY_NONE, POSTURE_CAPABILITY_SIMULATED, POSTURE_CAPABILITY_MEASURED)
# How the hand's posture stands at the end of a takeover, as the finish evidence records it.
POSTURE_STATE_CONFIRMED = "confirmed"  # measured, and at the accepted finish command
POSTURE_STATE_NOT_REACHED = "not_reached"  # measured, and not there
POSTURE_STATE_UNAVAILABLE = "unavailable"  # this deployment measures nothing usable
POSTURE_STATE_FAULT = "feedback_fault"  # there is measurement, and it gives nothing that can be judged
POSTURE_STATE_UNACKNOWLEDGED = "unacknowledged"  # no command of the finish mode was acknowledged to judge against
# The two things the end of a takeover can be confirmed by.
FINISH_BASIS_MEASURED = "measured_posture"
FINISH_BASIS_ACKNOWLEDGED = "session_confirmation_and_backend_acknowledgement"
# How old a posture may be when it confirms the finish mode, and how far it may lie from the
# accepted command. Engineering bounds, not validated on hardware; they need the user's word.
POSTURE_MAX_AGE_NS = 100_000_000
POSTURE_TOLERANCE_RAD = 0.02


@dataclass(frozen=True)
class ModeReading:
    mode: GraspMode
    kind: str
    established_ns: int
    sequence: int
    simulated: bool = False
    detail: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PostureReading:
    sdk_user_rad: np.ndarray  # the eleven joints, in the hand backend's SDK-user radians
    received_ns: int  # when the measurement arrived, by this host's clock
    kind: str
    sequence: int
    simulated: bool = False
    detail: dict = field(default_factory=dict)


class GraspModeSource(Protocol):
    """A source of the grasp mode the policy's hand commands follow."""

    name: str

    def read(self, now_ns: int) -> ModeReading | None:
        """The reading as it stands, or None when the source has nothing trusted to say."""

    def describe(self) -> dict:
        """What the source is, for the console and the recording."""


class HandPostureSource(Protocol):
    """A source of where the hand physically is.

    ``capability`` says what its deployment can measure, one of ``POSTURE_CAPABILITIES``; a source that
    states none is judged by ``posture_capability`` from what it says it is.
    """

    name: str
    capability: str

    def read(self, now_ns: int) -> PostureReading | None:
        """The reading as it stands, or None when the source has nothing trusted to say."""

    def describe(self) -> dict:
        """What the source is, for the console and the recording."""


class NoModeSource:
    """What production has: no source. It says so, with the reason."""

    name = "none"

    def read(self, now_ns: int) -> ModeReading | None:
        return None

    def describe(self) -> dict:
        return {
            "kind": None,
            "reason": (
                "no trusted grasp mode source is connected: the policy gives 17D actions only and reports no "
                "grasp mode of its own"
            ),
        }


class NoPostureSource:
    """What production has: no validated measured hand posture (SG100 feedback map F_FB_PENDING)."""

    name = "none"
    capability = POSTURE_CAPABILITY_NONE

    def read(self, now_ns: int) -> PostureReading | None:
        return None

    def describe(self) -> dict:
        return {
            "kind": None,
            "reason": "no validated measured hand posture in this loop (SG100 feedback map F_FB_PENDING)",
        }


def grasp_mode(value: Any) -> GraspMode | None:
    """The grasp mode a value names, or None when it names none.

    A digit key of the session (``"5"``), the mode's own name (``"pinch"``) or a ``GraspMode``. An
    integer never names one: SG100's MODE7 is a motor control mode that happens to be a number.
    """
    if isinstance(value, GraspMode):
        return value
    if isinstance(value, bool) or not isinstance(value, str | np.str_):
        return None
    if value in MODE_KEYS:
        return MODE_KEYS[value]
    try:
        return GraspMode(value)
    except ValueError:
        return None


@dataclass(frozen=True)
class ModeDecision:
    """What a takeover may start from: the mode, whether it is trusted, and what it stands on.

    ``basis`` is a trusted reading's kind or ``BASIS_DECLARATION``; ``reason`` says why no mode stands (a
    run without the relaxation, or one with no trusted reading and no configured mode); ``note`` says why
    the source's reading was not taken and what was declared against the mode used.
    """

    mode: GraspMode | None
    trusted: bool
    basis: str | None
    reason: str | None
    note: str | None


def _trusted_reading(reading, *, now_ns, live, allow_simulated, source_says):
    """``(the mode of a reading this run takes as trusted, or None; why not, or None)``."""
    if reading is None:
        return None, source_says or "no trusted grasp mode source is connected"
    if reading.kind not in KINDS:
        return None, f"grasp mode source of unknown kind {reading.kind!r}"
    if reading.kind in NOT_A_SOURCE:
        return None, f"the grasp mode reading is a {reading.kind} reading: {NOT_A_SOURCE[reading.kind]}"
    if (reading.kind == SIMULATED or reading.simulated) and not allow_simulated:
        return None, "the grasp mode reading is simulated; only an offline check may start on it"
    admissible = LIVE_KINDS + ((SIMULATED,) if allow_simulated else ())
    if live and reading.kind not in admissible:
        return None, f"a live takeover takes no {reading.kind} grasp mode source as trusted"
    age = now_ns - int(reading.established_ns)
    if not 0 <= age <= MODE_SOURCE_MAX_AGE_NS:
        return None, (
            f"the grasp mode reading is {'from the future' if age < 0 else f'{age / 1e9:.2f} s old'}; "
            f"a takeover trusts one at most {MODE_SOURCE_MAX_AGE_NS / 1e9:g} s old"
        )
    mode = grasp_mode(reading.mode)
    if mode is None:
        return None, (
            f"the grasp mode source names no grasp mode: {reading.mode!r} (SG100 MODE7 and the like are motor "
            "control modes, not grasp modes)"
        )
    return mode, None


def decide_mode(
    reading: ModeReading | None,
    *,
    declarations: dict,
    now_ns: int,
    live: bool,
    allow_simulated: bool = False,
    source_says: str | None = None,
    relax_live: bool = True,
) -> ModeDecision:
    """What a takeover may start from.

    ``declarations`` are the operator's, by where each came from. A trusted reading (``_trusted_reading``)
    is the mode, and each declaration must agree with it. Without one, a live takeover with
    ``relax_live`` (every one started from the command line, by ``USER_REQUIREMENT``) starts on the
    operator's declarations in the order given -- ``--dagger-mode`` first, then the console's
    ``--policy-grasp-mode`` -- and reports itself untrusted; a declaration that names no grasp mode is
    not one. With no trusted reading and no declaration that names a mode there is no mode to start
    from: the decision has no mode and its ``reason`` says how to configure one. Nothing is chosen on the
    operator's behalf, FREE least of all. Without the relaxation -- an offline check, or a run that asked
    for the strict rule -- every reason the reading does not stand is a refusal, and the declarations
    are checked first.
    """
    declared = {name: grasp_mode(value) for name, value in declarations.items() if value is not None}
    unnamed = {name: declarations[name] for name, mode in declared.items() if mode is None}
    named = {name: mode for name, mode in declared.items() if mode is not None}
    disagreements = (
        {name: mode.value for name, mode in named.items()} if len({mode.value for mode in named.values()}) > 1 else None
    )
    reading_mode, reading_problem = _trusted_reading(
        reading, now_ns=now_ns, live=live, allow_simulated=allow_simulated, source_says=source_says
    )
    against = {name: mode.value for name, mode in named.items() if mode != reading_mode}
    if not (live and relax_live):
        # The strict rule: the declarations are checked first, then the reading.
        if unnamed:
            return ModeDecision(
                None,
                trusted=False,
                basis=None,
                reason=f"{' and '.join(unnamed)} do not name a grasp mode ({unnamed}): SG100 MODE7 and the like are motor control modes",
                note=None,
            )
        if disagreements:
            return ModeDecision(
                None,
                trusted=False,
                basis=None,
                reason=f"the operator's declarations disagree: {disagreements}",
                note=None,
            )
        if reading_mode is None:
            return ModeDecision(None, trusted=False, basis=None, reason=reading_problem, note=None)
        if against:
            return ModeDecision(
                None,
                trusted=False,
                basis=None,
                reason=f"the operator declared {next(iter(against.values()))} but the grasp mode source reads {reading_mode.value}",
                note=None,
            )
        return ModeDecision(reading_mode, trusted=True, basis=reading.kind, reason=None, note=None)
    if reading_mode is not None:
        note = (
            "; ".join(
                part
                for part in (
                    f"declared against the reading: {against}" if against else None,
                    f"{' and '.join(unnamed)} do not name a grasp mode: {unnamed}" if unnamed else None,
                )
                if part
            )
            or None
        )
        return ModeDecision(reading_mode, trusted=True, basis=reading.kind, reason=None, note=note)
    # The relaxation: no trusted reading stands, and the takeover is not refused for it.
    notes = [reading_problem]
    if unnamed:
        notes.append(f"{' and '.join(unnamed)} do not name a grasp mode: {unnamed}")
    first = next(iter(named.items()), None)
    if disagreements:
        notes.append(f"the operator's declarations disagree: {disagreements}; {first[0]} taken")
    # What a declaration stands in for, said wherever the mode is read: the source's own reason (above)
    # says only why no reading stands, the same words where the takeover is refused for want of a mode.
    stands_in = "; a takeover starts on the operator's configured mode and reports itself untrusted"
    if first is not None:
        return ModeDecision(
            first[1], trusted=False, basis=BASIS_DECLARATION, reason=None, note="; ".join(notes) + stands_in
        )
    if reading is not None and reading.kind == DECLARED and not reading.simulated:
        mode = grasp_mode(reading.mode)
        if mode is not None:
            return ModeDecision(
                mode, trusted=False, basis=BASIS_DECLARATION, reason=None, note="; ".join(notes) + stands_in
            )
    # No trusted reading and no declaration that names a grasp mode: nothing to start from. The mode is
    # neither guessed nor defaulted -- the task is asked for it once while it is prepared
    # (run_pi05_real.choose_dagger_mode), and a takeover that gets this far without it is refused.
    said = "; ".join(notes)
    return ModeDecision(
        None,
        trusted=False,
        basis=None,
        reason=f"no grasp mode is configured for the takeover ({said}); {HOW_TO_CONFIGURE}",
        note=said,
    )


def posture_capability(source) -> str:
    """What ``source``'s deployment can measure of the hand's posture: one of ``POSTURE_CAPABILITIES``.

    A source that says it (``capability``) is believed. One that does not is judged by what it says it is:
    no kind at all, or the SG100 callback whose map to the hand's joints is not validated, measures
    nothing usable; a simulated kind is an offline check's stand-in; anything else is taken to measure,
    so that its missing readings count as faults of the feedback and never as a deployment without
    measurement.
    """
    stated = getattr(source, "capability", None)
    if stated in POSTURE_CAPABILITIES:
        return stated
    kind = (source.describe() or {}).get("kind")
    if kind is None or kind == POSTURE_SG100_CALLBACK:
        return POSTURE_CAPABILITY_NONE
    if kind == POSTURE_SIMULATED:
        return POSTURE_CAPABILITY_SIMULATED
    return POSTURE_CAPABILITY_MEASURED


def check_mode_reading(
    reading: ModeReading | None,
    *,
    declarations: dict,
    now_ns: int,
    live: bool,
    allow_simulated: bool = False,
    source_says: str | None = None,
    relax_live: bool = True,
) -> tuple[GraspMode | None, str | None]:
    """``(the mode a takeover may start from, or None; why not, or None)`` -- ``decide_mode`` in two values."""
    decision = decide_mode(
        reading,
        declarations=declarations,
        now_ns=now_ns,
        live=live,
        allow_simulated=allow_simulated,
        source_says=source_says,
        relax_live=relax_live,
    )
    return decision.mode, decision.reason


def check_posture_reading(
    reading: PostureReading | None,
    *,
    now_ns: int,
    live: bool,
    allow_simulated: bool = False,
    source_says: str | None = None,
) -> str | None:
    """Why a posture reading cannot confirm the finish mode, or None when it can be judged."""
    if reading is None:
        # A source that says why it reads nothing is quoted; one that does not, a measuring deployment's
        # source that gave nothing this time, says only that.
        return source_says or "the posture source gave no reading"
    if reading.kind not in POSTURE_KINDS:
        return f"posture source of unknown kind {reading.kind!r}"
    if (reading.kind == POSTURE_SIMULATED or reading.simulated) and not allow_simulated:
        return "the posture reading is simulated; only an offline check may confirm a finish on it"
    if reading.kind == POSTURE_SG100_CALLBACK:
        return "SG100 MODE7 callback positions are not a measured hand posture until the feedback map is validated (F_FB_PENDING)"
    admissible = LIVE_POSTURE_KINDS + ((POSTURE_SIMULATED,) if allow_simulated else ())
    if live and reading.kind not in admissible:
        return f"a live finish is confirmed by no {reading.kind} posture source"
    angles = np.asarray(reading.sdk_user_rad, dtype=np.float64)
    if angles.shape != (11,) or not np.isfinite(angles).all():
        return "the posture reading is not finite 11D"
    age = now_ns - int(reading.received_ns)
    if not 0 <= age <= POSTURE_MAX_AGE_NS:
        return f"the posture reading is {'from the future' if age < 0 else f'{age / 1e6:.0f} ms old'}"
    return None


def posture_reaches(
    reading: PostureReading, accepted_sdk_user_rad, tolerance_rad=POSTURE_TOLERANCE_RAD
) -> tuple[bool, float]:
    """``(whether the measured posture is at the accepted command, the largest gap in radians)``."""
    gap = np.asarray(reading.sdk_user_rad, dtype=np.float64) - np.asarray(accepted_sdk_user_rad, dtype=np.float64)
    worst = float(np.max(np.abs(gap)))
    return worst <= tolerance_rad, worst


class SimulatedModeSource:
    """A scripted grasp mode for offline checks. Every reading says it is simulated."""

    name = SIMULATED

    def __init__(self, mode, *, stale_after_ns: int | None = None):
        self.mode = grasp_mode(mode)
        if self.mode is None:
            raise ValueError(f"{mode!r} names no grasp mode")
        self.stale_after_ns = stale_after_ns
        self.born_ns: int | None = None
        self.sequence = 0

    def read(self, now_ns: int) -> ModeReading | None:
        if self.born_ns is None:
            self.born_ns = int(now_ns)
        if self.stale_after_ns is not None and now_ns - self.born_ns > self.stale_after_ns:
            # A source that stopped updating: its last reading, as old as it is.
            return ModeReading(
                self.mode, SIMULATED, self.born_ns, self.sequence, simulated=True, detail={"stale": True}
            )
        self.sequence += 1
        return ModeReading(
            self.mode,
            SIMULATED,
            int(now_ns),
            self.sequence,
            simulated=True,
            detail={"note": "scripted for offline checks"},
        )

    def describe(self) -> dict:
        return {"kind": SIMULATED, "simulated": True, "mode": self.mode.value, "note": "scripted for offline checks"}


class _Reading:
    """A source that answers with whatever it was last handed, labelled as its kind says."""

    def __init__(self, kind, *, simulated):
        self.name = kind
        self.kind, self.simulated, self.sequence, self.last = kind, simulated, 0, None

    def hand(self, value):
        self.last = value
        self.sequence += 1

    def describe(self) -> dict:
        return {"kind": self.kind, "simulated": self.simulated}


class SimulatedHandPostureSource(_Reading):
    """The hand as a first-order lag of what the backend accepted: a measured posture for offline
    checks that moves like a hand and reports where it got to. Every reading says it is simulated."""

    LAG = 0.35  # how much of the gap to the accepted command one 30 Hz tick closes
    capability = POSTURE_CAPABILITY_SIMULATED

    def __init__(self):
        super().__init__(POSTURE_SIMULATED, simulated=True)
        self.position: np.ndarray | None = None
        self.received_ns: int | None = None

    def observe(self, accepted_sdk_user_rad, now_ns: int) -> None:
        """What the backend last accepted; the simulated hand moves towards it."""
        accepted = np.asarray(accepted_sdk_user_rad, dtype=np.float64)
        self.position = (
            accepted.copy() if self.position is None else self.position + self.LAG * (accepted - self.position)
        )
        self.received_ns = int(now_ns)
        self.sequence += 1

    def read(self, now_ns: int) -> PostureReading | None:
        if self.position is None:
            return None
        return PostureReading(
            self.position.copy(),
            int(self.received_ns),
            self.kind,
            self.sequence,
            simulated=True,
            detail={"note": "scripted for offline checks: a lag of the accepted command"},
        )
