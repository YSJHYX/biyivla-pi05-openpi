"""Keep the two grasping fingers at the demonstrated preset.

The motor-task demonstrations close the hand to one fixed preset (thumb_j2 = -30 deg,
index_j2 = 84.59 deg, SG100 SDK-user radians) and hold it unchanged until the release.
Given each 30 Hz policy row, this module snaps those two joints to the preset as soon as
the policy commands both of them inside a neighbourhood of it, and keeps them there until
the policy commands an open hand. An open hand releases the hold when the policy's plan
stays open for ``release_ticks`` rows from the current one, or when ``release_ticks``
consecutive executed rows were open (the plan is ambiguous or has run out). Either way a
brief open blip cannot drop a held object, while a committed release is honoured on its
first open row. The arm and every other hand joint pass through untouched.

The presets and thresholds come from the motor task-1 dataset; pass ``--no-hand-hold``
for a checkpoint trained on another task.

The module has no robot-SDK imports, so its contract can be tested without hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HAND_DIM = 11
THUMB_J2 = 1  # checkpoint hand order: thumb_j1, thumb_j2, thumb_j3, index_j1, index_j2, index_j3, ...
INDEX_J2 = 4

THUMB_J2_PRESET_RAD = float(np.deg2rad(-30.0))
INDEX_J2_PRESET_RAD = float(np.deg2rad(84.59))
# The aiming posture keeps both fingers more than 45 deg away from the preset.
ENTER_TOL_RAD = float(np.deg2rad(20.0))
OPEN_THUMB_J2_RAD = float(np.deg2rad(-70.0))
OPEN_INDEX_J2_RAD = float(np.deg2rad(40.0))
# The arm already retreats while the hand opens (median 0.16 rad of joint motion within
# 0.33 s of the release), so a committed release must not wait for a long count.
DEFAULT_RELEASE_TICKS = 5


@dataclass(frozen=True)
class HandHoldConfig:
    """Angles are SG100 SDK-user radians, as in the checkpoint action vector."""

    thumb_j2_preset_rad: float = THUMB_J2_PRESET_RAD
    index_j2_preset_rad: float = INDEX_J2_PRESET_RAD
    enter_tol_rad: float = ENTER_TOL_RAD
    open_thumb_j2_rad: float = OPEN_THUMB_J2_RAD
    open_index_j2_rad: float = OPEN_INDEX_J2_RAD
    release_ticks: int = DEFAULT_RELEASE_TICKS

    def __post_init__(self) -> None:
        values = (
            self.thumb_j2_preset_rad,
            self.index_j2_preset_rad,
            self.enter_tol_rad,
            self.open_thumb_j2_rad,
            self.open_index_j2_rad,
        )
        if not np.all(np.isfinite(values)) or self.enter_tol_rad <= 0.0:
            raise ValueError("HandHoldConfig angles must be finite and enter_tol_rad must be positive")
        if self.open_thumb_j2_rad >= self.thumb_j2_preset_rad - self.enter_tol_rad:
            raise ValueError("open_thumb_j2_rad must be below the preset neighbourhood")
        if self.open_index_j2_rad >= self.index_j2_preset_rad - self.enter_tol_rad:
            raise ValueError("open_index_j2_rad must be below the preset neighbourhood")
        if self.release_ticks < 1:
            raise ValueError("release_ticks must be >= 1")


class HandHold:
    """Snap and keep thumb_j2 / index_j2 at the grasp preset."""

    def __init__(self, config: HandHoldConfig | None = None) -> None:
        self.config = config if config is not None else HandHoldConfig()
        self._engaged = False
        self._open_ticks = 0

    @property
    def engaged(self) -> bool:
        return self._engaged

    def is_open(self, thumb_j2: float, index_j2: float) -> bool:
        return thumb_j2 <= self.config.open_thumb_j2_rad and index_j2 <= self.config.open_index_j2_rad

    def leading_open_run(self, hand_rows: object) -> int:
        """Count how many leading ``[T,11]`` plan rows command an open hand."""

        count = 0
        for row in np.asarray(hand_rows, dtype=np.float64).reshape(-1, HAND_DIM):
            if not self.is_open(row[THUMB_J2], row[INDEX_J2]):
                break
            count += 1
        return count

    def reset(self) -> None:
        self._engaged = False
        self._open_ticks = 0

    def apply(self, hand_q: object, *, planned_open_run: int = 0) -> np.ndarray:
        """Return the 11-dim hand command to send. ``hand_q`` is never modified.

        ``planned_open_run`` is the number of plan rows after this one that command an
        open hand; pass ``leading_open_run(chunk_buffer.remaining[:, ARM_DIM:])``.
        """

        if planned_open_run < 0:
            raise ValueError("planned_open_run must be >= 0")
        command = np.array(hand_q, dtype=np.float64, copy=True)
        if command.shape != (HAND_DIM,) or not np.all(np.isfinite(command)):
            raise ValueError(f"Hand command must be finite float[{HAND_DIM}]")
        thumb = command[THUMB_J2]
        index = command[INDEX_J2]
        if self._engaged:
            open_now = self.is_open(thumb, index)
            # +1 accounts for this row, which the plan count excludes.
            if open_now and max(planned_open_run + 1, self._open_ticks + 1) >= self.config.release_ticks:
                self._engaged = False
                self._open_ticks = 0
            else:
                self._open_ticks = self._open_ticks + 1 if open_now else 0
                command[THUMB_J2] = self.config.thumb_j2_preset_rad
                command[INDEX_J2] = self.config.index_j2_preset_rad
        elif (
            abs(thumb - self.config.thumb_j2_preset_rad) <= self.config.enter_tol_rad
            and abs(index - self.config.index_j2_preset_rad) <= self.config.enter_tol_rad
        ):
            self._engaged = True
            self._open_ticks = 0
            command[THUMB_J2] = self.config.thumb_j2_preset_rad
            command[INDEX_J2] = self.config.index_j2_preset_rad
        return command
