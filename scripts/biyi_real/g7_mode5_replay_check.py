#!/usr/bin/env python3
"""Offline Mode 5 (PINCH) single-switch check for one G7 recording.

Input is the replay.csv written by the vendor tool
``examples/capture_replay/g7_replay``. Every control tick pushes the latest
frame through the unmodified production chain of the AVP-SG100 tree:

    G7 21 points -> g7_joints_to_hand -> AVPHandFeatureExtractor
        -> AVP calibration -> canonical.index_flexion
        -> ClosureSignalConditioner -> GraspModeController(PINCH)

No hardware, no worktree and no file inside the SDK package is touched.
The takeover closure offset is zero here: this characterises the switch
itself, not one takeover.

    python -I g7_mode5_replay_check.py TAKE_DIR [--out OUT_DIR]
    python -I g7_mode5_replay_check.py --selftest

The report also gives the thumb tip - index tip distance of the recording
(``travel.aperture_mm``), unmapped: the closure evidence of the aperture
source puts it through a run's two endpoints (scripts/biyi_real/g7_dagger.py).
The AVP tree is ``G7_AVP_ROOT`` in the environment, the runner's default
when it is not set. The report names the paths as they were given on the
command line: given relative ones, it carries no machine's paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from scipy.stats import spearmanr

# The AVP tree whose chain is replayed, the one the takeover will load: G7_AVP_ROOT names it, and without
# it the runner's own default stands (DEFAULT_AVP_ROOT of scripts/biyi_real/run_pi05_real.py).
AVP_ROOT = Path(os.environ.get("G7_AVP_ROOT", "/home/khan/AVP-SG100"))
sys.path.insert(0, str(AVP_ROOT))

from sg100_teleop.calibration.io import load_calibration  # noqa: E402
from sg100_teleop.control.closure_conditioner import ClosureSignalConditioner  # noqa: E402
from sg100_teleop.control.grasp_mode import PINCH_J2_TRAVEL_RAD  # noqa: E402
from sg100_teleop.control.grasp_mode import PINCH_THUMB_J2_CLOSED_RAD  # noqa: E402
from sg100_teleop.control.grasp_mode import PINCH_THUMB_J2_OPEN_RAD  # noqa: E402
from sg100_teleop.control.grasp_mode import GraspMode  # noqa: E402
from sg100_teleop.control.grasp_mode import GraspModeController  # noqa: E402
from sg100_teleop.run_hand_teleop import DEFAULT_CALIBRATION  # noqa: E402
from sg100_teleop.tracking.avp_adapter import AVPHandAdapter  # noqa: E402
from sg100_teleop.tracking.g7_source import g7_joints_to_hand  # noqa: E402

TICK_HZ = 30.0  # production control rate; the intervention ingests one new sample per tick
INDEX_TIP, THUMB_TIP = 8, 4  # G7 point indices
FINGERS = ("thumb", "index", "middle", "ring", "little")
ANGLE_JOINTS = {
    "thumb": ("abduction", "proximal", "roll", "middle", "middle_roll", "distal"),
    "index": ("abduction", "roll", "proximal", "middle", "distal"),
    "middle": ("abduction", "roll", "proximal", "middle", "distal"),
    "ring": ("abduction", "roll", "proximal", "middle", "distal"),
    "little": ("abduction", "roll", "proximal", "middle", "distal"),
}
SERIES = (
    "frame",
    "bend_deg",
    "closure_raw",
    "closure",
    "index_j2_deg",
    "thumb_j2_deg",
    "index_j2_free_deg",
    "thumb_j2_free_deg",
    "latched",
)


def _norm(name: str) -> str:
    """Lower-case a header cell and drop a trailing unit such as ``(m)`` or ``_rad``."""
    name = re.sub(r"[\[(].*?[\])]\s*$", "", name).strip().lower()
    return re.sub(r"_(m|mm|rad|deg|us|mps2|radps)$", "", name)


def _numbers(column) -> np.ndarray:
    return np.asarray([float(value) if str(value).strip() else np.nan for value in column])


def _is_numeric(column) -> bool:
    try:
        _numbers(column)
    except ValueError:
        return False
    return True


def load_replay(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        names = [name.strip() for name in next(reader)]
        rows = [row for row in reader if row]
    width = min(len(names), *map(len, rows)) if rows else 0
    table = np.asarray([row[:width] for row in rows], dtype=object).reshape(len(rows), width)
    names = names[:width]
    lookup = {}
    for i, name in enumerate(names):
        lookup.setdefault(_norm(name), i)

    def find(*keys):
        return next((lookup[key] for key in keys if key in lookup), None)

    # 21 joints x (x, y, z). Preferred form is joint<k>_x; otherwise take the
    # first three numeric columns of each joint<k> block.
    starts = [find(f"joint{k}_x", f"joint{k}x", f"joint{k}px", f"j{k}_x") for k in range(21)]
    if None not in starts:
        position_columns = [list(range(starts[k], starts[k] + 3)) for k in range(21)]
    else:
        block = [
            next(
                (
                    i
                    for i, name in enumerate(names)
                    if _norm(name) == f"joint{k}" or _norm(name).startswith(f"joint{k}_")
                ),
                None,
            )
            for k in range(21)
        ]
        if None in block:
            raise SystemExit("cannot locate joint0..joint20 columns; header starts: " + ", ".join(names[:30]))
        block.append(next((i for i, name in enumerate(names) if "forearm" in _norm(name)), width))
        position_columns = []
        for k in range(21):
            numeric = [i for i in range(block[k], block[k + 1]) if _is_numeric(table[:, i])]
            if len(numeric) < 3:
                raise SystemExit(f"joint{k} block has fewer than three numeric columns")
            position_columns.append(numeric[:3])
    position = np.stack(
        [np.stack([_numbers(table[:, column]) for column in joint], axis=1) for joint in position_columns], axis=1
    )

    angles = {}
    for finger, joints in ANGLE_JOINTS.items():
        for joint in joints:
            column = find(f"{finger}_{joint}_joint", f"{finger}_{joint}_joint_rad")
            if column is not None and _is_numeric(table[:, column]):
                angles[f"{finger}_{joint}_joint"] = _numbers(table[:, column])
    return {
        "names": names,
        "position": position,
        "finite": np.isfinite(position).all(axis=(1, 2)),
        "relative_us": _numbers(table[:, find("relative_us", "relative")])
        if find("relative_us", "relative") is not None
        else None,
        "angles": angles,
        "ik_status": _numbers(table[:, find("ik_status")]) if find("ik_status") is not None else None,
        "missing_before": _numbers(table[:, find("missing_before")]) if find("missing_before") is not None else None,
        "quality_columns": [
            name
            for name in names
            if re.search(r"thumb|index", name, re.IGNORECASE) and re.search(r"conf|valid|interf", name, re.IGNORECASE)
        ],
    }


def replay(
    position: np.ndarray,
    relative_us: np.ndarray | None,
    neutral_deg: float | None = None,
    active_deg: float | None = None,
) -> dict:
    """One production control tick per ``step`` glove frames; the latest frame wins.

    ``neutral_deg`` / ``active_deg`` replace the loaded index_flexion endpoints for a
    what-if run; everything else in the chain is the production code.
    """
    n = len(position)
    if relative_us is not None and np.isfinite(relative_us).all() and n > 2:
        rate = 1e6 / float(np.median(np.diff(relative_us)))
    else:
        rate = 120.0
    step = max(1, int(round(rate / TICK_HZ)))
    adapter = AVPHandAdapter(load_calibration(DEFAULT_CALIBRATION))
    if neutral_deg is None and active_deg is None:
        calibration = adapter.calibration.unidirectional["index_flexion"]
    else:
        from sg100_teleop.hand.hand_calibration import UnidirectionalCalibration

        calibration = UnidirectionalCalibration(
            neutral=float(np.deg2rad(neutral_deg)), active=float(np.deg2rad(active_deg))
        )
        adapter.calibration.unidirectional["index_flexion"] = calibration
    conditioner = ClosureSignalConditioner()
    shape = GraspModeController(initial_mode=GraspMode.PINCH)
    shape_free = GraspModeController(initial_mode=GraspMode.PINCH)
    zero = np.zeros(11)
    index_j2, thumb_j2 = shape.index_of["index_j2"], shape.index_of["thumb_j2"]
    series = {key: [] for key in SERIES}
    latch_events, was_latched = [], False
    for frame in range(step - 1, n, step):
        hand = g7_joints_to_hand(position[frame])
        raw = adapter.extract_raw(hand)
        closure_raw = adapter.calibration.normalize(raw).index_flexion
        closure = conditioner.update(closure_raw)
        q = shape.apply(zero, dt_s=1 / TICK_HZ, pinch_closure=closure)
        q_free = shape_free.apply(zero, dt_s=1 / TICK_HZ, pinch_closure=closure_raw)
        if conditioner.latched != was_latched:
            latch_events.append(
                {
                    "tick": len(series["frame"]),
                    "time_s": round(len(series["frame"]) / TICK_HZ, 3),
                    "event": "engage" if conditioner.latched else "release",
                    "closure": round(closure, 4),
                }
            )
            was_latched = conditioner.latched
        series["frame"].append(frame)
        series["bend_deg"].append(float(np.degrees(raw.index_flexion)))
        series["closure_raw"].append(float(closure_raw))
        series["closure"].append(float(closure))
        series["index_j2_deg"].append(float(np.degrees(q[index_j2])))
        series["thumb_j2_deg"].append(float(np.degrees(q[thumb_j2])))
        series["index_j2_free_deg"].append(float(np.degrees(q_free[index_j2])))
        series["thumb_j2_free_deg"].append(float(np.degrees(q_free[thumb_j2])))
        series["latched"].append(bool(conditioner.latched))
    return {
        "series": {key: np.asarray(value) for key, value in series.items()},
        "rate_hz": rate,
        "step": step,
        "latch_events": latch_events,
        "neutral_deg": float(np.degrees(calibration.neutral)),
        "active_deg": float(np.degrees(calibration.active)),
    }


def moving_state(aperture_mm: np.ndarray) -> np.ndarray:
    """-1 hand closing, +1 hand opening, 0 static, from the smoothed aperture alone."""
    smooth = np.convolve(np.pad(aperture_mm, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")
    velocity = np.gradient(smooth, 1 / TICK_HZ)
    span = float(np.percentile(aperture_mm, 95) - np.percentile(aperture_mm, 5))
    threshold = max(3.0, 0.05 * span)
    state = np.zeros(len(aperture_mm), dtype=int)
    state[velocity < -threshold] = -1
    state[velocity > threshold] = 1
    return state


def runs(state: np.ndarray) -> list[tuple[int, int, int]]:
    out, start = [], 0
    for i in range(1, len(state) + 1):
        if i == len(state) or state[i] != state[start]:
            out.append((int(state[start]), start, i))
            start = i
    return out


def analyse(result: dict, aperture_mm: np.ndarray) -> tuple[dict, np.ndarray]:
    s = result["series"]
    state = moving_state(aperture_mm)
    closure = s["closure"]
    segments = runs(state)
    moving = {"closing": [], "opening": []}
    for kind, a, b in segments:
        if b - a < 3 or kind == 0:
            continue
        change = np.diff(closure[a:b])
        against = change[change < -0.01] if kind == -1 else change[change > 0.01]
        moving["closing" if kind == -1 else "opening"].append(
            {
                "t0_s": round(a / TICK_HZ, 2),
                "t1_s": round(b / TICK_HZ, 2),
                "closure_change": round(float(closure[b - 1] - closure[a]), 3),
                "aperture_change_mm": round(float(aperture_mm[b - 1] - aperture_mm[a]), 1),
                "against_motion_ticks": int(len(against)),
                "against_motion_total": round(float(-against.sum() if kind == -1 else against.sum()), 3),
                "max_against_step": round(float(np.abs(against).max()) if len(against) else 0.0, 4),
            }
        )
    low, high = np.percentile(aperture_mm, [10, 90])
    bins = [[] for _ in range(5)]
    for kind, a, b in segments:
        if b - a < 3 or kind == 0:
            continue
        for i in range(a, b):
            if low <= aperture_mm[i] <= high:
                bins[min(4, int((aperture_mm[i] - low) / (high - low) * 5))].append((kind, float(closure[i])))
    hysteresis = []
    for i, items in enumerate(bins):
        closing = [value for kind, value in items if kind == -1]
        opening = [value for kind, value in items if kind == 1]
        if closing and opening:
            hysteresis.append(
                {
                    "aperture_mm": round(float(low + (i + 0.5) / 5 * (high - low)), 1),
                    "closing": round(float(np.mean(closing)), 3),
                    "opening": round(float(np.mean(opening)), 3),
                    "closing_minus_opening": round(float(np.mean(closing) - np.mean(opening)), 3),
                }
            )
    unsaturated = (s["closure_raw"] > 0.02) & (s["closure_raw"] < 0.98)
    raw = s["closure_raw"]
    latch_hold = []
    for event in result["latch_events"]:
        if event["event"] != "release":
            continue
        r = event["tick"]
        start = max(0, r - int(5 * TICK_HZ))
        window = raw[start : r + 1]
        peak = float(window.max())
        p = start + int(np.max(np.nonzero(window >= peak - 0.01)[0]))
        latch_hold.append(
            {
                "released_at_s": round(r / TICK_HZ, 2),
                "human_closure_at_release": round(float(raw[r]), 3),
                "seconds_robot_stayed_closed_after_human_opened": round((r - p) / TICK_HZ, 2),
                "human_closure_drop_before_robot_opens": round(peak - float(raw[r]), 3),
            }
        )
    against = {name: round(sum(seg["against_motion_total"] for seg in segs), 3) for name, segs in moving.items()}
    report = {
        "glove_rate_hz": round(result["rate_hz"], 2),
        "frames_per_tick": result["step"],
        "ticks": int(len(closure)),
        "duration_s": round(len(closure) / TICK_HZ, 2),
        "calibration": {"neutral_deg": round(result["neutral_deg"], 2), "active_deg": round(result["active_deg"], 2)},
        "aperture_mm": {"min": round(float(aperture_mm.min()), 1), "max": round(float(aperture_mm.max()), 1)},
        "direction": {
            "spearman_closure_vs_closing": round(float(spearmanr(closure, -aperture_mm).statistic), 4),
            "spearman_bend_vs_closing": round(float(spearmanr(s["bend_deg"], -aperture_mm).statistic), 4),
            "meaning": "1.0 = closure always rises while the hand closes; negative = inverted",
        },
        "against_motion_total": against,
        "closing_segments": moving["closing"],
        "opening_segments": moving["opening"],
        "static_segments": [
            {
                "t0_s": round(a / TICK_HZ, 2),
                "t1_s": round(b / TICK_HZ, 2),
                "aperture_mean_mm": round(float(aperture_mm[a:b].mean()), 1),
                "closure_mean": round(float(closure[a:b].mean()), 3),
                "closure_peak_to_peak": round(float(closure[a:b].max() - closure[a:b].min()), 4),
                "bend_peak_to_peak_deg": round(float(s["bend_deg"][a:b].max() - s["bend_deg"][a:b].min()), 3),
            }
            for kind, a, b in segments
            if kind == 0 and b - a >= 15
        ],
        "hysteresis": hysteresis,
        "latch_hold_on_opening": latch_hold,
        "ticks_unsaturated": int(unsaturated.sum()),
        "travel": {
            "bend_deg": {
                "min": round(float(s["bend_deg"].min()), 2),
                "median": round(float(np.median(s["bend_deg"])), 2),
                "max": round(float(s["bend_deg"].max()), 2),
            },
            "closure_raw": {
                "min": round(float(s["closure_raw"].min()), 3),
                "p05": round(float(np.percentile(s["closure_raw"], 5)), 3),
                "p95": round(float(np.percentile(s["closure_raw"], 95)), 3),
                "max": round(float(s["closure_raw"].max()), 3),
            },
            # The thumb tip - index tip distance itself, in millimetres: what the aperture closure
            # source is made of. The closure evidence puts it through a run's two endpoints
            # (scripts/biyi_real/g7_dagger.py, closure_evidence_checks), so it is reported unmapped.
            "aperture_mm": {
                "min": round(float(aperture_mm.min()), 2),
                "p05": round(float(np.percentile(aperture_mm, 5)), 2),
                "p95": round(float(np.percentile(aperture_mm, 95)), 2),
                "max": round(float(aperture_mm.max()), 2),
            },
            "fraction_clipped_at_zero": round(float(np.mean(s["closure_raw"] <= 0.0)), 3),
            "fraction_clipped_at_one": round(float(np.mean(s["closure_raw"] >= 1.0)), 3),
            "index_j2_deg": {
                "min": round(float(s["index_j2_deg"].min()), 2),
                "max": round(float(s["index_j2_deg"].max()), 2),
                "full_travel": round(float(np.degrees(PINCH_J2_TRAVEL_RAD)), 2),
            },
            "thumb_j2_deg": {
                "min": round(float(s["thumb_j2_deg"].min()), 2),
                "max": round(float(s["thumb_j2_deg"].max()), 2),
                "full_range": [
                    round(float(np.degrees(PINCH_THUMB_J2_OPEN_RAD)), 2),
                    round(float(np.degrees(PINCH_THUMB_J2_CLOSED_RAD)), 2),
                ],
            },
        },
        "latch_events": result["latch_events"],
        "conditioner": {
            "median_window": 5,
            "latch_engage": 0.85,
            "latch_release": 0.40,
            "deadband": 0.02,
            "rms_raw_vs_conditioned": round(float(np.sqrt(np.mean((closure - s["closure_raw"]) ** 2))), 4),
            "fraction_unchanged": round(float(np.mean(np.isclose(closure, s["closure_raw"], atol=1e-9))), 3),
        },
    }
    return report, state


def render(
    out_dir: Path,
    source: Path,
    result: dict,
    report: dict,
    aperture_mm: np.ndarray,
    state: np.ndarray,
    *,
    synthetic: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    s = result["series"]
    report = dict(report, source=str(source), synthetic=synthetic)
    (out_dir / "mode5_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (out_dir / "mode5_ticks.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tick", "time_s", "segment", "aperture_mm", *SERIES])
        for i in range(len(s["closure"])):
            row = [int(s[key][i]) if s[key].dtype == bool else round(float(s[key][i]), 6) for key in SERIES]
            writer.writerow([i, round(i / TICK_HZ, 4), int(state[i]), round(float(aperture_mm[i]), 3), *row])
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    t = np.arange(len(s["closure"])) / TICK_HZ
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for kind, a, b in runs(state):
        for ax in axes:
            ax.axvspan(a / TICK_HZ, b / TICK_HZ, color={-1: "#fdd", 1: "#dfd", 0: "#eee"}[kind], alpha=0.35, lw=0)
    ax = axes[0]
    ax.plot(t, aperture_mm, color="tab:blue", label="index tip - thumb tip aperture [mm]")
    ax.set_ylabel("aperture [mm]")
    twin = ax.twinx()
    twin.plot(t, s["bend_deg"], color="tab:orange", label="index_flexion bend angle [deg], before calibration")
    twin.axhline(result["neutral_deg"], color="tab:orange", ls=":", label="AVP calibration neutral")
    twin.axhline(result["active_deg"], color="tab:orange", ls="--", label="AVP calibration active")
    twin.set_ylabel("bend [deg]")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = twin.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="upper right", fontsize=8)
    ax = axes[1]
    ax.plot(t, s["closure_raw"], color="tab:gray", lw=1, label="calibrated index_flexion, no conditioner")
    ax.plot(
        t, s["closure"], color="tab:red", lw=2, label="closure after ClosureSignalConditioner (what PINCH receives)"
    )
    ax.fill_between(t, 0, 1, where=s["latched"], color="tab:purple", alpha=0.12, label="latch engaged")
    ax.axhline(0.85, color="tab:purple", ls=":", lw=0.8, label="latch engage 0.85 / release 0.40")
    ax.axhline(0.40, color="tab:purple", ls="--", lw=0.8)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("closure")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[2]
    ax.plot(t, s["index_j2_deg"], color="tab:green", label="index_j2 [deg]")
    ax.plot(t, s["thumb_j2_deg"], color="tab:brown", label="thumb_j2 [deg]")
    ax.plot(t, s["index_j2_free_deg"], color="tab:green", ls=":", lw=1, label="index_j2 without conditioner")
    ax.set_ylabel("canonical command [deg]")
    ax.set_xlabel("control time [s] at 30 Hz (pink = hand closing, green = hand opening)")
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(("SYNTHETIC self-test - " if synthetic else "") + str(source))
    fig.tight_layout()
    fig.savefig(out_dir / "mode5_overview.png", dpi=110)
    plt.close(fig)


def check(
    take: Path,
    out: Path | None = None,
    *,
    synthetic: bool = False,
    neutral_deg: float | None = None,
    active_deg: float | None = None,
) -> dict:
    data = load_replay(take)
    kept = data["position"][data["finite"]]
    if len(kept) < 30:
        raise SystemExit("fewer than 30 frames with finite joint positions")
    stamps = data["relative_us"][data["finite"]] if data["relative_us"] is not None else None
    result = replay(kept, stamps, neutral_deg, active_deg)
    frames = result["series"]["frame"]
    aperture_m = np.linalg.norm(kept[frames, INDEX_TIP] - kept[frames, THUMB_TIP], axis=1)
    aperture_mm = 1000.0 * aperture_m
    report, state = analyse(result, aperture_mm)
    if "index_proximal_joint" in data["angles"]:
        model = np.degrees(data["angles"]["index_proximal_joint"][data["finite"]][frames])
        report["direction"]["spearman_model_index_mcp_vs_closing"] = round(
            float(spearmanr(model, -aperture_mm).statistic), 4
        )
        report["model_index_mcp_deg"] = {"min": round(float(model.min()), 2), "max": round(float(model.max()), 2)}
    report["calibration"]["source"] = (
        "shipped AVP file"
        if neutral_deg is None and active_deg is None
        else "WHAT-IF override, not a saved calibration"
    )
    report["frames"] = {
        "total": int(len(kept)),
        "dropped_non_finite": int((~data["finite"]).sum()),
        "ik_status_nonzero": int((np.nan_to_num(data["ik_status"], nan=0.0) != 0).sum())
        if data["ik_status"] is not None
        else None,
        "missing_samples": int(np.nansum(data["missing_before"])) if data["missing_before"] is not None else None,
        "quality_columns": data["quality_columns"],
    }
    out = out or take.parent / "mode5_check"
    render(out, take, result, report, aperture_mm, state, synthetic=synthetic)
    report = dict(report, source=str(take), synthetic=synthetic, output=str(out))
    report["poses"] = poses(result, aperture_mm, state)
    (out / "mode5_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def poses(result: dict, aperture_mm: np.ndarray, state: np.ndarray) -> dict:
    """Closure and commands at the poses that matter for Mode 5, over the pinch cycles."""
    s = result["series"]
    still = state == 0

    def block(mask, label):
        if not mask.any():
            return {"label": label, "ticks": 0}
        return {
            "label": label,
            "ticks": int(mask.sum()),
            "closure_raw": round(float(np.median(s["closure_raw"][mask])), 3),
            "closure": round(float(np.median(s["closure"][mask])), 3),
            "index_j2_deg": round(float(np.median(s["index_j2_deg"][mask])), 1),
            "thumb_j2_deg": round(float(np.median(s["thumb_j2_deg"][mask])), 1),
        }

    return {
        "open_hand": block(still & (aperture_mm > 100), "hand open, still"),
        "pinch_held_tight": block(still & (aperture_mm < 12), "pinch held tight, still"),
        "pinch_approach": block(~still & (aperture_mm < 40), "pinch approach or release"),
        "latch_engaged_ticks": int(s["latched"].sum()),
    }


# ---------------------------------------------------------------- self-test
def synthetic_replay(path: Path) -> None:
    """A parametric thumb-index pinch in G7 right-hand wrist axes. NOT a real recording."""
    from sg100_teleop.tests.test_avp_feature_extractor import build_straight_hand
    from sg100_teleop.tracking.avp_hand_adapter import AVP_JOINT_INDEX

    g7_indices = [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]
    base = build_straight_hand()[:, :3, 3]
    joint = AVP_JOINT_INDEX

    def pose(theta_deg, opposition):
        axis = base[joint["indexKnuckle"]] - base[joint["littleKnuckle"]]
        axis /= np.linalg.norm(axis)
        theta = np.deg2rad(theta_deg)

        def rot(vec, angle):
            return (
                vec * np.cos(angle)
                + np.cross(axis, vec) * np.sin(angle)
                + axis * np.dot(axis, vec) * (1 - np.cos(angle))
            )

        mcp = base[joint["indexKnuckle"]]
        pip = mcp + rot(base[joint["indexIntermediateBase"]] - mcp, theta)
        dip = pip + rot(base[joint["indexIntermediateTip"]] - base[joint["indexIntermediateBase"]], 1.5 * theta)
        tip = dip + rot(base[joint["indexTip"]] - base[joint["indexIntermediateTip"]], 2.0 * theta)
        points = base.copy()
        points[joint["indexIntermediateBase"]], points[joint["indexIntermediateTip"]], points[joint["indexTip"]] = (
            pip,
            dip,
            tip,
        )
        root = base[joint["thumbKnuckle"]]
        for name, frac in (("thumbIntermediateBase", 0.33), ("thumbIntermediateTip", 0.66), ("thumbTip", 1.0)):
            straight = root + frac * (base[joint[name]] - root)
            opposed = root + frac * 0.9 * (tip - root)
            points[joint[name]] = (1 - opposition) * straight + opposition * opposed
        return points[g7_indices] @ np.diag([-1.0, -1.0, 1.0])  # right-hand G7: left, back, up

    rate, cycles, per_cycle = 120, 3, int(120 * 7.5)
    header = [
        "hand",
        "tx_sn",
        "device_counter",
        "sample_index",
        "device_time_us",
        "relative_us",
        "missing_before",
        "ik_status",
    ]
    header += [f"{finger}_{name}_joint_rad" for finger, names in ANGLE_JOINTS.items() for name in names]
    header += [f"joint{k}_{axis}" for k in range(21) for axis in "xyz"]
    header += ["thumb_conf", "index_conf"]
    angle_index = [f"{finger}_{name}_joint_rad" for finger, names in ANGLE_JOINTS.items() for name in names].index(
        "index_proximal_joint_rad"
    )
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for frame in range(cycles * per_cycle):
            t = (frame % per_cycle) / rate
            if t < 1.0:
                progress = 0.0
            elif t < 3.5:
                progress = (t - 1.0) / 2.5
            elif t < 5.0:
                progress = 1.0
            else:
                progress = 1.0 - (t - 5.0) / 2.5
            eased = float(np.clip(progress, 0.0, 1.0))
            eased = eased * eased * (3 - 2 * eased)
            theta = 5.0 + 90.0 * eased
            angles = [0.0] * (len(header) - 8 - 63 - 2)
            angles[angle_index] = round(float(np.deg2rad(theta)), 6)
            writer.writerow(
                ["right", "SYNTHETIC", frame % 65536, frame, frame * 8333, frame * 8333, 0, 0]
                + angles
                + [round(float(value), 6) for value in pose(theta, eased).ravel()]
                + [1.0, 1.0]
            )


def selftest(root: Path | None = None) -> dict:
    """The tool over a synthetic recording of its own making -- refused as evidence: synthetic. The files
    go to a fresh temporary directory unless ``root`` names one."""
    root = Path(root) if root is not None else Path(tempfile.mkdtemp(prefix="g7_mode5_selftest_"))
    root.mkdir(parents=True, exist_ok=True)
    take = root / "SYNTHETIC_replay.csv"
    synthetic_replay(take)
    report = check(take, synthetic=True)
    assert len(report["closing_segments"]) == len(report["opening_segments"]) == 3, report["closing_segments"]
    # The synthetic bend spans 5..95 deg, so the 15..66 deg calibration clips
    # both ends: tied closure values lower the rank correlation on purpose.
    assert report["direction"]["spearman_bend_vs_closing"] > 0.99, report["direction"]
    assert report["direction"]["spearman_closure_vs_closing"] > 0.85, report["direction"]
    assert report["travel"]["fraction_clipped_at_zero"] > 0.05, report["travel"]
    assert report["travel"]["fraction_clipped_at_one"] > 0.05, report["travel"]
    assert abs(report["travel"]["bend_deg"]["max"] - 95.0) < 0.2, report["travel"]["bend_deg"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("take", nargs="?", type=Path, help="session folder containing replay.csv, or the CSV itself")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--neutral-deg", type=float, help="what-if index_flexion neutral endpoint")
    parser.add_argument("--active-deg", type=float, help="what-if index_flexion active endpoint")
    args = parser.parse_args()
    if (args.neutral_deg is None) != (args.active_deg is None):
        parser.error("pass both --neutral-deg and --active-deg")
    report = (
        selftest()
        if args.selftest
        else check(
            args.take / "replay.csv" if args.take.is_dir() else args.take,
            args.out,
            neutral_deg=args.neutral_deg,
            active_deg=args.active_deg,
        )
    )
    travel = report["travel"]
    print(f"source: {report['source']}")
    print(f"synthetic self-test: {report['synthetic']}   output: {report['output']}")
    print(
        f"frames: {report['frames']['total']} kept, {report['frames']['dropped_non_finite']} without a pose; "
        f"{report['ticks']} control ticks at {TICK_HZ:.0f} Hz = {report['duration_s']} s; glove {report['glove_rate_hz']} Hz"
    )
    print(
        f"index_flexion endpoints ({report['calibration']['source']}): neutral {report['calibration']['neutral_deg']} deg, active {report['calibration']['active_deg']} deg"
    )
    for block in report["poses"].values():
        if isinstance(block, dict) and block.get("ticks"):
            print(
                f"   {block['label']:28s} ticks {block['ticks']:4d}  closure {block['closure_raw']:.3f} -> {block['closure']:.3f}  index_j2 {block['index_j2_deg']:5.1f} deg  thumb_j2 {block['thumb_j2_deg']:7.1f} deg"
            )
    print(
        f"   latch engaged on {report['poses']['latch_engaged_ticks']} of {report['ticks']} ticks; latch events {len(report['latch_events'])}"
    )
    bend, raw = travel["bend_deg"], travel["closure_raw"]
    print(f"bend angle [deg]: min {bend['min']}  median {bend['median']}  max {bend['max']}")
    print(
        f"closure without conditioner: min {raw['min']}  p05 {raw['p05']}  p95 {raw['p95']}  max {raw['max']}"
        f"   clipped at 0: {travel['fraction_clipped_at_zero']:.1%}   clipped at 1: {travel['fraction_clipped_at_one']:.1%}"
    )
    print(f"direction: {report['direction']}")
    print(f"against-motion total (closure units): {report['against_motion_total']}")
    for name in ("closing_segments", "opening_segments"):
        print(f"{name}:")
        for seg in report[name]:
            print(
                f"   {seg['t0_s']:6.2f}-{seg['t1_s']:6.2f} s  aperture {seg['aperture_change_mm']:+6.1f} mm  closure {seg['closure_change']:+.3f}"
                f"  against-motion ticks {seg['against_motion_ticks']}  total {seg['against_motion_total']:.3f}"
            )
    print("static segments (>= 0.5 s):")
    for seg in report["static_segments"]:
        print(
            f"   {seg['t0_s']:6.2f}-{seg['t1_s']:6.2f} s  aperture {seg['aperture_mean_mm']:5.1f} mm  closure mean {seg['closure_mean']:.3f}"
            f"  closure p2p {seg['closure_peak_to_peak']:.4f}  bend p2p {seg['bend_peak_to_peak_deg']:.3f} deg"
        )
    print("hysteresis (closure on closing minus on opening, at equal aperture):")
    for row in report["hysteresis"]:
        print(
            f"   {row['aperture_mm']:5.1f} mm  closing {row['closing']:.3f}  opening {row['opening']:.3f}  gap {row['closing_minus_opening']:+.3f}"
        )
    index, thumb = travel["index_j2_deg"], travel["thumb_j2_deg"]
    print("latch hold on opening (human opens first, the robot follows only after release):")
    for row in report["latch_hold_on_opening"]:
        print(
            f"   released at {row['released_at_s']:6.2f} s: human closure {row['human_closure_at_release']:.3f}; "
            f"the robot stayed closed {row['seconds_robot_stayed_closed_after_human_opened']:.2f} s "
            f"while the human dropped {row['human_closure_drop_before_robot_opens']:.3f}"
        )
    print(
        f"travel: index_j2 {index['min']}..{index['max']} deg of {index['full_travel']}; "
        f"thumb_j2 {thumb['min']}..{thumb['max']} deg of {thumb['full_range']}"
    )
    print(
        f"latch events: {len(report['latch_events'])}; conditioner leaves {report['conditioner']['fraction_unchanged']:.1%} of ticks unchanged, "
        f"rms difference {report['conditioner']['rms_raw_vs_conditioned']}"
    )


if __name__ == "__main__":
    main()
