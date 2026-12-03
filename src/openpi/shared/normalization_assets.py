"""Integrity and transport of opt-in calibrated normalization assets (stdlib only)."""

import hashlib
import json
import math
from pathlib import Path
import shutil

POLICY = "biyi_fulltraj_v1"
MARKER = "normalization_calibration"
SIDECARS = ("raw_norm_stats.json", "normalization_calibration.json", "numeric_stats_source.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload_digest(stats):
    return hashlib.sha256(
        json.dumps(stats, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate(directory, *, expected_policy=None):
    directory = Path(directory)
    data = read(directory / "norm_stats.json")
    marker = data.get(MARKER)
    if marker is None:
        if expected_policy or any((directory / name).exists() for name in SIDECARS[:2]):
            raise ValueError("Calibrated normalization marker is missing")
        return None
    if marker.get("policy") != POLICY or (expected_policy and expected_policy != POLICY):
        raise ValueError("Unsupported normalization calibration policy")
    if set(marker.get("files", {})) != set(SIDECARS):
        raise ValueError("Incomplete calibration asset inventory")
    for name, sha in marker["files"].items():
        path = directory / name
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"Calibration asset missing or changed: {name}")
    report = read(directory / SIDECARS[1])
    raw = read(directory / SIDECARS[0])["norm_stats"]
    source = read(directory / SIDECARS[2])
    if (
        source.get("action_horizon") != 50
        or type(source.get("state_count")) is not int
        or source["state_count"] <= 0
        or source.get("action_count") != source["state_count"] * 50
    ):
        raise ValueError("Invalid full-trajectory calibration sample counts")
    if (
        report.get("policy") != POLICY
        or report.get("schema_version") != 1
        or report.get("effective_payload_sha256") != payload_digest(data["norm_stats"])
        or report.get("raw_norm_stats_sha256") != marker["files"][SIDECARS[0]]
        or report.get("source_sha256") != marker["files"][SIDECARS[2]]
        or report.get("source_commit") != source.get("source_commit")
    ):
        raise ValueError("Calibration provenance or normalization payload mismatch")
    cap = report["config"]["max_raw_normalized_abs"]
    if isinstance(cap, bool) or not isinstance(cap, int | float) or not math.isfinite(cap) or cap < 1:
        raise ValueError("Invalid calibration amplitude threshold")
    if set(raw) != {"state", "actions"} or set(report["dimensions"]) != set(raw):
        raise ValueError("Calibration requires separate state/actions")
    for key in raw:
        effective = data["norm_stats"][key]
        if any(len(effective[f]) != 17 or len(raw[key][f]) != 17 for f in ("mean", "std", "q01", "q99")):
            raise ValueError("Calibration requires physical 17D stats")
        if effective["mean"] != raw[key]["mean"] or effective["std"] != raw[key]["std"]:
            raise ValueError("Calibration must preserve measured moments")
        if any(not math.isfinite(v) for f in ("mean", "std") for v in raw[key][f]) or any(
            v < 0 for v in raw[key]["std"]
        ):
            raise ValueError("Invalid calibration moments")
        rows = report["dimensions"][key]
        floors = report["config"]["min_span"][key]
        if len(rows) != 17 or len(floors) != 17:
            raise ValueError("Invalid calibration dimension inventory")
        for i, row in enumerate(rows):
            qlo, qhi = raw[key]["q01"][i], raw[key]["q99"][i]
            low, high, floor = row["raw_min"], row["raw_max"], floors[i]
            vals = (qlo, qhi, low, high, floor, effective["q01"][i], effective["q99"][i])
            if any(isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in vals):
                raise ValueError("Nonfinite calibration bounds")
            if qhi < qlo or high < low or floor <= 0:
                raise ValueError("Invalid calibration bounds or floor")
            before = max(abs(2 * (v - qlo) / (qhi - qlo + 1e-6) - 1) for v in (low, high))
            triggered = qhi - qlo < floor or before > cap
            lo, hi = qlo, qhi
            if triggered:
                lo, hi = min(lo, low), max(hi, high)
                center, span = (lo + hi) / 2, max(hi - lo, floor)
                lo, hi = center - span / 2, center + span / 2
            if (
                row["dim"] != i
                or row["calibrated"] != triggered
                or effective["q01"][i] != lo
                or effective["q99"][i] != hi
            ):
                raise ValueError("Effective bounds do not match the declared calibration rule")
    return marker


def files(directory, *, expected_policy=None):
    return list(SIDECARS) if validate(directory, expected_policy=expected_policy) else []


def copy(source, destination, *, expected_policy=None):
    """Copy exactly the audited bytes, refusing conflicts; never glob an asset tree."""
    source, destination = Path(source), Path(destination)
    if (
        not (source / "norm_stats.json").exists()
        and not expected_policy
        and not any((source / name).exists() for name in SIDECARS[:2])
    ):
        return
    names = files(source, expected_policy=expected_policy)
    if not names:
        return
    if (destination / "norm_stats.json").exists() and read(destination / "norm_stats.json")["norm_stats"] != read(
        source / "norm_stats.json"
    )["norm_stats"]:
        raise ValueError("Checkpoint normalization differs from calibrated source")
    destination.mkdir(parents=True, exist_ok=True)
    for name in [*names, "norm_stats.json"]:
        target = destination / name
        if target.exists() and name != "norm_stats.json" and digest(target) != digest(source / name):
            raise ValueError(f"Existing calibration asset conflicts: {name}")
        shutil.copyfile(source / name, target)
    validate(destination, expected_policy=expected_policy)


def signature(directory, expected=None):
    marker = validate(directory)
    if expected is not None and marker != expected:
        raise ValueError("Run/checkpoint calibration identity differs")
    return marker


def check_resume(checkpoint_assets, current_assets, *, expected_policy=None):
    """Prevent direct trainer resumes from changing calibrated coordinates."""
    checkpoint_assets, current_assets = Path(checkpoint_assets), Path(current_assets)
    current = validate(current_assets, expected_policy=expected_policy)
    previous = validate(checkpoint_assets) if (checkpoint_assets / "norm_stats.json").exists() else None
    if (current or previous) and (
        current != previous
        or digest(current_assets / "norm_stats.json") != digest(checkpoint_assets / "norm_stats.json")
    ):
        raise ValueError("Resume cannot change calibrated normalization; use a new experiment")
