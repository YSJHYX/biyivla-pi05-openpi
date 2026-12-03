"""Train-only, reversible bound calibration for Biyi's physical 17D radians."""

import dataclasses
import json
import os
from pathlib import Path

import numpy as np

from openpi.shared import normalization_assets as assets
from openpi.shared import normalize


def settings(config=None):
    config = {} if config is None else dict(config)
    if set(config) - {"min_span", "max_raw_normalized_abs"}:
        raise ValueError("Unknown calibration configuration")
    cap = config.get("max_raw_normalized_abs", 3.0)
    if isinstance(cap, bool) or not isinstance(cap, int | float) or not np.isfinite(cap) or cap < 1:
        raise ValueError("max_raw_normalized_abs must be finite and >= 1")
    floor = config.get("min_span", 0.2)
    if isinstance(floor, dict) and set(floor) != {"state", "actions"}:
        raise ValueError("min_span keys must be state and actions")
    floors = {}
    for key in ("state", "actions"):
        value = floor[key] if isinstance(floor, dict) else floor
        if (
            isinstance(value, bool)
            or np.asarray(value).dtype.kind == "b"
            or (isinstance(value, list | tuple) and any(isinstance(v, bool) for v in value))
        ):
            raise ValueError("min_span must be positive radians")
        array = np.asarray(value, dtype=np.float64)
        if array.shape == ():
            array = np.full(17, array.item())
        if array.shape != (17,) or not np.isfinite(array).all() or np.any(array <= 0):
            raise ValueError("min_span must be finite positive scalar or 17D")
        floors[key] = array.tolist()
    return {"min_span": floors, "max_raw_normalized_abs": float(cap)}


def requested(config_path=None, *, enabled=False):
    policy = os.environ.get("BIYI_NORM_CALIBRATION")
    if policy and policy != assets.POLICY:
        raise ValueError("Unknown BIYI_NORM_CALIBRATION")
    path = config_path or os.environ.get("BIYI_NORM_CALIBRATION_CONFIG")
    if not (enabled or policy or path):
        return None
    return settings(json.loads(Path(path).read_text()) if path else None)


class Extrema:
    def __init__(self):
        self.low, self.high, self.counts = {}, {}, {}

    def update(self, key, batch):
        values = np.asarray(batch, dtype=np.float64)
        if key not in ("state", "actions") or values.ndim < 1 or values.shape[-1] != 17:
            raise ValueError("Expected physical state/actions [...,17]")
        values = values.reshape(-1, 17)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Empty/nonfinite physical vectors")
        low, high = values.min(axis=0), values.max(axis=0)
        self.low[key] = np.minimum(self.low.get(key, low), low)
        self.high[key] = np.maximum(self.high.get(key, high), high)
        self.counts[key] = self.counts.get(key, 0) + len(values)


def calibrate(raw, extrema, config=None):
    config = settings(config)
    if set(raw) != {"state", "actions"} or set(extrema.low) != set(raw):
        raise ValueError("Separate state/actions stats and extrema are required")
    result, dimensions = {}, {}
    for key, stat in raw.items():
        fields = [np.asarray(getattr(stat, f), dtype=np.float64) for f in ("mean", "std", "q01", "q99")]
        if any(x.shape != (17,) or not np.isfinite(x).all() for x in fields) or np.any(fields[1] < 0):
            raise ValueError("Expected finite physical 17D moments and quantiles")
        qlo, qhi = fields[2:]
        if np.any(qhi < qlo):
            raise ValueError("Reversed quantiles")
        low, high = extrema.low[key], extrema.high[key]
        before = np.maximum(
            np.abs(2 * (low - qlo) / (qhi - qlo + 1e-6) - 1), np.abs(2 * (high - qlo) / (qhi - qlo + 1e-6) - 1)
        )
        floor = np.asarray(config["min_span"][key])
        trigger = (qhi - qlo < floor) | (before > config["max_raw_normalized_abs"])
        lo, hi = np.minimum(qlo, low), np.maximum(qhi, high)
        center, span = (lo + hi) / 2, np.maximum(hi - lo, floor)
        effective_lo = np.where(trigger, center - span / 2, qlo)
        effective_hi = np.where(trigger, center + span / 2, qhi)
        if not np.isfinite(effective_lo).all() or not np.isfinite(effective_hi).all():
            raise ValueError("Calibration arithmetic overflow")
        result[key] = dataclasses.replace(stat, q01=effective_lo, q99=effective_hi)
        after = np.maximum(
            np.abs(2 * (low - effective_lo) / (effective_hi - effective_lo + 1e-6) - 1),
            np.abs(2 * (high - effective_lo) / (effective_hi - effective_lo + 1e-6) - 1),
        )
        if np.any(after > config["max_raw_normalized_abs"] + 1e-9):
            raise ValueError("Calibration failed to bound valid train vectors")
        dimensions[key] = [
            {
                "dim": i,
                "raw_min": float(low[i]),
                "raw_max": float(high[i]),
                "original_q01": float(qlo[i]),
                "original_q99": float(qhi[i]),
                "calibrated": bool(trigger[i]),
                "reasons": (["span_below_floor"] if qhi[i] - qlo[i] < floor[i] else [])
                + (["valid_train_amplitude"] if before[i] > config["max_raw_normalized_abs"] else []),
                "effective_lo": float(effective_lo[i]),
                "effective_hi": float(effective_hi[i]),
                "effective_span": float(effective_hi[i] - effective_lo[i]),
                "max_abs_before": float(before[i]),
                "max_abs_after": float(after[i]),
            }
            for i in range(17)
        ]
    return result, dimensions, config


def write(directory, raw, extrema, config, source):
    """Create a new asset directory; audit hash refers to payload, avoiding cycles."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Stats destination already exists; never overwrite")
    effective, dimensions, config = calibrate(raw, extrema, config)
    source = {**source, "state_count": extrema.counts["state"], "action_count": extrema.counts["actions"]}
    if not source.get("source_commit"):
        raise ValueError("Calibration requires source code identity")
    horizon = source.get("action_horizon")
    if type(horizon) is not int or horizon != 50 or extrema.counts["actions"] != extrema.counts["state"] * horizon:
        raise ValueError("Calibration counts must cover complete physical frames and 50-step actions")
    directory.mkdir(parents=True)
    (directory / "raw_norm_stats.json").write_text(normalize.serialize_json(raw))
    (directory / "numeric_stats_source.json").write_text(json.dumps(source, indent=2, allow_nan=False) + "\n")
    payload = json.loads(normalize.serialize_json(effective))
    report = {
        "schema_version": 1,
        "policy": assets.POLICY,
        "units": "rad",
        "physical_dim": 17,
        "config": config,
        "dimensions": dimensions,
        "source_commit": source["source_commit"],
        "source": source,
        "raw_norm_stats_sha256": assets.digest(directory / assets.SIDECARS[0]),
        "source_sha256": assets.digest(directory / assets.SIDECARS[2]),
        "effective_payload_sha256": assets.payload_digest(payload["norm_stats"]),
        "bounds_semantics": "Effective affine bounds; original empirical quantiles are in raw_norm_stats.json",
    }
    (directory / assets.SIDECARS[1]).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    payload[assets.MARKER] = {
        "policy": assets.POLICY,
        "files": {name: assets.digest(directory / name) for name in assets.SIDECARS},
    }
    (directory / "norm_stats.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    assets.validate(directory, expected_policy=assets.POLICY)
    return payload[assets.MARKER]
