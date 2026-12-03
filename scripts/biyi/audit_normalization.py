"""Read-only full-trajectory train/validation audit using frozen calibrated assets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openpi import transforms
from openpi.shared import normalization_assets as assets
from openpi.shared import normalize


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_lock(root):
    lock = assets.read(root / "dataset_lock.json")
    for name, item in lock["files"].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != item["bytes"] or file_digest(path) != item["sha256"]:
            raise ValueError(f"Frozen data changed: {path}")
    return {
        "lock_sha256": file_digest(root / "dataset_lock.json"),
        "files_verified": len(lock["files"]),
        "revision": lock["revision"],
    }


def scan(root, stats, cap, *, train):
    info = assets.read(root / "meta/info.json")
    episodes = [json.loads(s) for s in (root / "meta/episodes.jsonl").read_text().splitlines()]
    if len(episodes) != info["total_episodes"]:
        raise ValueError("Episode count mismatch")
    result = {
        "episodes": len(episodes),
        "frames": 0,
        "max_float32_roundtrip_error": 0.0,
        "columns": {
            k: {
                "max_abs_normalized": [0.0] * 17,
                "outside_cap_count": [0] * 17,
                "outside_unit_count": [0] * 17,
                "peak_location": [None] * 17,
            }
            for k in ("state", "actions")
        },
    }
    energy = np.zeros(17)
    bins = np.linspace(-1, 1, 257)[:-1]
    state_buckets = {"underflow_minus1": np.zeros(17, dtype=np.int64), "top_bin255": np.zeros(17, dtype=np.int64)}
    for ep, row in enumerate(episodes):
        if row["episode_index"] != ep or row["length"] <= 0:
            raise ValueError("Invalid episode order or length")
        path = root / info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)
        table = pq.read_table(path)
        n = table.num_rows
        if (
            n != row["length"]
            or table["index"].to_pylist() != list(range(result["frames"], result["frames"] + n))
            or table["episode_index"].unique().to_pylist() != [ep]
            or table["frame_index"].to_pylist() != list(range(n))
        ):
            raise ValueError("Frame indexing changed")
        raw = {
            key: np.asarray(table[col].to_pylist(), dtype=np.float32)
            for key, col in [("state", "observation.state"), ("actions", "action")]
        }
        if any(v.shape != (n, 17) or not np.isfinite(v).all() for v in raw.values()):
            raise ValueError("Invalid physical vectors")
        normalized = transforms.Normalize(stats, use_quantiles=True)(raw)
        model_precision = {k: v.astype(np.float32) for k, v in normalized.items()}
        restored = transforms.Unnormalize(stats, use_quantiles=True)(model_precision)
        for key, values in normalized.items():
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite normalized vectors")
            error = float(np.abs(restored[key] - raw[key]).max())
            result["max_float32_roundtrip_error"] = max(result["max_float32_roundtrip_error"], error)
            col = result["columns"][key]
            maxima = np.abs(values).max(axis=0)
            old = np.asarray(col["max_abs_normalized"])
            for dim in np.flatnonzero(maxima > old):
                frame = int(np.argmax(np.abs(values[:, dim])))
                col["peak_location"][dim] = {"episode": ep, "frame": frame, "raw_value": float(raw[key][frame, dim])}
            col["max_abs_normalized"] = np.maximum(maxima, old).tolist()
            col["outside_cap_count"] = (
                np.asarray(col["outside_cap_count"]) + (np.abs(values) > cap + 1e-7).sum(0)
            ).tolist()
            col["outside_unit_count"] = (
                np.asarray(col["outside_unit_count"]) + (np.abs(values) > 1 + 1e-7).sum(0)
            ).tolist()
        discrete = np.digitize(normalized["state"], bins=bins) - 1
        state_buckets["underflow_minus1"] += (discrete == -1).sum(0)
        state_buckets["top_bin255"] += (discrete == 255).sum(0)
        w = np.minimum(np.arange(n) + 1, 50)
        w[-1] = sum(50 - (n - 1 - i) for i in range(max(0, n - 50), n))
        if int(w.sum()) != n * 50:
            raise ValueError("Action horizon coverage changed")
        energy += (normalized["actions"] ** 2 * w[:, None]).sum(0)
        result["frames"] += n
    if result["frames"] != info["total_frames"] or result["max_float32_roundtrip_error"] > 1e-6:
        raise ValueError("Frame count or float32 inverse-transform check failed")
    for col in result["columns"].values():
        col["outside_cap_fraction"] = (np.asarray(col["outside_cap_count"]) / result["frames"]).tolist()
        if train and any(col["outside_cap_count"]):
            raise ValueError("Valid train targets exceed calibrated cap without clipping")
    result["state_buckets"] = {k: v.tolist() for k, v in state_buckets.items()}
    result["state_bucket_note"] = "255 includes the valid top bin; -1 is underflow. Tokenizer is unchanged."
    result["reference_expected_flow_target_energy_per_dim"] = (1 + energy / (result["frames"] * 50)).tolist()
    result["energy_note"] = "Analytic E[(noise-normalized_action)^2], not a model forward loss or measured gradient."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    marker = assets.validate(args.assets, expected_policy=assets.POLICY)
    stats = normalize.load(args.assets)
    report = assets.read(args.assets / "normalization_calibration.json")
    locks = {name: check_lock(path) for name, path in [("train", args.train), ("val", args.val)]}
    result = {
        "normalization_sha256": assets.digest(args.assets / "norm_stats.json"),
        "calibration": marker,
        "before_locks": locks,
        "training_started": False,
        "gpu_smoke": {
            "executed": False,
            "note": "Separate actual model GPU smoke required when hardware is available.",
        },
    }
    for name, path in [("train", args.train), ("val", args.val)]:
        result[name] = scan(path, stats, report["config"]["max_raw_normalized_abs"], train=name == "train")
        print("FULL_SPLIT_AUDIT", name, result[name]["episodes"], result[name]["frames"], flush=True)
    result["after_locks"] = {name: check_lock(path) for name, path in [("train", args.train), ("val", args.val)]}
    if result["after_locks"] != locks:
        raise ValueError("Frozen dataset identity changed during audit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("AUDIT_COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    main()
