"""Stage-1 exposure and artifact metrics; no model or optimizer changes."""

import json
from pathlib import Path


def train_frame_count(root, selected=None):
    root = Path(root)
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    indices = list(range(len(episodes))) if selected is None else list(selected)
    if not indices or len(indices) != len(set(indices)) or any(i < 0 or i >= len(episodes) for i in indices):
        raise ValueError("Invalid train episode selection")
    frames = sum(episodes[i]["length"] for i in indices)
    if frames <= 0:
        raise ValueError("Training requires positive frame count")
    return frames


def exposure_metrics(completed_steps, batch_size, frames, dagger_frames=0, dagger_repeat=1):
    """Base exposures so far, as the dataset sizes imply them. DAgger windows share every pass with the
    base windows, so only the base share of the samples seen counts towards an epoch of the base
    demonstrations. ``theoretical/exposure_online_takeover`` is the share of windows a pass holds by
    dataset size; what a logging interval actually sampled is counted by ``mean_source_weights`` and
    logged as ``interval/exposure_online_takeover``: the two are not the same measure."""
    if completed_steps < 0 or batch_size <= 0 or frames <= 0:
        raise ValueError("Invalid training exposure")
    if dagger_frames < 0 or type(dagger_repeat) is not int or dagger_repeat < 1:
        raise ValueError("Invalid training exposure")
    samples = completed_steps * batch_size
    base_share = frames / (frames + dagger_frames * dagger_repeat)
    return {
        "global_step": completed_steps,
        "samples_seen": samples,
        "equivalent_epochs": samples * base_share / frames,
        "theoretical/exposure_online_takeover": 1 - base_share,
    }


SOURCES = ("clean_demo", "online_takeover")


def source_weights(terms):
    """What one batch held, by source. Every labelled element weighs one, so a source's share of the
    objective is its share of the labelled elements (``weight/...``): nothing is re-weighted, and a
    clean row carries 32 elements a step against the few a correction labels.

    Three measures that are easy to confuse are kept apart by name:

    * ``weight/online_takeover`` -- this batch's share of labelled elements that were takeover elements;
    * ``loss/<source>`` -- the mean loss over that source's own labelled elements in this batch;
    * ``contribution/<source>`` -- what that source added to this batch's loss; the two add up to it.

    ``windows/...`` and ``timesteps/...`` count what was actually in the batch; a takeover window's
    steps clamped at its episode's end carry no label and are ``timesteps/online_takeover_padding``.
    """
    clean, takeover = int(terms.get("clean_demo_elements", 0)), int(terms.get("online_takeover_elements", 0))
    if clean < 0 or takeover < 0 or clean + takeover <= 0:
        raise ValueError("Invalid source weights")
    out = {
        "elements/clean_demo": clean,
        "elements/online_takeover": takeover,
        "weight/online_takeover": takeover / (clean + takeover),
    }
    for name in SOURCES:
        loss = terms.get(f"{name}_loss")
        if loss is not None:
            out[f"loss/{name}"] = float(loss)
        for measure in ("windows", "timesteps", "contribution"):
            if (value := terms.get(f"{name}_{measure}")) is not None:
                out[f"{measure}/{name}"] = value
    steps, padding = terms.get("online_takeover_timesteps", 0), terms.get("online_takeover_padding_steps")
    if padding is not None:
        out["timesteps/online_takeover_padding"] = padding
        if steps + padding:
            out["ratio/online_takeover_padding"] = padding / (steps + padding)
    return out


def _total(rows, key):
    return sum(row[key] for row in rows if key in row)


def mean_source_weights(infos):
    """The source measures of a logging interval, each under the name of how it was taken.

    * ``weight/online_takeover`` -- the arithmetic mean of the batches' element shares (as before);
    * ``interval/ratio_online_takeover_elements`` -- the takeover share of all labelled elements in the
      interval: the same thing counted once over the interval, which differs when batches vary;
    * ``loss/<source>`` -- the arithmetic mean of the batches' own source means, over the batches that
      held that source; ``interval/loss_<source>`` -- the mean over all of the source's elements in the
      interval, each element weighing one;
    * ``interval/contribution_<source>`` -- the source's part of the interval's loss, the batches' losses
      each weighing its own elements: the measure of ``contribution/<source>`` taken once over the interval
      instead of averaged over the batches. The two parts add up to that loss, as they do in a batch; the
      source's share of it is the part over their sum.
    * ``interval/exposure_online_takeover`` -- the share of windows actually sampled in the interval
      that were takeover windows, against ``theoretical/exposure_online_takeover``, which dataset sizes
      imply; ``interval/windows_<source>`` are those counts.
    """
    rows = [info for info in infos if "weight/online_takeover" in info]
    if not rows:
        return {}
    out = {
        "weight/online_takeover": sum(row["weight/online_takeover"] for row in rows) / len(rows),
        **{f"elements/{name}": _total(rows, f"elements/{name}") for name in SOURCES},
    }
    clean, takeover = out["elements/clean_demo"], out["elements/online_takeover"]
    out["interval/ratio_online_takeover_elements"] = takeover / (clean + takeover)
    for key in ("loss/clean_demo", "loss/online_takeover"):
        values = [row[key] for row in rows if key in row]
        if values:
            out[key] = sum(values) / len(values)
        name = key.split("/")[1]
        # The source's loss mass: its mean over its own elements, times how many they were in that batch.
        mass = [row[key] * row[f"elements/{name}"] for row in rows if key in row and row.get(f"elements/{name}")]
        if mass:
            out[f"interval/loss_{name}"] = sum(mass) / _total(rows, f"elements/{name}")
            out[f"interval/contribution_{name}"] = sum(mass) / (clean + takeover)
    windows = {name: _total(rows, f"windows/{name}") for name in SOURCES}
    if sum(windows.values()):
        # counted, a source that was not sampled included: 0, not a key gone missing
        out.update({f"interval/windows_{name}": count for name, count in windows.items()})
        out["interval/exposure_online_takeover"] = windows["online_takeover"] / sum(windows.values())
    steps, padding = _total(rows, "timesteps/online_takeover"), _total(rows, "timesteps/online_takeover_padding")
    if steps + padding:
        out["interval/timesteps_online_takeover_padding"] = padding
        out["interval/ratio_online_takeover_padding"] = padding / (steps + padding)
    return out


def append_metrics(path, payload):
    # Refuse NaN/Inf before touching the receipt, preserving parseable history.
    text = json.dumps(payload, sort_keys=True, allow_nan=False)
    with Path(path).open("a") as stream:
        stream.write(text + "\n")


def checkpoint_metrics(path, *, backup_verified):
    path = Path(path)
    return {
        "checkpoint_step": int(path.name),
        "checkpoint/model_bytes": (path / "model.safetensors").stat().st_size,
        "checkpoint/optimizer_bytes": (path / "optimizer.pt").stat().st_size,
        "checkpoint/total_bytes": sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
        "checkpoint/save_complete": 1,
        "checkpoint/backup_verified": int(backup_verified),
    }
