"""Explicit CPU acceptance data path. No production dataset enables it by default."""

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import torch


@dataclass(frozen=True)
class OfflineMaskAcceptance:
    artifact: Path
    data_engineering_root: Path
    enabled: bool = False


class VerifiedTakeoverDataset:
    def __init__(self, config, horizon, acceptance):
        if not isinstance(acceptance, OfflineMaskAcceptance) or acceptance.enabled is not True:
            raise ValueError("explicit offline mask acceptance required")
        artifact = Path(acceptance.artifact).resolve()
        if Path(config.local_root).resolve() != artifact / "dataset":
            raise ValueError("acceptance artifact/root mismatch")
        sys.path.insert(0, str(Path(acceptance.data_engineering_root) / "src"))
        from vla_data.export.hand_only_offline import read_offline

        evidence = read_offline(artifact, lerobot_python=sys.executable, horizon=horizon)
        if evidence["training_ready"] is not False or evidence["simulation"] is not True:
            raise ValueError("acceptance cannot enable training-ready data")
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        self.plan = json.loads((artifact / "offline_manifest.json").read_text())
        self.dataset = LeRobotDataset(
            config.repo_id,
            root=artifact / "dataset",
            delta_timestamps={"recorded_action": [i / self.plan["fps"] for i in range(horizon)]},
        )
        with np.load(artifact / "expert_labels.npz", allow_pickle=False) as archive:
            self.labels = {key: archive[key].copy() for key in archive.files}
        self.horizon = horizon

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        episode = int(item["episode_index"])
        bounds = self.plan["episodes"][episode]
        # Official LeRobot clamps delta timestamps at episode ends. Derive masks
        # from those same final episode indices, then explicitly remove padding.
        local = int(item["frame_index"])
        offset = sum(ep["source_end"] - ep["source_start"] for ep in self.plan["episodes"][:episode])
        length = bounds["source_end"] - bounds["source_start"]
        query = np.minimum(local + np.arange(self.horizon), length - 1) + offset
        padded = item["recorded_action_is_pad"].numpy()
        mask = window_mask(self.labels, query, episode, padded, source=self.plan["episode_source"])
        result = dict(item)
        result["action"] = item["recorded_action"]
        result["action_mask"] = torch.from_numpy(mask)
        result["acceptance_source"] = "online_takeover"
        return result


def masked_statistics(actions, mask):
    actions, mask = np.asarray(actions), np.asarray(mask)
    if mask.dtype != np.dtype(bool) or mask.shape != actions.shape or not mask.any():
        raise ValueError("statistics require authorized elements")
    if not np.isfinite(actions[mask]).all():
        raise ValueError("nonfinite authorized statistics")
    columns = [actions[..., d][mask[..., d]] for d in range(actions.shape[-1])]
    return {
        "counts": [len(x) for x in columns],
        "mean": [float(x.mean()) if len(x) else None for x in columns],
        "q01": [float(np.quantile(x, 0.01)) if len(x) else None for x in columns],
        "q99": [float(np.quantile(x, 0.99)) if len(x) else None for x in columns],
    }


def window_mask(labels, query, episode, padded, *, source="online_takeover"):
    query, padded = np.asarray(query), np.asarray(padded)
    all_masks = np.asarray(labels["expert_action_mask"])
    if (
        source != "online_takeover"
        or all_masks.ndim != 2
        or all_masks.shape[1] != 17
        or all_masks.dtype != np.dtype(bool)
        or all_masks[:, :6].any()
        or query.ndim != 1
        or query.dtype.kind not in "iu"
        or padded.dtype != np.dtype(bool)
        or query.shape != padded.shape
        or (query < 0).any()
        or (query >= len(all_masks)).any()
        or not (~padded).any()
    ):
        raise ValueError("invalid authorized window")
    generation = np.asarray(labels["hand_mode_generation"])[query]
    if np.unique(generation[~padded]).size != 1 or not np.all(
        np.asarray(labels["lerobot_episode_index"])[query] == episode
    ):
        raise ValueError("cross-mode/source window")
    mask = all_masks[query].copy()
    mask[padded] = False
    if not mask.any():
        raise ValueError("no authorized window labels")
    return mask
