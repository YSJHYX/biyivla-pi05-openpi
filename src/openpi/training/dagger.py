"""Real-robot DAgger data in Stage-1 training.

The data-engineering console publishes every real-robot DAgger batch as its own LeRobot dataset. Each frame
keeps the 17D action that was sent, the policy's arm command next to the recorded hand correction, and an
``expert_action_mask`` naming the hand joints the correction supervises. ``dagger_data_config`` derives how to
read that dataset from the base dataset's config, so that both halves of a batch go through the same model
transforms; ``DaggerDataset`` reads its windows; ``mask_acceptance.MixedTakeoverDataset`` puts the halves
together.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

import openpi.training.data_loader as _data_loader
import openpi.transforms as _transforms

MASK_FEATURE = "expert_action_mask"
ACTION_DIM = 17
ARM_DIMS = 6


def check_provenance(root, episodes):
    """The dataset must say of itself that every episode is a real-robot hand takeover.

    Ordinary demonstrations never carry the contract, and the synthetic inspection artifact does not
    have this layout at all.
    """
    path = Path(root) / "meta/source_provenance.jsonl"
    if not path.is_file():
        raise ValueError(f"{path}: a published DAgger dataset records where each episode came from")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != episodes or sorted(row["lerobot_episode_index"] for row in rows) != list(range(episodes)):
        raise ValueError("DAgger provenance must describe every episode")
    for row in rows:
        if (
            row.get("label_contract") != "hand_only_v1"
            or row.get("episode_source") != "online_takeover"
            or "dagger" not in row.get("episode_tags", [])
        ):
            raise ValueError("DAgger provenance must mark every episode a real-robot hand takeover")


def dagger_data_config(base, source):
    """``base``'s transforms, reading the published DAgger dataset at ``source.local_root``.

    The dataset has the base layout, so only what a window fetches differs: the recorded labels next to the
    actions. Normalization stays the base dataset's; DAgger rows carry policy arm commands, which must not
    enter the statistics.
    """
    return dataclasses.replace(
        base,
        repo_id=source.repo_id,
        local_root=source.local_root,
        episode_indices=None,
        action_sequence_keys=("action", MASK_FEATURE),
    )


def recorded_mask(mask, padded):
    """One window's recorded labels: hand joints only, and never the steps clamped at the episode's end."""
    mask, padded = np.asarray(mask), np.asarray(padded)
    if (
        mask.dtype != np.dtype(bool)
        or mask.ndim != 2
        or mask.shape[1] != ACTION_DIM
        or mask[:, :ARM_DIMS].any()
        or padded.dtype != np.dtype(bool)
        or padded.shape != mask.shape[:1]
    ):
        raise ValueError("invalid recorded DAgger window")
    mask = mask.copy()
    mask[padded] = False
    if not mask.any():
        raise ValueError("no authorized window labels")
    return mask


class DaggerDataset:
    """Windows of a published DAgger dataset, each with the labels of its recorded correction.

    ``windows`` lists the frames whose window supervises something. LeRobot clamps a window at its episode's
    end, and the clamped steps carry no labels. The labels of every frame are read once from the table, so no
    frame is decoded to find them.
    """

    def __init__(self, config, horizon, model_config):
        if config.action_sequence_keys != ("action", MASK_FEATURE):
            raise ValueError("a published DAgger dataset is read with dagger_data_config")
        dataset = _data_loader.create_torch_dataset(
            dataclasses.replace(config, prompt_from_task=False), horizon, model_config
        )
        masks = np.asarray(dataset.hf_dataset[MASK_FEATURE])
        lengths = [int(dataset.meta.episodes[index]["length"]) for index in range(dataset.meta.total_episodes)]
        if (
            masks.dtype != np.dtype(bool)
            or masks.ndim != 2
            or masks.shape[1] != ACTION_DIM
            or masks[:, :ARM_DIMS].any()
            or sum(lengths) != len(masks)
        ):
            raise ValueError(f"{config.local_root}: not a published DAgger dataset")
        check_provenance(config.local_root, len(lengths))
        self.windows = []
        offset = 0
        for length in lengths:
            labelled = masks.any(axis=1)[offset : offset + length]
            # A window starting at frame i reaches frames i .. i + horizon - 1, or the episode's last frame.
            in_window = np.concatenate([labelled, np.zeros(horizon - 1, dtype=bool)])
            starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(in_window, horizon).any(axis=-1))
            self.windows.extend((offset + starts).tolist())
            offset += length
        if config.prompt_from_task:
            dataset = _data_loader.TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset.meta.tasks)])
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = dict(self.dataset[index])
        padded = np.asarray(item.pop(f"{MASK_FEATURE}_is_pad"), dtype=bool)
        mask = recorded_mask(item.pop(MASK_FEATURE), padded)
        return dict(item, action_mask=torch.from_numpy(mask))
