"""Explicit CPU acceptance data path. No production dataset enables it by default.

``VerifiedTakeoverDataset`` reads one hand-only inspection artifact. ``MixedTakeoverDataset``
puts it next to the base demonstrations so that a batch can hold both: every sample carries
its own ``action_mask``, a base row (a clean demonstration, arm and hand both expert) on every
action dimension, the model's padding included, a takeover row only the hand joints its
recorded correction labelled. ``MixedTakeoverDataset`` and ``WithActionMasks`` also carry the
real-robot DAgger data that ``dagger`` reads.
"""

import copy
import dataclasses
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

TAKEOVER_REPO_ID = "local/g7-hand-only-inspection"
# The hand-only export names the wrist camera after its storage role; base datasets and the
# training config read it as observation.images.wrist.
TAKEOVER_WRIST_FEATURE = "observation.images.right_wrist"


@dataclass(frozen=True)
class OfflineMaskAcceptance:
    artifact: Path
    data_engineering_root: Path
    enabled: bool = False
    # Interpreter that imports the data-engineering package for the artifact readback. The training
    # interpreter usually cannot: the package needs Python 3.12.
    data_engineering_python: Path = Path(sys.executable)


def readback(acceptance, artifact, horizon):
    """The data-engineering readback of ``artifact``, in a process that can import that package.

    Nothing of that package is put on the trainer's import path. The readback itself runs the
    pinned LeRobot worker with this interpreter.
    """
    code = "\n".join(
        [
            "import json, sys",
            "from pathlib import Path",
            "sys.path.insert(0, sys.argv[1])",
            "from vla_data.export.hand_only_offline import read_offline",
            "evidence = read_offline(sys.argv[2], lerobot_python=sys.argv[3], horizon=int(sys.argv[4]))",
            "Path(sys.argv[5]).write_text(json.dumps(evidence))",
        ]
    )
    with tempfile.TemporaryDirectory(prefix="mask-readback-") as temporary:
        evidence = Path(temporary) / "evidence.json"
        completed = subprocess.run(
            [
                str(acceptance.data_engineering_python),
                "-c",
                code,
                str(Path(acceptance.data_engineering_root).resolve() / "src"),
                str(artifact),
                sys.executable,
                str(horizon),
                str(evidence),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        if completed.returncode != 0 or not evidence.is_file():
            raise ValueError(f"artifact readback failed: {completed.stderr.strip()[-2000:]}")
        return json.loads(evidence.read_text())


def takeover_data_config(base, artifact):
    """``base``'s transforms, reading the hand-only artifact at ``artifact``.

    The artifact is no base dataset: it has no ``action`` feature (``VerifiedTakeoverDataset``
    supplies one from ``recorded_action``) and its wrist camera keeps the storage role's name,
    so the base repack cannot read it. The repack is the only thing that differs.
    """
    artifact = Path(artifact).resolve()
    (repack,) = base.repack_transforms.inputs
    structure = copy.deepcopy(repack.structure)
    if structure.get("images", {}).get("wrist") != "observation.images.wrist":
        raise ValueError("the base config must read the wrist camera as observation.images.wrist")
    structure["images"]["wrist"] = TAKEOVER_WRIST_FEATURE
    return dataclasses.replace(
        base,
        repo_id=TAKEOVER_REPO_ID,
        local_root=str(artifact / "dataset"),
        episode_indices=None,
        repack_transforms=type(base.repack_transforms)(inputs=[dataclasses.replace(repack, structure=structure)]),
    )


class VerifiedTakeoverDataset:
    def __init__(self, config, horizon, acceptance):
        if not isinstance(acceptance, OfflineMaskAcceptance) or acceptance.enabled is not True:
            raise ValueError("explicit offline mask acceptance required")
        artifact = Path(acceptance.artifact).resolve()
        if Path(config.local_root).resolve() != artifact / "dataset":
            raise ValueError("acceptance artifact/root mismatch")
        evidence = readback(acceptance, artifact, horizon)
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

    def _segments(self):
        """LeRobot episode index, first source row and row count of every episode of the artifact."""
        offset, segments = 0, []
        for episode, bounds in enumerate(self.plan["episodes"]):
            length = bounds["source_end"] - bounds["source_start"]
            segments.append((episode, offset, length))
            offset += length
        return segments

    def labelled_windows(self):
        """Dataset indices whose window holds at least one label and stays inside one mode generation.

        Read from the labels and the plan alone, so no frame is decoded; ``__getitem__`` checks
        the chosen window again against what LeRobot actually returns.
        """
        labelled = np.asarray(self.labels["expert_action_mask"]).any(axis=1)
        generation = np.asarray(self.labels["hand_mode_generation"])
        starts, first = [], 0
        for _, offset, length in self._segments():
            for local in range(length):
                steps = np.minimum(local + np.arange(self.horizon), length - 1) + offset
                real = local + np.arange(self.horizon) < length
                if labelled[steps][real].any() and np.unique(generation[steps][real]).size == 1:
                    starts.append(first + local)
            first += length
        return starts

    def __getitem__(self, index):
        item = self.dataset[index]
        episode = int(item["episode_index"])
        # Official LeRobot clamps delta timestamps at episode ends. Derive masks
        # from those same final episode indices, then explicitly remove padding.
        local = int(item["frame_index"])
        offset = next(start for number, start, _ in self._segments() if number == episode)
        length = self.plan["episodes"][episode]["source_end"] - self.plan["episodes"][episode]["source_start"]
        query = np.minimum(local + np.arange(self.horizon), length - 1) + offset
        padded = item["recorded_action_is_pad"].numpy()
        mask = window_mask(self.labels, query, episode, padded, source=self.plan["episode_source"])
        result = dict(item)
        result["action"] = item["recorded_action"]
        result["action_mask"] = torch.from_numpy(mask)
        result["prompt"] = item["task"]  # what PromptFromLeRobotTask gives the base rows
        result["acceptance_source"] = "online_takeover"
        return result


class MixedTakeoverDataset:
    """Base demonstrations and takeover windows side by side, each sample with its own labels.

    ``windows`` lists the takeover dataset's indices that become samples: those whose window holds
    a label, so no element of a batch is spent on nothing. A base row is expert on every element of
    its window: all 17 action dimensions and the model's padding dimensions, on every step, the
    steps clamped at the episode's end included. That is exactly what training without labels
    supervises, so on its own a batch of base rows has the unmasked loss. A takeover row supervises
    only the hand joints its recorded correction labelled, on its real steps; the policy's arm and
    the padding are never its labels. ``repeat`` is how many times each takeover window appears in
    one pass, next to every base window.
    """

    def __init__(self, base, takeover, windows, repeat=1):
        if type(repeat) is not int or repeat < 1:
            raise ValueError("repeat must be a positive integer")
        self.base, self.takeover, self.windows, self.repeat = base, takeover, windows, repeat

    def __len__(self):
        return len(self.base) + self.repeat * len(self.windows)

    def source_of(self, index):
        return "clean_demo" if index < len(self.base) else "online_takeover"

    def __getitem__(self, index):
        if index < len(self.base):
            item = dict(self.base[index])
            # A clean demonstration is expert on every element: 17 dimensions and the model's padding.
            mask = np.ones((len(item["actions"]), 17), dtype=bool)
            whole = True
        else:
            item = dict(self.takeover[self.windows[(index - len(self.base)) % len(self.windows)]])
            mask = np.asarray(item.pop("action_mask"), dtype=bool)
            whole = False
        return dict(item, action_mask=mask, whole_action=whole)


class WithActionMasks:
    """The model transforms keep only the model's inputs; put each sample's labels back, padded like its actions."""

    def __init__(self, transform, source, model_action_dim):
        self.transform, self.source, self.model_action_dim = transform, source, model_action_dim

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        item = self.source[index]
        physical = np.asarray(item.pop("action_mask"), dtype=bool)
        whole = bool(item.pop("whole_action", False))
        mask = np.zeros((*physical.shape[:-1], self.model_action_dim), dtype=bool)
        mask[..., :17] = physical
        if whole:
            mask[..., 17:] = True  # the padding, supervised as training without labels supervises it
        return dict(self.transform(item), action_mask=mask)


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
