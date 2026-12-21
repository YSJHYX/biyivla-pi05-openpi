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

from openpi.training import source_contract as _contract
import openpi.training.data_loader as _data_loader
import openpi.transforms as _transforms

MASK_FEATURE = "expert_action_mask"
ACTION_DIM = 17
ARM_DIMS = 6
# What a DAgger dataset must say of itself. These are facts about how such data is made, not
# options: the takeover runs inside the pi0.5 loop, the human wears the glove, and the loop has no
# measured hand feedback, so its hand state is the last acknowledged command.
LABEL_CONTRACT = "hand_only_v1"
EPISODE_SOURCE = "online_takeover"
INPUT_SOURCE = "glove"
CAPTURE_SOURCE = "pi05_g7_dagger"
STATE_REPRESENTATION = "RM65_MEASURED_FEEDBACK__SG100_ACKNOWLEDGED_COMMAND"
CONTRACT_FIELDS = ("label_contract", "episode_source", "input_source", "capture_source", "state_representation")


def _episode_lengths(root) -> list[int | None] | None:
    """How many rows each episode of the dataset has, by episode index, from the dataset's own episode list."""
    path = Path(root) / "meta/episodes.jsonl"
    if not path.is_file():
        return None
    lengths = {}
    for line in path.read_text().splitlines():
        if line.strip():
            episode = json.loads(line)
            lengths[episode.get("episode_index")] = episode.get("length")
    return lengths


# How a problem of the contract is reported here, by the field it is about.
_COMPLAINTS = (
    (
        ("label_contract", "episode_source", "input_source", "episode_tags"),
        "DAgger provenance must mark every episode a real-robot hand takeover",
    ),
    (
        (
            "hardware_execution",
            "simulation",
            "source_raw_kind",
            "source_dataset_status",
            "source_episode_id",
            "source_raw_sha256",
            "source_start_index",
            "transition_count",
            "task_instruction",
            "published_hand_domain",
        ),
        "DAgger provenance must mark every episode recorded on hardware from a captured RAW episode",
    ),
    (
        ("capture_source", "state_representation", "state_hand_domain", "action_hand_domain"),
        "DAgger provenance must state the capture of the pi0.5 loop and the hand state it really has",
    ),
    (
        ("export_run_id", "source_run_key"),
        "DAgger provenance must give every episode its own export run and its own source run key",
    ),
    (("export_batch_sha256",), "DAgger provenance must name the batch every episode was exported in"),
    (
        ("finish_basis",),
        "DAgger provenance must say how every episode's takeover ended: with its Mode 2 confirmed by a measured "
        "posture, or on an acknowledgement that the operator who watched it confirmed by hand",
    ),
    (
        ("finish_physical_confirmation",),
        "DAgger provenance must say of the measurement whether it confirmed the hand at Mode 2",
    ),
    (
        ("finish_confirmed_by",),
        "DAgger provenance must say who confirmed the end of a takeover that no measurement confirmed: the "
        "operator who watched it",
    ),
    (("synthetic_stand_in",), "a test stand-in is never a real-robot DAgger dataset"),
    (("camera_transforms",), "DAgger provenance must state one camera transform, the one the exporter applies"),
    (("row", "dataset"), "DAgger provenance must describe every episode"),
)


def _complaint(problems) -> str:
    said = []
    for problem in problems:
        field = problem.split(":")[0].split(" ")[0]
        if "one capture" in problem:
            heading = "DAgger provenance must state one capture for the whole dataset"
        elif "same rows" in problem:
            heading = "DAgger provenance must not cover the same rows of one RAW episode twice"
        elif problem.startswith(("takeover ", "base ")):
            heading = "the base dataset and the takeover dataset are not a pair"
        else:
            heading = next(
                (
                    text
                    for names, text in _COMPLAINTS
                    if any(field == name or field.startswith(name + ".") or name in field.split("/") for name in names)
                ),
                "DAgger provenance does not say what a real takeover must",
            )
        said.append(f"{heading}: {problem}")
    return "; ".join(said)


def check_provenance(root, episodes, base_root=None):
    """The dataset must say of itself where every episode came from, and it is read on its word for none of
    it that can be checked here.

    Every episode is a real-robot hand takeover, as the source contract defines one -- the same text the
    publisher checks a dataset against before it is published (``openpi.training.source_contract``):
    recorded on hardware from the glove, inside the pi0.5 loop, cleaned from a RAW episode of a captured
    kind by the digest of its content, its rows a range as long as the episode it became, with no two
    episodes covering the same rows of one RAW episode, its run named by its source and by how the
    takeover ended: with its Mode 2 confirmed by a measured hand posture (``finish_basis``), or -- where
    the deployment measured nothing -- on the session's confirmation and the backend's acknowledgement,
    and then only because the operator who watched it confirmed the end by hand
    (``finish_confirmed_by``; the contract's version 5, the user's decision of 2026-12-21). A takeover
    that ended on an acknowledgement and that nobody confirmed is kept in the RAW and refused here. And
    no test stand-in.
    All of it comes from one capture, with one camera transform, the one the exporter applies. Paired with a
    base dataset, every item must hold on the takeover dataset's side; the base dataset is normal data and
    is exempt (``BASE_EXEMPTION``).

    Returns the contract the dataset states, for the run to keep. Ordinary demonstrations never carry the
    contract, and the synthetic inspection artifact does not have this layout at all.
    """
    path = Path(root) / "meta/source_provenance.jsonl"
    if not path.is_file():
        raise ValueError(f"{path}: a published DAgger dataset records where each episode came from")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != episodes or sorted(row["lerobot_episode_index"] for row in rows) != list(range(episodes)):
        raise ValueError("DAgger provenance must describe every episode")
    lengths = _episode_lengths(root)
    problems = _contract.dataset_problems(
        rows,
        actual_lengths=None if lengths is None else [lengths.get(row["lerobot_episode_index"]) for row in rows],
    )
    pairing = pairing_problems(root, base_root) if base_root is not None else []
    if problems or pairing:
        raise ValueError("; ".join([_complaint(problems)] * bool(problems) + pairing))
    # The contract a run keeps: what the dataset states once, the camera transform, and where the hand
    # part of its state and of its actions lives.
    fields = (*CONTRACT_FIELDS, "camera_transforms", "state_hand_domain", "action_hand_domain")
    contract = {field: rows[0].get(field) for field in fields}
    return dict(
        contract,
        batches=sorted({row["export_batch_sha256"] for row in rows}),
        runs={
            row["export_run_id"]: [row["source_raw_sha256"], row["source_start_index"], row["source_end_index"]]
            for row in rows
        },
    )


def check_layout(root):
    """What a takeover dataset says of itself in its metadata, before any table is read: its frame rate, its
    features (17 float32 values of state and action, a bool[17] mask, a head camera and a wrist one), its
    episodes in order with their statistics, its task prompts, and its totals that agree. Returns
    ``(info, episodes, tasks)``."""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    features = info["features"]
    rate = info.get("fps")
    if not (isinstance(rate, int) and not isinstance(rate, bool) and rate > 0):
        raise ValueError(f"DAgger fps must be a positive integer, got {rate!r}")
    for key in ("observation.state", "action"):
        if features[key]["shape"] != [17] or features[key]["dtype"] != "float32":
            raise ValueError(f"DAgger {key} must be float32[17]")
    mask_feature = features.get(MASK_FEATURE)
    if not mask_feature or mask_feature["shape"] != [17] or mask_feature["dtype"] != "bool":
        raise ValueError(f"DAgger {MASK_FEATURE} must be bool[17]")
    for key in CAMERA_FEATURES:
        if key not in features:
            raise ValueError(f"Missing DAgger {key}")
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    episode_stats = [json.loads(line) for line in (root / "meta/episodes_stats.jsonl").read_text().splitlines()]
    if [row["episode_index"] for row in episode_stats] != list(range(len(episodes))):
        raise ValueError("DAgger episode statistics order/count mismatch")
    tasks = [json.loads(line) for line in (root / "meta/tasks.jsonl").read_text().splitlines()]
    if not tasks or not all(isinstance(task.get("task"), str) and task["task"].strip() for task in tasks):
        raise ValueError("DAgger collection-time task prompts are missing")
    if len(episodes) != info["total_episodes"] or sum(row["length"] for row in episodes) != info["total_frames"]:
        raise ValueError("DAgger episode/frame totals disagree with info.json")
    return info, episodes, tasks


def check_records(root):
    """What a takeover dataset's tables must hold, checked episode by episode before a window is read from them.

    Every frame carries a recorded hand label, on hand joints only: a label on the arm would let the policy's
    command pass for an expert's. Each episode's rows are in order and numbered, its task is one the dataset
    names, its state and action are finite, and its videos are there. Starts from ``check_layout`` and
    returns ``(episodes, tasks)``.

    The launcher (``checkpoint_store.freeze_dagger``) and the preflight (``validate_dagger``) both check the
    same tables here, so a dataset is frozen only if it is what the preflight reads; the training loader
    checks the labels again on its own (``DaggerDataset``).
    """
    import pyarrow.parquet as pq

    root = Path(root)
    info, episodes, tasks = check_layout(root)
    features = info["features"]

    task_ids = {task["task_index"] for task in tasks}
    columns = ["episode_index", "frame_index", "task_index", "observation.state", "action", MASK_FEATURE]
    for index, row in enumerate(episodes):
        if row["episode_index"] != index or row["length"] <= 0:
            raise ValueError(f"Invalid DAgger episode metadata at {index}")
        chunk = index // info["chunks_size"]
        parquet = root / info["data_path"].format(episode_chunk=chunk, episode_index=index)
        table = pq.read_table(parquet, columns=columns)
        if table.num_rows != row["length"]:
            raise ValueError(f"DAgger episode {index} length mismatch")
        frames = np.asarray(table["frame_index"].to_pylist()).reshape(-1)
        episode_ids = np.asarray(table["episode_index"].to_pylist()).reshape(-1)
        episode_tasks = np.asarray(table["task_index"].to_pylist()).reshape(-1)
        masks = np.asarray(table[MASK_FEATURE].to_pylist(), dtype=bool)
        if (
            masks.shape != (row["length"], 17)
            or masks[:, :ARM_DIMS].any()
            or not masks.any(axis=1).all()
            or not np.array_equal(frames, np.arange(row["length"]))
            or not np.all(episode_ids == index)
            or not set(episode_tasks).issubset(task_ids)
        ):
            raise ValueError(f"DAgger episode {index} must label hand joints on every frame")
        for key in ("observation.state", "action"):
            values = np.asarray(table[key].to_pylist(), dtype=np.float32)
            if values.shape != (row["length"], 17) or not np.isfinite(values).all():
                raise ValueError(f"DAgger episode {index} {key} violates finite float32[T,17]")
        for key in CAMERA_FEATURES:
            if features[key]["dtype"] != "video":
                continue
            video = root / info["video_path"].format(episode_chunk=chunk, episode_index=index, video_key=key)
            if not video.is_file() or video.stat().st_size == 0:
                raise ValueError(f"Missing DAgger {video}")
    return episodes, tasks


def verified_snapshot(root, repo_id, *, base_root=None):
    """The identity of the frozen DAgger snapshot at ``root``: what it says of itself (``check_provenance``)
    and, through the one text every reader uses (``openpi.training.dataset_snapshot``), its lock checked
    against every file in it. The contract the dataset states now must be the one its lock was frozen on.

    The training loader, the preflight and the launcher all read a snapshot's identity here or through that
    same text, so a snapshot is not read on trust because the trainer was pointed at it directly, without the
    launcher: whatever reads it finds a changed action, a changed label, a replaced video or a file added
    since it was frozen.
    """
    from openpi.training import dataset_snapshot

    contract = check_provenance(root, dataset_snapshot.metadata(root)["dataset_episodes"], base_root=base_root)
    identity = dataset_snapshot.identity(root, repo_id)
    if contract != identity["contract"]:
        raise ValueError("DAgger snapshot provenance differs from the one it was frozen on")
    return identity


# What a takeover dataset and the base dataset it is mixed into have in common.
VECTOR_FEATURES = ("observation.state", "action")
CAMERA_FEATURES = ("observation.images.head", "observation.images.wrist")
PAIRING_ITEMS = (
    "frame rate",
    "state and action definitions",
    "camera roles",
    "wrist image transform",
    "hand coordinate domain",
    "joint order",
)
VERIFIED, MISMATCH, UNVERIFIED, EXEMPT = "verified", "mismatch", "unverified", "exempt"
# Normal data are exempt from pairing, for good, by the user's decision of 2026-12-17. The base dataset of
# a mixed run is ordinary demonstrations: what it does not record, or records differently from the
# takeover dataset, is reported as ``exempt`` and never refuses a run -- for the base datasets exported
# before the decision and for every one exported after it. The takeover dataset is held to every item as
# before.
BASE_EXEMPTION = "normal data are exempt from pairing (user decision of 2026-12-17)"


def _info(root):
    return json.loads((Path(root) / "meta/info.json").read_text())


def _rows(root):
    """The provenance rows of a dataset, or None when it keeps none."""
    path = Path(root) / "meta/source_provenance.jsonl"
    if not path.is_file():
        return None
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _stated(rows, field):
    """What a dataset's rows state for ``field``: ``(value, "stated")`` when every row states the same thing;
    ``(None, "absent")`` when no row does; ``(None, "several")`` when the rows do not agree or only some of
    them state it."""
    values = [row.get(field) for row in rows]
    if all(value is None for value in values):
        return None, "absent"
    if any(value is None for value in values) or any(value != values[0] for value in values):
        return None, "several"
    return values[0], "stated"


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _shown(value):
    return json.dumps(value, sort_keys=True)


def pairing(takeover_root, base_root):
    """What a takeover dataset and the base dataset it is mixed into have in common, item by item, each
    read from what the two datasets record of themselves.

    * the frame rate: a DAgger window spans the same time as a base one;
    * the state and action definitions: 17 float32 values each;
    * the camera roles: a head camera and a wrist one;
    * the wrist image transform: the one way round both were exported;
    * the hand coordinate domain of the published values;
    * the order of the 17 joints.

    The takeover dataset is held to every item: a record it does not keep is ``unverified`` and a value of
    its own that is not what the source contract fixes is ``mismatch``; nothing is filled in on its behalf.
    The base dataset is normal data and is exempt (``BASE_EXEMPTION``): what it does not record, or
    records differently, is ``exempt`` and is reported, never a refusal. Returns ``[(item, status, detail)]``.
    """
    takeover, base = _rows(takeover_root) or [], _rows(base_root) or []
    mine, other = _info(takeover_root), _info(base_root)
    mine_features, base_features = mine.get("features") or {}, other.get("features") or {}
    found = []

    def note(item, status, detail):
        found.append((item, status, detail))

    def exempt(detail):
        return f"{detail}; {BASE_EXEMPTION}"

    rate, base_rate = mine.get("fps"), other.get("fps")
    if not _positive_int(rate):
        note("frame rate", MISMATCH, f"takeover {rate!r} is not a positive frame rate")
    elif rate != base_rate:
        note("frame rate", EXEMPT, exempt(f"takeover {rate}, base {base_rate}"))
    else:
        note("frame rate", VERIFIED, f"both {rate}")

    def vectors(features):
        return {
            key: (features.get(key, {}).get("dtype"), list(features.get(key, {}).get("shape") or []))
            for key in VECTOR_FEATURES
        }

    expected = {key: ("float32", [17]) for key in VECTOR_FEATURES}
    mine_vectors, base_vectors = vectors(mine_features), vectors(base_features)
    if mine_vectors != expected:
        note("state and action definitions", MISMATCH, f"takeover {mine_vectors}, not {expected}")
    elif base_vectors != expected:
        note("state and action definitions", EXEMPT, exempt(f"takeover {mine_vectors}, base {base_vectors}"))
    else:
        note("state and action definitions", VERIFIED, f"both {mine_vectors}")

    def cameras(features):
        return {key: features.get(key, {}).get("dtype") for key in CAMERA_FEATURES}

    mine_cameras, base_cameras = cameras(mine_features), cameras(base_features)

    def stored(roles):
        return all(value in ("video", "image") for value in roles.values())

    if not stored(mine_cameras):
        note("camera roles", MISMATCH, f"takeover {mine_cameras}")
    elif not stored(base_cameras):
        note("camera roles", EXEMPT, exempt(f"takeover {mine_cameras}, base {base_cameras}"))
    else:
        note("camera roles", VERIFIED, f"both {mine_cameras}")

    def recorded(item, phrase, field, legal, fallback=None):
        """An item that lives in the provenance rows of both datasets. ``legal`` judges the takeover
        dataset's own value; the base dataset's value can earn an ``exempt`` and nothing else."""
        mine_value, mine_state = _stated(takeover, field)
        if mine_state == "absent" and fallback is not None:
            mine_value, mine_state = fallback(takeover)
        if mine_state == "absent":
            note(item, UNVERIFIED, f"the takeover dataset does not record {phrase}")
            return
        if mine_state == "several":
            note(item, MISMATCH, f"the takeover dataset states more than one {item}")
            return
        problems = legal(mine_value)
        if problems:
            note(item, MISMATCH, "; ".join(problems))
            return
        base_value, base_state = _stated(base, field)
        if base_state == "absent":
            note(item, EXEMPT, exempt(f"the base dataset does not record {phrase}; takeover {_shown(mine_value)}"))
        elif base_state == "several":
            note(item, EXEMPT, exempt(f"the base dataset states more than one {item}; takeover {_shown(mine_value)}"))
        elif base_value != mine_value:
            note(item, EXEMPT, exempt(f"takeover {_shown(mine_value)}, base {_shown(base_value)}"))
        else:
            note(item, VERIFIED, f"both {_shown(mine_value)}")

    def camera_problems(value):
        # The one way round the exporter applies, as the source contract states it.
        problems = [f"takeover {problem}" for problem in _contract.camera_transform_problems(value)]
        if not problems and value != _contract.CAMERA_EXPORT_TRANSFORMS:
            problems = [
                f"takeover camera transform {_shown(value)} is not the one the exporter applies {_shown(_contract.CAMERA_EXPORT_TRANSFORMS)}"
            ]
        return problems

    recorded("wrist image transform", "its camera transform", "camera_transforms", camera_problems)
    # A takeover's published hand values are its recorded actions, whose domain the contract fixes, so a
    # takeover exported before the published domain was recorded still states it.
    recorded(
        "hand coordinate domain",
        "the domain of its hand values",
        "published_hand_domain",
        lambda value: []
        if value == _contract.PUBLISHED_HAND_DOMAIN
        else [f"takeover {value!r}, where the contract fixes {_contract.PUBLISHED_HAND_DOMAIN!r}"],
        fallback=lambda rows: _stated(rows, "action_hand_domain"),
    )
    order = list(_contract.JOINT_ORDER)
    recorded(
        "joint order",
        "the order of its joints",
        "joint_order",
        lambda value: [] if value == order else [f"takeover {value!r}; the physical order is {order}"],
    )
    return found


def pairing_problems(takeover_root, base_root):
    """The pairing of two datasets as refusals: one line for every item the takeover dataset does not carry
    (``mismatch`` or ``unverified``). The base dataset's items are exempt and add no line."""
    lines = []
    for item, status, detail in pairing(takeover_root, base_root):
        if status == MISMATCH:
            lines.append(f"the base dataset and the takeover dataset are not a pair: {item}: {detail}")
        elif status == UNVERIFIED:
            lines.append(f"the base dataset and the takeover dataset cannot be checked for a pair: {item}: {detail}")
    return lines


def pairing_report(takeover_root, base_root):
    """The pairing as lines to print, one per item, the base dataset's exemption named where it applies."""
    items = pairing(takeover_root, base_root)
    lines = [f"PAIRING {item:<28}= {status.upper()} ({detail})" for item, status, detail in items]
    exempted = [item for item, status, _ in items if status == EXEMPT]
    if exempted:
        lines.append(f"PAIRING NOTE: {BASE_EXEMPTION}: {', '.join(exempted)}")
    return lines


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
        # What the dataset says of itself, then that it is the frozen snapshot its lock says it is: both
        # before any of it is read, so that a snapshot changed since it was frozen is refused as that, by
        # the identity the preflight reads, and not by whatever the reader happens to trip over.
        verified_snapshot(config.local_root, config.repo_id)
        dataset = _data_loader.create_torch_dataset(
            dataclasses.replace(config, prompt_from_task=False), horizon, model_config, reader="masked_takeover"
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
