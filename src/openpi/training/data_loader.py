# Modified by Hangzhou HeymanDex Technology Co., Ltd. for BiyiVLA integration; Apache-2.0 retained.
from collections.abc import Iterator, Sequence
import dataclasses
import json
import logging
import multiprocessing
import os
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def classify_dataset(root, features=None) -> tuple[str, list[str]]:
    """What a dataset is, by what it holds: ``clean_demo``, ``hand_only_dagger``, ``inspection_artifact`` or
    ``inconsistent``, with the facts the classification rests on.

    Nothing in a dataset's name or its directory is read. A dataset that stores the expert mask, or whose
    provenance rows say they are hand-only takeovers, is takeover data: in it the arm's command is what the
    policy sent, not an expert label, and training on it without the mask would supervise the arm with it.
    A dataset that stores ``recorded_action`` and no ``action`` is the layout of the offline inspection
    artifact. A dataset that says two of these at once, or half of one, is ``inconsistent``.
    """
    from pathlib import Path

    root = Path(root)
    facts = []
    if features is None:
        info = root / "meta/info.json"
        if not info.is_file():
            return "inconsistent", [f"{info}: missing"]
        features = json.loads(info.read_text()).get("features") or {}
    mask, action, recorded = "expert_action_mask" in features, "action" in features, "recorded_action" in features
    if mask:
        facts.append("stores expert_action_mask")
    if recorded:
        facts.append("stores recorded_action")
    if not action:
        facts.append("stores no action")
    provenance = root / "meta/source_provenance.jsonl"
    rows = (
        [json.loads(line) for line in provenance.read_text().splitlines() if line.strip()]
        if provenance.is_file()
        else []
    )
    takeover_rows = [row for row in rows if row.get("label_contract") == "hand_only_v1"]
    withheld_rows = [row for row in rows if row.get("publication_allowed") is False]
    if takeover_rows:
        facts.append(f"{len(takeover_rows)} of {len(rows)} provenance rows say hand_only_v1")
    if withheld_rows:
        facts.append(f"{len(withheld_rows)} of {len(rows)} provenance rows say the episode is not for publication")
    if takeover_rows and len(takeover_rows) != len(rows):
        return "inconsistent", facts  # some episodes are takeovers and others are not
    if mask and len(takeover_rows) != len(rows):
        return "inconsistent", facts  # a mask without every row saying what it labels
    if recorded and action:
        return "inconsistent", facts
    if recorded:
        return "inspection_artifact", facts
    if mask or takeover_rows:
        if not action:
            return "inconsistent", facts
        return "hand_only_dagger", facts
    if not action or withheld_rows:
        return "inconsistent", facts
    return "clean_demo", facts


def _refused(kind, facts, root) -> ValueError:
    what = {
        "hand_only_dagger": (
            "a real-robot hand takeover dataset: the arm's command in it is what the policy sent, not an "
            "expert label, so it is never read as demonstrations. It enters training only as a DAgger source "
            "(config.dagger, read with the expert mask)"
        ),
        "inspection_artifact": (
            "a hand-only inspection artifact; it requires the explicit offline acceptance loader "
            "(offline_mask_acceptance)"
        ),
        "inconsistent": "neither a demonstration dataset nor a takeover dataset nor an inspection artifact",
    }[kind]
    return ValueError(f"the dataset at {root} is {what} ({'; '.join(facts)})")


def create_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    *,
    offline_mask_acceptance=None,
    reader: Literal["plain", "masked_takeover", "inspection"] = "plain",
) -> Dataset:
    """Create a dataset for training.

    ``reader`` says who is asking, and what each may read is decided by what the dataset holds
    (``classify_dataset``), never by its name:

    * ``plain`` -- the training loader's base half, validation, the preflight, the normalization statistics,
      sampling and visualisation: a clean demonstration dataset only. A hand takeover dataset or an
      inspection artifact is refused: read without their masks, the arm's commands in them would be taken
      for expert labels.
    * ``masked_takeover`` -- a DAgger source: a hand takeover dataset only, which it reads with the mask.
    * ``inspection`` -- the explicit offline acceptance: an inspection artifact only.
    """
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    if offline_mask_acceptance is not None:
        from openpi.training.mask_acceptance import VerifiedTakeoverDataset

        kind, facts = classify_dataset(data_config.local_root)
        if kind != "inspection_artifact":
            raise _refused(kind, facts, data_config.local_root)
        return VerifiedTakeoverDataset(data_config, action_horizon, offline_mask_acceptance)
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id, root=data_config.local_root)
    # A snapshot that carries a lock is read only as what its lock says it is, every file of it: the
    # preflight and the launcher check a base dataset through the same text.
    from openpi.training import dataset_snapshot

    dataset_snapshot.base_lock(dataset_meta.root)
    kind, facts = classify_dataset(dataset_meta.root, dict(dataset_meta.features))
    # A DAgger reader also takes a dataset that says two things at once, as long as it stores the mask: the
    # provenance check then names every row that is wrong, which is the more useful refusal.
    allowed = {
        "plain": {"clean_demo"},
        "masked_takeover": {"hand_only_dagger", "inconsistent"},
        "inspection": {"inspection_artifact"},
    }[reader]
    if kind not in allowed or (reader == "masked_takeover" and "expert_action_mask" not in dataset_meta.features):
        raise _refused(kind, facts, data_config.local_root)
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        root=data_config.local_root,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    if data_config.episode_indices is not None:
        # LeRobot v2.1's episodes=[9] path indexes a compact episode_data_index by
        # original episode_id and raises IndexError. Keep the full dataset loaded and
        # select global frame indices without copying data or changing metadata.
        indices = []
        for episode in data_config.episode_indices:
            length = int(dataset_meta.episodes[episode]["length"])
            offset = sum(int(dataset_meta.episodes[i]["length"]) for i in range(episode))
            indices.extend(range(offset, offset + length))
        dataset = torch.utils.data.Subset(dataset, indices)

    return dataset


def create_mixed_takeover_dataset(
    base_config: _config.DataConfig,
    takeover_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    *,
    offline_mask_acceptance,
) -> Dataset:
    """Base demonstrations and one verified takeover artifact in a single dataset.

    Both halves come from the regular factory, so episode selection and prompts behave as in
    training. Each half is repacked with its own schema because the artifact's differs (see
    ``mask_acceptance.takeover_data_config``); the transforms after the repack are shared and
    applied by ``transform_mixed_takeover_dataset``. Only an explicit offline mask acceptance
    can add the takeover half.
    """
    from openpi.training.mask_acceptance import MixedTakeoverDataset

    (base_repack,) = base_config.repack_transforms.inputs
    (takeover_repack,) = takeover_config.repack_transforms.inputs
    # Beyond the model's inputs the takeover half must keep its recorded mask, which the regular
    # repack drops; a base row needs nothing else, it is expert on every step.
    base = TransformedDataset(
        create_torch_dataset(base_config, action_horizon, model_config),
        [_transforms.RepackTransform(base_repack.structure)],
    )
    takeover = create_torch_dataset(
        takeover_config, action_horizon, model_config, offline_mask_acceptance=offline_mask_acceptance
    )
    windows = takeover.labelled_windows()
    takeover = TransformedDataset(
        takeover, [_transforms.RepackTransform({**takeover_repack.structure, "action_mask": "action_mask"})]
    )
    return MixedTakeoverDataset(base, takeover, windows)


def create_dagger_takeover_dataset(
    base_config: _config.DataConfig,
    dagger: _config.DaggerSource,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
) -> tuple[Dataset, Dataset]:
    """The published DAgger dataset of ``dagger``, read with the base config's transforms.

    Returns the dataset (its labelled windows are ``windows``) and the same dataset repacked for the
    shared transforms, which read the base layout plus each window's ``action_mask``.
    """
    from openpi.training.dagger import DaggerDataset
    from openpi.training.dagger import dagger_data_config

    (repack,) = base_config.repack_transforms.inputs
    takeover = DaggerDataset(dagger_data_config(base_config, dagger), action_horizon, model_config)
    if not takeover.windows:
        raise ValueError(f"the DAgger dataset at {dagger.local_root} has no window with a label")
    repacked = TransformedDataset(
        takeover, [_transforms.RepackTransform({**repack.structure, "action_mask": "action_mask"})]
    )
    return takeover, repacked


def create_mixed_dagger_dataset(
    base_config: _config.DataConfig,
    dagger: _config.DaggerSource,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
) -> Dataset:
    """Base demonstrations and a published real-robot DAgger dataset in a single dataset.

    Both halves are read by the regular factory, so episode selection and prompts behave as in
    training. The DAgger half keeps its recorded mask through its own repack (see
    ``create_dagger_takeover_dataset``); the base half needs nothing beyond the model's inputs. The
    transforms after the repack are shared and applied by ``transform_mixed_takeover_dataset``.
    """
    from openpi.training.mask_acceptance import MixedTakeoverDataset

    (repack,) = base_config.repack_transforms.inputs
    base = TransformedDataset(
        create_torch_dataset(base_config, action_horizon, model_config),
        [_transforms.RepackTransform(repack.structure)],
    )
    takeover, repacked = create_dagger_takeover_dataset(base_config, dagger, action_horizon, model_config)
    logging.info(
        f"DAgger dataset {dagger.repo_id}: {len(takeover.windows)} labelled windows of {len(takeover)} frames, "
        f"each repeated {dagger.repeat} times, next to {len(base)} base windows"
    )
    return MixedTakeoverDataset(base, repacked, takeover.windows, repeat=dagger.repeat)


def transform_mixed_takeover_dataset(
    dataset: Dataset,
    data_config: _config.DataConfig,
    model_action_dim: int,
    *,
    skip_norm_stats: bool = False,
) -> Dataset:
    """The shared transforms of ``data_config`` over the repacked halves, then each sample's own action mask
    padded to the model's action dimension."""
    from openpi.training.mask_acceptance import WithActionMasks

    shared = dataclasses.replace(data_config, repack_transforms=_transforms.Group(inputs=[]))
    transformed = transform_dataset(dataset, shared, skip_norm_stats=skip_norm_stats)
    # The same chain the regular loader applies, fetched once so each row is read and decoded once.
    return WithActionMasks(transformed._transform, dataset, model_action_dim)  # noqa: SLF001


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
    masked: bool = False,
) -> (
    DataLoader[tuple[_model.Observation, _model.Actions]]
    | DataLoader[tuple[_model.Observation, _model.Actions, np.ndarray]]
):
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
        masked: With a DAgger source (``config.dagger``), yield each sample's ``action_mask`` with it.
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        if config.dagger is not None:
            raise ValueError("RLDS data cannot be mixed with a DAgger dataset")
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
        dagger=config.dagger,
        masked=masked,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
    dagger: _config.DaggerSource | None = None,
    masked: bool = False,
) -> (
    DataLoader[tuple[_model.Observation, _model.Actions]]
    | DataLoader[tuple[_model.Observation, _model.Actions, np.ndarray]]
):
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
        dagger: A published DAgger dataset to mix into every batch, each sample with its labels.
        masked: Yield ``(observation, actions, action_mask)``; requires ``dagger``.
    """
    if dagger is not None:
        if framework != "pytorch":
            raise ValueError("DAgger mixed training is PyTorch-only")
        dataset = create_mixed_dagger_dataset(data_config, dagger, action_horizon, model_config)
        dataset = transform_mixed_takeover_dataset(
            dataset, data_config, model_config.action_dim, skip_norm_stats=skip_norm_stats
        )
    else:
        if masked:
            raise ValueError("a masked data loader requires a DAgger source")
        dataset = create_torch_dataset(data_config, action_horizon, model_config)
        dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
                seed=seed,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return (MaskedDataLoaderImpl if masked else DataLoaderImpl)(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
        drop_last: bool = True,
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) == 0 or (drop_last and len(dataset) < local_batch_size):
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches
        self._sampler = sampler
        self._epoch = 0

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=drop_last,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __len__(self) -> int:
        """Number of batches in one complete dataset pass."""
        return len(self._data_loader)

    def set_epoch(self, epoch: int) -> None:
        """Select the starting sampler epoch, including after resume."""
        self._epoch = epoch
        if isinstance(self._sampler, torch.utils.data.distributed.DistributedSampler):
            self._sampler.set_epoch(epoch)

    def __iter__(self):
        num_items = 0
        while True:
            if isinstance(self._sampler, torch.utils.data.distributed.DistributedSampler):
                self._sampler.set_epoch(self._epoch)
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)
            self._epoch += 1


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __len__(self) -> int:
        return len(self._data_loader)

    def set_epoch(self, epoch: int) -> None:
        if isinstance(self._data_loader, TorchDataLoader):
            self._data_loader.set_epoch(epoch)

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]


class MaskedDataLoaderImpl(DataLoaderImpl):
    """A mixed dataset's loader: each sample's labels leave with it, bool[batch, horizon, action_dim]."""

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"], batch["action_mask"]
