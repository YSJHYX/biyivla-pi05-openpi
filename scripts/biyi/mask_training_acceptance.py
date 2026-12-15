"""CPU-only one-pass acceptance of the actual Stage-1 loader and flow objective.

No optimizer is constructed. No checkpoint is loaded, updated or written.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace

import numpy as np
import torch

from openpi import transforms
from openpi.models import model as model_types
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.policies.biyivla_policy import BiyiVLAInputs
from openpi.shared import normalize
from openpi.training import config
from openpi.training import data_loader
from openpi.training.mask_acceptance import OfflineMaskAcceptance
from openpi.training.mask_acceptance import masked_statistics
from openpi.training.torch_objective import stage1_loss


class CPUExpert(torch.nn.Module):
    forward = PI0Pytorch.forward

    def __init__(self, horizon):
        super().__init__()
        self.config = SimpleNamespace(action_horizon=horizon)
        self.action_out_proj = torch.nn.Linear(32, 32)
        layer = SimpleNamespace(self_attn=SimpleNamespace(q_proj=self.action_out_proj))
        self.paligemma_with_expert = SimpleNamespace(
            paligemma=SimpleNamespace(language_model=SimpleNamespace(layers=[layer])), forward=self.expert
        )
        self.last_state = None

    def _preprocess_observation(self, observation, train):
        self.last_state = observation.state
        return None, None, None, None, observation.state

    def embed_prefix(self, *unused):
        batch = len(self.last_state)
        return torch.zeros(batch, 1, 32), torch.ones(batch, 1, dtype=torch.bool), torch.zeros(batch, 1)

    def embed_suffix(self, state, x, time):
        self.x_t = x.detach().clone()
        return x + state[:, None], torch.ones_like(x[..., 0], dtype=torch.bool), torch.ones_like(x[..., 0]), None

    def expert(self, inputs_embeds, **unused):
        x = inputs_embeds[1]
        return (None, x + x.mean(dim=1, keepdim=True)), None

    def _prepare_attention_masks_4d(self, mask):
        return mask[:, None]

    def _apply_checkpoint(self, fn, *args):
        return fn(*args)


def fixed_stats(directory):
    directory = Path(directory)
    norm = normalize.NormStats(mean=np.zeros(17), std=np.ones(17), q01=np.arange(17) - 10.0, q99=np.arange(17) + 10.0)
    normalize.save(directory, {"state": norm, "actions": norm})
    return normalize.load(directory), hashlib.sha256((directory / "norm_stats.json").read_bytes()).hexdigest()


def data_config(root, repo_id, stats):
    return config.DataConfig(
        repo_id=repo_id,
        local_root=str(root),
        norm_stats=stats,
        use_quantile_norm=True,
        action_sequence_keys=("action",),
        prompt_from_task=True,
        repack_transforms=transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "images": {"head": "observation.images.head", "wrist": "observation.images.wrist"},
                        "state": "observation.state",
                        "actions": "action",
                        "prompt": "task",
                    }
                )
            ]
        ),
        data_transforms=transforms.Group(inputs=[BiyiVLAInputs()]),
        model_transforms=transforms.Group(inputs=[transforms.PadStatesAndActions(32)]),
    )


def clean_fixture(root):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    features = {key: {"dtype": "float32", "shape": (17,), "names": [key]} for key in ("action", "observation.state")}
    for key in ("head", "wrist"):
        features["observation.images." + key] = {"dtype": "image", "shape": (8, 8, 3), "names": ["h", "w", "c"]}
    writer = LeRobotDataset.create(
        "local/clean-mask-acceptance", root=root, fps=30, robot_type="synthetic", features=features, use_videos=False
    )
    for i in range(6):
        values = np.arange(17, dtype=np.float32) + i * 0.2
        image = np.full((8, 8, 3), 25 + i, dtype=np.uint8)
        writer.add_frame(
            {
                "action": values,
                "observation.state": values + 2,
                "observation.images.head": image,
                "observation.images.wrist": image.copy(),
                "task": "synthetic clean demo",
            }
        )
    writer.save_episode()
    (root / "acceptance_source.json").write_text(
        json.dumps({"episode_source": "clean_demo", "simulation": True, "training_ready": False})
    )
    return root


def load_clean(root, horizon, stats):
    meta = json.loads((Path(root) / "acceptance_source.json").read_text())
    if meta != {"episode_source": "clean_demo", "simulation": True, "training_ready": False}:
        raise ValueError("explicit non-training clean fixture required")
    cfg = data_config(root, "local/clean-mask-acceptance", stats)
    return cfg, data_loader.create_torch_dataset(cfg, horizon, None)


def load_takeover(artifact, de_root, horizon, stats):
    ctx = OfflineMaskAcceptance(Path(artifact), Path(de_root), enabled=True)
    cfg = data_config(Path(artifact) / "dataset", "local/g7-hand-only-inspection", stats)
    return cfg, data_loader.create_torch_dataset(cfg, horizon, None, offline_mask_acceptance=ctx)


def make_batch(cfg, dataset, indices, horizon, source, *, perturb=None):
    raw = []
    for index in indices:
        row = dict(dataset[index])
        if perturb is not None:
            row["action"] = row["action"].clone()
            perturb(row["action"])
        pad = row.get("action_is_pad", row.get("recorded_action_is_pad")).numpy()
        if source == "clean_demo":
            mask = np.broadcast_to((~pad)[:, None], (horizon, 17)).copy()
        else:
            mask = row["action_mask"].numpy().copy()
            if mask[:, :6].any():
                raise ValueError("policy arm labels prohibited")
        row["acceptance_physical_mask"] = mask
        raw.append(row)

    class Rows:
        def __len__(self):
            return len(raw)

        def __getitem__(self, index):
            return raw[index]

    transformed = data_loader.transform_dataset(Rows(), cfg)

    class WithMask:
        def __len__(self):
            return len(raw)

        def __getitem__(self, index):
            item = transformed[index]
            mask = np.zeros((horizon, 32), dtype=bool)
            mask[:, :17] = raw[index]["acceptance_physical_mask"]
            return dict(item, action_mask=mask)

    loader = data_loader.TorchDataLoader(
        WithMask(), local_batch_size=len(indices), num_batches=1, num_workers=0, shuffle=False, framework="pytorch"
    )
    batch = next(iter(loader))
    observation = model_types.Observation.from_dict(batch)
    return SimpleNamespace(
        observation=observation,
        actions=batch["actions"].float(),
        mask=batch["action_mask"],
        source=source,
        raw_actions=np.stack([r["action"].numpy() for r in raw]),
        statistics=masked_statistics(
            np.stack([r["action"].numpy() for r in raw]), np.stack([r["acceptance_physical_mask"] for r in raw])
        ),
    )


def run_once(batch):
    torch.manual_seed(1984)
    model = CPUExpert(batch.actions.shape[1])
    weights = [value.detach().clone() for value in model.parameters()]
    noise = torch.randn_like(batch.actions)
    time = torch.linspace(0.2, 0.7, len(batch.actions))
    loss = stage1_loss(
        model, batch.observation, batch.actions, mask=batch.mask, noise=noise, time=time, offline_acceptance=True
    )
    loss.backward()
    gradients = torch.cat([p.grad.flatten() for p in model.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(weights, model.parameters(), strict=True))
    return loss.detach(), gradients, model.x_t, model.last_state.detach().clone()


def verify(cfg, dataset, indices, horizon, source):
    baseline = make_batch(cfg, dataset, indices, horizon, source)

    def change_arm(action):
        action[:, :6] += 1000

    changed = make_batch(cfg, dataset, indices, horizon, source, perturb=change_arm)
    before, after = run_once(baseline), run_once(changed)
    if source == "online_takeover":
        assert baseline.statistics == changed.statistics
        assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
        # Exactly the authorized per-step labels, never hard-coded all-hand labels.
        active = int(torch.nonzero(baseline.mask[0, 0])[0])
    else:
        assert not torch.equal(before[0], after[0])
        assert not torch.equal(before[1], after[1])
        active = 0

    def change_expert(action):
        action[0, active] += 3

    corrected = make_batch(cfg, dataset, indices, horizon, source, perturb=change_expert)
    expert = run_once(corrected)
    assert not torch.equal(before[0], expert[0])
    assert not torch.equal(before[1], expert[1])
    assert not torch.equal(before[2], expert[2])
    assert torch.equal(before[3], after[3])
    return {
        "source": source,
        "mask_shape": list(baseline.mask.shape),
        "valid_elements": int(baseline.mask.sum()),
        "recorded_arm_invariance": source == "online_takeover",
        "expert_change_affects_loss_gradient": True,
        "arm_observation_preserved": True,
        "optimizer_steps": 0,
        "weight_writes": 0,
        "loss": float(before[0]),
        "gradient_norm": float(torch.linalg.vector_norm(before[1])),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--takeover-artifact", type=Path, required=True)
    parser.add_argument("--data-engineering-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("acceptance output must be new")
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")

    def no_network(*a, **kw):
        raise RuntimeError("network prohibited during offline mask acceptance")

    socket.socket.connect = no_network
    torch.set_num_threads(2)
    args.output.mkdir(parents=True)
    stats, sha = fixed_stats(args.output / "stats")
    clean = clean_fixture(args.output / "clean")
    cfg, ds = load_clean(clean, 4, stats)
    results = [verify(cfg, ds, [0, 5], 4, "clean_demo")]
    cfg, ds = load_takeover(args.takeover_artifact, args.data_engineering_root, 4, stats)
    results.append(verify(cfg, ds, [0, len(ds) - 1], 4, "online_takeover"))
    report = {
        "status": "PASS",
        "synthetic": True,
        "training_ready": False,
        "statistics_source": "fixed_synthetic_quantiles_v1",
        "statistics_sha256": sha,
        "batches": results,
        "model": "CPU expert using actual PI0Pytorch.forward",
        "full_pretrained_model": False,
        "optimizer_steps": 0,
        "weight_writes": 0,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
