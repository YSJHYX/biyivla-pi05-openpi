"""CPU-only feasibility probe. The production trainer does not consume this mask."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi import transforms
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.policies.biyivla_policy import BiyiVLAInputs
from openpi.shared.normalize import NormStats


def label_mask(sources, segment, valid, padded):
    b, h = segment.shape
    mask = np.zeros((b, h, 32), dtype=bool)
    for i, source in enumerate(sources):
        real = ~padded[i]
        if not real.any() or not valid[i, real].all() or np.unique(segment[i, real]).size != 1:
            continue
        if source == "clean_demo":
            mask[i, real, :17] = True
        elif source == "online_takeover":
            mask[i, real, 6:17] = True
    return mask


def action_stats(actions, mask):
    columns = [actions[..., d][mask[..., d]] for d in range(17)]
    if any(not len(x) or not np.isfinite(x).all() for x in columns):
        raise ValueError("missing or invalid fit data")
    return NormStats(
        mean=np.array([x.mean() for x in columns]),
        std=np.array([x.std() for x in columns]),
        q01=np.array([np.quantile(x, 0.01) for x in columns]),
        q99=np.array([np.quantile(x, 0.99) for x in columns]),
    )


class SmallExpert(torch.nn.Module):
    """Use stock flow forward with a deterministic, channel- and time-coupled CPU expert."""

    forward = PI0Pytorch.forward

    def __init__(self, horizon):
        super().__init__()
        self.config = SimpleNamespace(action_horizon=horizon)
        self.action_out_proj = torch.nn.Linear(32, 32)
        layer = SimpleNamespace(self_attn=SimpleNamespace(q_proj=self.action_out_proj))
        self.paligemma_with_expert = SimpleNamespace(
            paligemma=SimpleNamespace(language_model=SimpleNamespace(layers=[layer])), forward=self.expert
        )
        self.eval()

    def _preprocess_observation(self, state, train):
        return None, None, None, None, state

    def embed_prefix(self, *unused):
        return torch.zeros(2, 1, 32), torch.ones(2, 1, dtype=torch.bool), torch.zeros(2, 1)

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


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path_factory.mktemp("local") / "dataset"
    features = {k: {"dtype": "float32", "shape": (17,), "names": None} for k in ("action", "observation.state")}
    writer = LeRobotDataset.create(
        "local/mask-probe", fps=10, root=root, robot_type="fixture", features=features, use_videos=False
    )
    for ep in range(2):
        for step in range(5):
            q = np.arange(17, dtype=np.float32) + step * 0.4 + ep
            writer.add_frame({"action": q.copy(), "observation.state": q + 8, "task": "offline"})
        writer.save_episode()
    ds = LeRobotDataset("local/mask-probe", root=root, delta_timestamps={"action": [0.0, 0.1, 0.2, 0.3]})
    # First row is a complete clean window; last takeover horizon entry is padded.
    rows = [ds[0], ds[7]]
    rgb = np.zeros((3, 8, 8), dtype=np.float32)
    repack = transforms.RepackTransform(
        {
            "images": {"head": "observation.images.head", "wrist": "observation.images.wrist"},
            "state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        }
    )
    mapped = [
        BiyiVLAInputs()(
            repack(dict(r, **{"observation.images.head": rgb, "observation.images.wrist": rgb, "prompt": r["task"]}))
        )
        for r in rows
    ]
    pad = np.stack([r["action_is_pad"].numpy() for r in rows])
    mask = label_mask(["clean_demo", "online_takeover"], np.zeros((2, 4)), np.ones((2, 4), bool), pad)
    assert pad.tolist() == [[False] * 4, [False, False, False, True]]
    return np.stack([r["actions"] for r in mapped]), np.stack([r["state"] for r in mapped]), mask


def run(actions, states, mask, stats, *, stock=False):
    state_stats = NormStats(
        mean=states.mean(axis=0),
        std=states.std(axis=0),
        q01=np.quantile(states, 0.01, axis=0),
        q99=np.quantile(states, 0.99, axis=0),
    )
    normalizer = transforms.Normalize({"actions": stats, "state": state_stats}, use_quantiles=True)
    data = transforms.PadStatesAndActions(32)(normalizer({"state": states.copy(), "actions": actions.copy()}))
    torch.manual_seed(84)
    model = SmallExpert(4)
    y = torch.tensor(data["actions"], dtype=torch.float32)
    state = torch.tensor(data["state"], dtype=torch.float32)
    np.testing.assert_allclose(state[:, :6], normalizer({"state": states})["state"][:, :6], rtol=1e-6)
    used = torch.from_numpy(mask)
    noise = torch.randn_like(y)
    # A masked coordinate supplies only sample-independent noise to the model.
    safe_input = y if stock else torch.where(used, y, noise)
    per_coordinate = model(state, safe_input, noise=noise, time=torch.tensor([0.2, 0.65]))
    if not used.any():
        raise ValueError("no authorized labels")
    loss = per_coordinate.mean() if stock else per_coordinate[used].mean()
    gradients = torch.autograd.grad(loss, tuple(model.parameters()))
    return loss.detach(), torch.cat([g.flatten() for g in gradients]), model.x_t


def test_no_arm_leakage_in_stats_input_loss_or_gradient(sample):
    y, state, mask = sample
    changed = y.copy()
    changed[1, :, :6] += 1000
    changed[1, -1, :] -= 3000
    a, b = action_stats(y, mask), action_stats(changed, mask)
    for key in ("mean", "std", "q01", "q99"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    before, after = run(y, state, mask, a), run(changed, state, mask, b)
    assert all(torch.equal(x, z) for x, z in zip(before, after, strict=True))


@pytest.mark.parametrize(("episode", "dimension"), [(0, 0), (1, 6)])
def test_valid_labels_change_gradient(sample, episode, dimension):
    y, state, mask = sample
    stats = action_stats(y, mask)
    changed = y.copy()
    changed[episode, 0, dimension] += 5
    a, b = run(y, state, mask, stats), run(changed, state, mask, stats)
    assert all(not torch.equal(x, z) for x, z in zip(a, b, strict=True))


def test_windows_and_padding():
    segment = np.array([[1, 2, 2], [1, 1, 1], [2, 2, 2], [3, 3, 3]])
    valid = np.ones((4, 3), bool)
    valid[1, 1] = False
    padded = np.zeros_like(valid)
    padded[2, -1] = True
    m = label_mask(["clean_demo", "online_takeover", "online_takeover", "unknown"], segment, valid, padded)
    assert not m[[0, 1, 3]].any()
    assert not m[2, -1].any()
    assert m[2, :2, 6:17].all()
    assert m.sum() == 22


def test_stock_unmasked_path_leaks_takeover_arm(sample):
    from openpi.shared.normalize import RunningStats

    y, state, mask = sample
    changed = y.copy()
    changed[1, :, :6] += 20.0
    original_stats, changed_stats = RunningStats(), RunningStats()
    original_stats.update(y)
    changed_stats.update(changed)
    assert not np.array_equal(original_stats.get_statistics().mean, changed_stats.get_statistics().mean)
    stats = action_stats(y, mask)
    before, after = run(y, state, mask, stats, stock=True), run(changed, state, mask, stats, stock=True)
    assert all(not torch.equal(x, z) for x, z in zip(before, after, strict=True))
