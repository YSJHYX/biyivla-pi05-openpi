"""Stage-1 reduction with an explicit CPU-only offline mask acceptance path."""

import torch


def stage1_loss(model, observation, actions, *, mask=None, noise=None, time=None, offline_acceptance=False):
    if mask is None:
        if offline_acceptance:
            raise ValueError("offline mask acceptance requires explicit labels")
        losses = model(observation, actions)
        if isinstance(losses, list | tuple):
            losses = torch.stack(losses)
        elif not isinstance(losses, torch.Tensor):
            losses = torch.tensor(losses, device=actions.device, dtype=torch.float32)
        return losses.mean()
    if (
        not offline_acceptance
        or actions.device.type != "cpu"
        or any(p.device.type != "cpu" for p in model.parameters())
    ):
        raise ValueError("masked objective is restricted to explicit CPU acceptance")
    if mask.dtype != torch.bool or mask.shape != actions.shape or mask.ndim != 3 or mask.shape[-1] != 32:
        raise ValueError("expected bool[B,H,32] mask")
    if mask[..., 17:].any() or not mask.any():
        raise ValueError("no valid physical labels or supervised padding")
    if noise is None or time is None or noise.shape != actions.shape:
        raise ValueError("fixed noise and time required")
    if not torch.isfinite(actions[mask]).all() or not torch.isfinite(noise).all():
        raise ValueError("nonfinite authorized labels or noise")
    # A masked record never enters either flow target or x_t. Its model input is
    # sample-independent fixed noise, never a fabricated expert arm target.
    safe_actions = torch.where(mask, actions, noise)
    losses = model(observation, safe_actions, noise=noise, time=time)
    if not isinstance(losses, torch.Tensor) or losses.shape != mask.shape:
        raise ValueError("unreduced [B,H,32] loss required")
    valid = losses[mask]
    if not torch.isfinite(valid).all():
        raise ValueError("nonfinite authorized loss")
    return valid.sum() / mask.sum()
