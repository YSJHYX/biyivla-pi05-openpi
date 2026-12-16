"""Stage-1 reduction with a masked path: explicit CPU-only offline acceptance, or real-robot DAgger training."""

import torch


def stage1_loss(
    model, observation, actions, *, mask=None, noise=None, time=None, offline_acceptance=False, masked_training=False
):
    if mask is None:
        if offline_acceptance:
            raise ValueError("offline mask acceptance requires explicit labels")
        if masked_training:
            raise ValueError("DAgger training requires explicit labels")
        losses = model(observation, actions)
        if isinstance(losses, list | tuple):
            losses = torch.stack(losses)
        elif not isinstance(losses, torch.Tensor):
            losses = torch.tensor(losses, device=actions.device, dtype=torch.float32)
        return losses.mean()
    if not offline_acceptance and not masked_training:
        raise ValueError("masked objective requires explicit CPU acceptance or DAgger training")
    if not masked_training and (
        actions.device.type != "cpu" or any(p.device.type != "cpu" for p in model.parameters())
    ):
        raise ValueError("masked objective is restricted to explicit CPU acceptance")
    if mask.dtype != torch.bool or mask.shape != actions.shape or mask.ndim != 3 or mask.shape[-1] != 32:
        raise ValueError("expected bool[B,H,32] mask")
    if mask[..., 17:].any() or not mask.any():
        raise ValueError("no labels, or labels beyond the 17 physical action dimensions")
    if noise is None or time is None or noise.shape != actions.shape:
        raise ValueError("fixed noise and time required")
    if not torch.isfinite(actions[mask]).all() or not torch.isfinite(noise).all():
        raise ValueError("nonfinite authorized labels or noise")
    # A record that is no label never enters the flow target or x_t. Its model input is noise that
    # does not depend on the sample, never a fabricated expert arm target. The dimensions the model
    # pads the 17 physical ones up to keep their zeros, in training without labels and at inference.
    padding = torch.ones_like(mask)
    padding[..., :17] = False
    safe_actions = torch.where(mask | padding, actions, noise)
    losses = model(observation, safe_actions, noise=noise, time=time)
    if not isinstance(losses, torch.Tensor) or losses.shape != mask.shape:
        raise ValueError("unreduced [B,H,32] loss required")
    valid = losses[mask]
    if not torch.isfinite(valid).all():
        raise ValueError("nonfinite authorized loss")
    return valid.sum() / mask.sum()
