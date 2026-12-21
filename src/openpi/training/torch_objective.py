"""Stage-1 reduction with a masked path: explicit CPU-only offline acceptance, or real-robot DAgger training."""

import torch

ARM_DIMS = 6  # the policy's; a takeover never labels them
PHYSICAL_DIMS = 17  # the robot's joints
MODEL_DIMS = 32  # what the model is padded up to


def _refuse(condition, message):
    if condition:
        raise ValueError(message)


def stage1_loss(
    model,
    observation,
    actions,
    *,
    mask=None,
    noise=None,
    time=None,
    offline_acceptance=False,
    masked_training=False,
    details=None,
):
    """The Stage-1 objective. Without labels it is the mean over every element of the [B,H,32] loss,
    the padding dimensions training pads the 17 physical ones up to included. With labels it is the
    mean over the labelled elements only; a clean demonstration is labelled on every element, so on
    its own it gives exactly the unmasked mean. ``details``, a dict, receives how much of a labelled
    step each source carried: every labelled element weighs one, nothing is re-weighted.

    Who is responsible for what, so that none of them relies on another being right:

    * the loader builds each sample's labels -- a clean demonstration on every element of every step,
      a takeover on the hand joints its correction recorded -- and never puts a takeover window without
      a label into a batch;
    * the preflight checks the dataset a takeover was read from, record by record;
    * this objective checks what reaches it: the labels themselves (which source a row is, is read from
      them), and that a takeover row's model padding is the zeros it must be. A batch that breaks one of
      these is refused here, whatever made it: the arm's command in a takeover row is the policy's, and
      is never taken for an expert label because something upstream was wrong.
    """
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
    _refuse(
        mask.dtype != torch.bool
        or mask.ndim != 3
        or mask.shape[-1] != MODEL_DIMS
        or mask.shape != actions.shape
        or min(mask.shape[:2]) == 0,
        "expected a bool[B,H,32] mask shaped like the actions",
    )
    _refuse(not mask.any(), "no labels")
    # A model that says which horizon it was configured for gets labels of that horizon and no other.
    horizon = getattr(getattr(model, "module", model), "config", None)
    horizon = getattr(horizon, "action_horizon", None)
    _refuse(
        type(horizon) is int and mask.shape[1] != horizon,
        f"the labels' horizon {mask.shape[1]} is not the model's {horizon}",
    )
    # What a step labels says which source its row is. The model's padding dimensions -- the 15 the 17
    # physical ones are padded up to, in training without labels and at inference alike -- are labelled
    # on a whole step or on none, and a step that labels them labels every physical dimension too: half
    # a step is neither source.
    padding_labelled = mask[..., PHYSICAL_DIMS:]
    _refuse(
        (padding_labelled.any(dim=-1) != padding_labelled.all(dim=-1)).any(),
        "a step labels every padding dimension or none",
    )
    whole = padding_labelled.all(dim=-1)  # [B,H]: a step labelled on every dimension
    _refuse(
        (whole & ~mask[..., :PHYSICAL_DIMS].all(dim=-1)).any(),
        "a step that labels the padding dimensions labels every physical dimension too",
    )
    # A row is one source on every step, the steps an episode's end clamps included. A clean demonstration
    # is expert on every element of every step, a takeover on hand joints on its real steps and on nothing
    # on its clamped steps.
    clean = whole.all(dim=-1)  # [B]
    takeover = ~whole.any(dim=-1)
    _refuse(
        not (clean | takeover).all(),
        "a row is a clean demonstration on every step or a takeover on every step; a clean row is never labelled on some steps only",
    )
    _refuse(clean.any() and not mask[clean].all(), "a clean demonstration labels every element of every step")
    if takeover.any():
        takeover_labels, takeover_actions = mask[takeover], actions[takeover]
        _refuse(
            takeover_labels[..., :ARM_DIMS].any(),
            "a takeover never labels the arm: its command in a takeover row is the policy's, not an expert's",
        )
        _refuse(
            not takeover_labels.any(dim=(1, 2)).all(),
            "a takeover window without a label; no reader puts one into a batch",
        )
        # A takeover row's model padding is neither a label nor a record: the zeros the model is given in
        # training without labels and at inference. A value there would reach the model's input and,
        # through it, every joint; such a row is refused, never quietly put right.
        _refuse(
            (takeover_actions[..., PHYSICAL_DIMS:] != 0).any(),
            "a takeover row's padding dimensions must be zero",
        )
    if noise is None or time is None or noise.shape != actions.shape:
        raise ValueError("fixed noise and time required")
    if not torch.isfinite(actions[mask]).all() or not torch.isfinite(noise).all():
        raise ValueError("nonfinite authorized labels or noise")
    # A record that is no label never enters the flow target or x_t. Its model input is noise that
    # does not depend on the sample, never a fabricated expert arm target. The dimensions the model
    # pads the 17 physical ones up to keep their zeros, in training without labels and at inference.
    padding = torch.ones_like(mask)
    padding[..., :PHYSICAL_DIMS] = False
    safe_actions = torch.where(mask | padding, actions, noise)
    losses = model(observation, safe_actions, noise=noise, time=time)
    if not isinstance(losses, torch.Tensor) or losses.shape != mask.shape:
        raise ValueError("unreduced [B,H,32] loss required")
    valid = losses[mask]
    if not torch.isfinite(valid).all():
        raise ValueError("nonfinite authorized loss")
    if details is not None:
        # Which source a row is, read from its labels: a clean demonstration labels the padding
        # dimensions of every step, a takeover row none.
        on_clean, on_takeover = mask & clean[:, None, None], mask & takeover[:, None, None]
        clean_elements, takeover_elements = int(on_clean.sum()), int(on_takeover.sum())
        # One read for both sources: each source's loss is the mean over its own labelled elements.
        sums = torch.stack((losses[on_clean].sum(), losses[on_takeover].sum())).tolist()
        # What each source contributed to this batch's loss, which is the mean over the labelled
        # elements of both: the contributions add up to the loss.
        total = clean_elements + takeover_elements
        takeover_steps = int(mask[takeover].any(dim=-1).sum()) if takeover.any() else 0
        # The steps a takeover window gained at its episode's end carry no label.
        takeover_padding = int(takeover.sum()) * actions.shape[1] - takeover_steps
        details.update(
            clean_demo_elements=clean_elements,
            online_takeover_elements=takeover_elements,
            clean_demo_loss=sums[0] / clean_elements if clean_elements else None,
            online_takeover_loss=sums[1] / takeover_elements if takeover_elements else None,
            clean_demo_contribution=sums[0] / total,
            online_takeover_contribution=sums[1] / total,
            clean_demo_windows=int(clean.sum()),
            online_takeover_windows=int(takeover.sum()),
            clean_demo_timesteps=int(mask[clean].any(dim=-1).sum()) if clean.any() else 0,
            online_takeover_timesteps=takeover_steps,
            online_takeover_padding_steps=takeover_padding,
        )
    return valid.sum() / mask.sum()
