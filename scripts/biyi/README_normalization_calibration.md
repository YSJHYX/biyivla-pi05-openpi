# Full-trajectory Biyi normalization calibration

This opt-in policy keeps the complete initial/manual, locked-task and return/manual
trajectory. Physical 17D radians, action signs, horizon 50, padding, tokenizer,
model and flow-matching loss are unchanged. No target clipping or zeroing is used.

Stock histogram quantiles are computed on the same episode-clamped windows and
batch boundaries as before, including the final incomplete batch. `state` and
`actions` have separate extrema. A dimension is calibrated if its quantile span
is below its configured minimum or its valid train extrema normalize beyond the
configured amplitude. The default 0.2 rad / 3.0 values are explicit task settings;
3.0 triggers expansion, **not clipping**. Triggered bounds enclose both the original
quantiles and full train extrema, then expand symmetrically if needed. Other
bounds and all measured means/stds remain unchanged. The stock affine inverse is
therefore still exact up to floating-point error, including valid rare hand motion.

The policy is `biyi_fulltraj_v1`. Configure it explicitly for the new run:

```bash
export BIYI_NORM_CALIBRATION=biyi_fulltraj_v1
export BIYI_NORM_CALIBRATION_CONFIG="$PWD/scripts/biyi/configs/task1_normcal_v1.json"
export BIYI_ASSETS_BASE_DIR=/root/autodl-tmp/biyivla/assets/task1_split_927df29_normcal_v1
export BIYI_WANDB_PROJECT=MotorPlacing
# Retain the existing three-epoch/validation/early-stop/optimizer configuration.
# Use a new experiment identity, never resume an old optimizer with new stats.
export BIYI_EXP_NAME=pi05_biyi_task1_bs16_ep3_es_normcal_v1
```

Both `compute_stage1_norm_stats` and its numeric-only entry accept `--calibrate`
and `--calibration-config PATH`; the environment above enables the same helper.
`min_span` accepts a scalar or independent scalar/17-element arrays for each of
`state` and `actions`. The amplitude threshold must be finite and >= 1. Calibration
requires a new assets directory. Legacy defaults remain stock, without markers.

The numeric entry also accepts an explicit `frozen_local_derived` inventory: each
file's size/SHA256 must match the existing derived `dataset_lock.json`, whose hash
is pinned by `dataset_lock_sha256`. This is not represented as an unmodified HF
snapshot. Dataset revision/recipe/count/index checks remain enforced.

New assets contain `raw_norm_stats.json`, effective `norm_stats.json`,
`normalization_calibration.json`, `numeric_stats_source.json` and the normal train
stats manifest. The effective file carries a marker pinning all three sidecars.
The audit pins the numeric payload rather than its own containing file, avoiding
hash cycles. Effective q01/q99 fields mean affine bounds, not empirical quantiles.

Loading, preflight, checkpoint saving, offline sealing/packing, backup/restore and
policy loading validate and transport these exact bytes. An expected calibrated
policy refuses legacy or missing/corrupt assets. Inference cannot silently replace
calibrated checkpoint statistics with another numeric payload. Legacy checkpoints
retain their prior semantics. No cloud upload or training is triggered by an audit.

After fitting only train, verify both complete splits without refitting val:

```bash
python -m scripts.biyi.audit_normalization \
  --train /root/autodl-tmp/BiyiVLA_task1_split_927df29/train \
  --val /root/autodl-tmp/BiyiVLA_task1_split_927df29/val \
  --assets "$BIYI_ASSETS_BASE_DIR/pi05_biyi_stage1/biyi_stage1" \
  --output /root/autodl-tmp/biyivla/logs/normcal_v1/full_audit.json
```

The audit verifies frozen file checksums before and after, all frame indices,
unclipped train amplitudes and actual Normalize/Unnormalize float32 round trips.
Val excursions and locations are reported, never used to expand the bounds.
Analytic target-energy diagnostics are explicitly not model loss or gradients.
An independent 3–5 step real-model GPU smoke is still needed; CPU tests do not
establish model/GPU fit, optimizer stability or robot-task success.
