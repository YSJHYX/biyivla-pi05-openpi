# Portable stock PyTorch π0.5 formal training

For the historical corrected 117-episode / 77,975-frame snapshot, see
[README_stage1_117ep.md](README_stage1_117ep.md). New formal runs read their
episode count and frame count from the supplied dataset, rather than requiring
100/117 episodes or a fixed 77,975 frames. Historical recipe JSON files remain
unchanged as records of their original experiments.

`biyivla-pi05-openpi` remains the only training code repository. AutoDL, Colab,
local servers and other GPU hosts use the same `train_pi05_stage1.sh` launcher,
`pi05_biyi_stage1` configuration and `scripts/train_pytorch.py`. There is no
platform-specific trainer. AHFE/LoRA, model, optimizer and LR recipe are unchanged.
Keep the Python 3.11 / `uv sync --frozen` runtime and existing Transformers
replacement setup from `README_stage1.md`; do not regenerate `uv.lock` per platform.

## Three storage layers

1. GitHub: code, versioned recipe, tests and storage tools; no weights/data/secrets.
2. Operator-declared persistent disk, or a runtime disk plus independent persistent
   backup: complete model + optimizer + metadata + norm stats + run manifest and
   W&B ID. Dataset revision, source Git commit, base weights, norm stats and lockfile
   hashes remain traceable. No automatic checkpoint pruning is added.
3. Private **Model** repo `PPPPPilot/BiyiVLA-pi05-checkpoints`: accepted inference
   releases via the existing explicit `checkpoint_store pack/verify/upload` gate;
   full optimizer resume bundles only when requested. Smoke checkpoints never
   qualify as formal archives. Synchronous durability backups do not upload to HF
   and do not assert inference/model-quality acceptance.

A directory name cannot prove durability. The operator must verify that the
chosen disk/mount survives runtime loss, that it has sufficient quota, and that
it is independent of a temporary VM's lifetime. `BIYI_STORAGE_MODE` is an explicit
operator declaration. The gate checks path separation, write/read/copy checksums,
file flushes and the destination filesystem device identity during the run.
Unmount/change failures stop saving rather than silently accepting an unverified
backup. It cannot prove provider retention, available future quota or recovery
from deletion of the persistent service itself.

## Common configuration

All paths must be absolute and outside the Git checkout. These are examples:
replace the mount paths and the dataset commit with actual verified values.
There is no required `/root/autodl-tmp` or `/data` path.

```bash
export BIYI_PYTHON="$PWD/.venv/bin/python"   # or the frozen environment's interpreter
export BIYI_RUN_ROOT=/mnt/persistent/biyivla
export BIYI_PERSISTENT_ROOT="$BIYI_RUN_ROOT" # checkpoint_store freeze/download/restore CLI
export BIYI_STORAGE_MODE=persistent
export BIYI_DATASET_REVISION=REPLACE_WITH_FULL_40_CHARACTER_DATASET_COMMIT
export BIYI_DATASET_REPO_ID=PPPPPilot/BiyiVLA
export BIYI_DATASET_LOCAL_ROOT="$BIYI_RUN_ROOT/datasets/$BIYI_DATASET_REVISION"
export BIYI_TRAIN_EPISODES="$(seq -s, 0 99)"
export BIYI_BASE_CHECKPOINT_DIR=/mnt/persistent/base/pi05_base_pytorch
export BIYI_ASSETS_BASE_DIR="$BIYI_RUN_ROOT/assets"
export BIYI_CHECKPOINT_BASE_DIR="$BIYI_RUN_ROOT/checkpoints"
export BIYI_FORMAL_RECIPE="$PWD/scripts/biyi/configs/pi05_biyi_100ep_fft_v1.json"
export BIYI_EXP_NAME=pi05_biyi_100ep_fft_v1
export BIYI_NUM_GPUS=1
export BIYI_BATCH_SIZE=1
export BIYI_NUM_WORKERS=0
export BIYI_NUM_TRAIN_STEPS=10000
export BIYI_SAVE_INTERVAL=1000
```

Freeze the immutable dataset and compute train-only stats using
`README_checkpoint_storage.md` (`freeze-dataset`, then `compute-stats`). Do not
reuse the five-episode smoke revision or its norm stats. Frozen dataset checksums
and the stats fingerprint must pass before training. Authenticate HF and W&B
interactively in the target environment; never put tokens in Git/config files.

`BIYI_NUM_GPUS=auto` selects all GPUs visible to the configured interpreter,
including `CUDA_VISIBLE_DEVICES` restrictions. A positive explicit count selects
that many visible devices; execution rejects unavailable counts. Global batch
must be positive and divisible by that count. One GPU uses direct Python; N GPUs
use the same interpreter's `torch.distributed.run` (torchrun DDP). Optional
`BIYI_TORCHRUN` retains the existing executable override. Dry-runs require an
explicit count and never import torch, probe CUDA, create directories, authenticate
or launch training.

## Actual hardware memory smoke is mandatory

Prefer trying an A100 **80 GB** if the provider offers it; this is a candidate,
not a verified fit or a Colab entitlement promise. A100 40 GB, L4 and T4 have
substantially different capacity. Use the actual allocated hardware and run the
same GPU count, global batch, dataset, stats and committed source as the formal
run. The stock FFT optimizer state must materialize before accepting memory fit.

The following commands are instructions for the GPU host; they were not run by
this code change:

```bash
# CPU-only command preview first:
bash scripts/biyi/train_pi05_stage1.sh train --dry-run

# 3-step stock forward/backward/optimizer/save smoke; W&B disabled, separate run:
BIYI_EXP_NAME=gpu_memory_smoke_v1 BIYI_NUM_TRAIN_STEPS=3 \
  BIYI_SAVE_INTERVAL=2 bash scripts/biyi/train_pi05_stage1.sh gpu-smoke
export BIYI_MEMORY_SMOKE_RUN_DIR="$BIYI_CHECKPOINT_BASE_DIR/pi05_biyi_stage1/gpu_memory_smoke_v1"

# Inspects actual per-rank completed memory receipts, storage, data, stats, base,
# effective schedule and HF/W&B authentication; does not start training:
bash scripts/biyi/train_pi05_stage1.sh preflight

# Only after the above succeeds, explicitly launch formal training:
bash scripts/biyi/train_pi05_stage1.sh train
# Same committed recipe/provenance and existing W&B ID:
BIYI_RESUME=1 bash scripts/biyi/train_pi05_stage1.sh train
```

`gpu-smoke` is a generic 2–10 step profile, not a Colab trainer. Existing
`local-smoke` and `h20-smoke` profiles remain available. A successful smoke writes
`memory_smoke_rank<N>.json` for every rank with actual GPU name, total memory,
peak allocated/reserved memory and completed steps. Formal preflight requires
matching batch/count/source/data/stats and hardware; a log assertion or a hand-set
"passed" variable is insufficient. Receipts are local operational evidence, not
HF release acceptance or tamper-proof attestations. A different GPU type, batch,
code commit, dataset or norm stats requires another smoke. A short smoke does
not guarantee a long run's memory or storage headroom.

The direct module remains supported and shares the same launcher and I/O gate:

```bash
"$BIYI_PYTHON" -m scripts.biyi.train_pi05_100ep plan
"$BIYI_PYTHON" -m scripts.biyi.train_pi05_100ep preflight
"$BIYI_PYTHON" -m scripts.biyi.train_pi05_100ep train --resume
```

The direct module defaults to the versioned recipe and root layout. Use
`--from-stage1-env` to honor the shell path/recipe environment overrides, or
`--recipe`, `--num-gpus`, `--batch-size` for explicit choices. The shell passes
`--from-stage1-env` automatically for formal recipe/name runs. Effective settings
are frozen in `run_manifest.json`; changing them on resume is rejected. Keep the
same source commit, GPU count and global batch when continuing the same run.
A deliberate new recipe/experiment is needed for other settings. Stock resume
restores weights, optimizer and global step, but does not save RNG/DataLoader
position; continuation is not promised to be bitwise identical.

Generic older Stage-1 datasets may still use `train` without a formal recipe;
100-episode runs are required to use the strict formal lifecycle. Generic formal
runs also require immutable dataset revision/file-lock provenance, a memory smoke
and durable storage, and cannot be uploaded as accepted 100-episode releases.

## Temporary runtime plus durable backups (including optional Colab)

On a temporary VM, keep datasets, assets and training checkpoints on fast local
storage if desired. Declare a separately mounted persistent destination:

```bash
export BIYI_STORAGE_MODE=backup
export BIYI_RUN_ROOT=/content/biyivla-runtime  # example temporary location
export BIYI_DATASET_LOCAL_ROOT="$BIYI_RUN_ROOT/datasets/$BIYI_DATASET_REVISION"
export BIYI_ASSETS_BASE_DIR="$BIYI_RUN_ROOT/assets"
export BIYI_CHECKPOINT_BASE_DIR="$BIYI_RUN_ROOT/checkpoints"
export BIYI_BACKUP_ROOT=/content/drive/MyDrive/BiyiVLA-resume-backups
# BIYI_PERSISTENT_ROOT remains the real persistent root for checkpoint_store CLI.
```

Mount Drive yourself before using that example; an ordinary directory named
`/content/drive` is rejected. `/content`, `/tmp` and shared-memory paths alone do
not satisfy persistence. Prepare/freeze the dataset on the persistent root, then
copy the full frozen dataset (including `dataset_lock.json`) to the runtime root.
Recompute stats for the new local path, or use the existing verified bundle
restore procedure that rebinds only the local stats fingerprint path.

Every completed stock save invokes synchronous allowlisted backup, hashes the
copy and reads it back before returning success. Backups include optimizer and
metadata even before inference acceptance, since a temporary runtime can vanish
at any time. A failed/full/disconnected destination propagates an error to the
trainer (torchrun terminates sibling ranks); published backups are immutable.
The interval bounds possible lost work: only a **verified completed backup** is
recoverable after abrupt runtime loss. Unsaved steps and interrupted copies can
be lost. DDP backup waits use a default 3600-second process-group timeout; optional
`BIYI_DDP_TIMEOUT_SECONDS` can be set for slower storage. Allow capacity for all
checkpoints plus temporary copy space; no automatic pruning is performed.

Example complete backup:

```text
$BIYI_BACKUP_ROOT/pi05_biyi_stage1/pi05_biyi_100ep_fft_v1/step-1000/
  backup_manifest.json
  run_manifest.json
  train_stats_manifest.json
  wandb_id.txt
  1000/{model.safetensors,optimizer.pt,metadata.pt,checkpoint_manifest.json}
  1000/assets/biyi_stage1/norm_stats.json
```

Restore to a **new** run directory, after restoring the same committed code,
base weights, frozen dataset and matching/rebound stats. The command never
unpickles optimizer/metadata or overwrites an existing run:

```bash
"$BIYI_PYTHON" -m scripts.biyi.training_runtime restore-backup \
  --backup "$BIYI_BACKUP_ROOT/pi05_biyi_stage1/$BIYI_EXP_NAME/step-1000" \
  --run-dir "$BIYI_CHECKPOINT_BASE_DIR/pi05_biyi_stage1/$BIYI_EXP_NAME" \
  --assets-base-dir "$BIYI_ASSETS_BASE_DIR" --dataset-root "$BIYI_DATASET_LOCAL_ROOT"
# Re-run gpu-smoke on the destination hardware; set its memory receipt path.
BIYI_RESUME=1 bash scripts/biyi/train_pi05_stage1.sh preflight
BIYI_RESUME=1 bash scripts/biyi/train_pi05_stage1.sh train
```

For 100-episode backups, supplying both assets and dataset paths also validates
all frozen dataset files, restores norm stats and rebinds only `local_root` in
the loader's stats fingerprint. The original run manifest and archived stats
provenance remain byte-for-byte unchanged. Conflicting assets are rejected.
For generic older Stage-1 backups, restore the run without these two options
and prepare its matching stats separately.

The existing accepted full HF resume bundle and `checkpoint_store restore`
procedure remain available. No Colab session is connected or provisioned by
these scripts. In VS Code/Colab, use a notebook shell cell to execute the same
commands after mounting persistent storage and preparing the frozen environment.

## CPU validation

```bash
bash -n scripts/biyi/train_pi05_stage1.sh
python -m unittest scripts.biyi.checkpoint_store_test scripts.biyi.training_runtime_test -q
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu pytest scripts/biyi/stage1_hardening_test.py -q
```

The tests include 1/2/4-GPU command plans, invalid batch/count rejection, failed
storage/smoke gates, corrupted/partial backups, no-overwrite restores, accepted-only
HF archive tests and an actual tiny CPU model/AdamW stock save→backup→restore/load
round trip. They do not establish real π0.5 GPU fit or model-quality acceptance.

## Per-dataset frames and explicit checkpoint steps

For new runs, `train_pi05_fft` reads `meta/info.json` and `meta/episodes.jsonl`
from the supplied snapshot. It checks contiguous episode IDs, positive lengths,
and that their sum equals `total_frames`. All snapshot episodes are trained.
The resolved episode count, frame count, revision, and save schedule appear in
`plan.recipe` and are frozen into the run manifest. Resume requires the same
identity and schedule. Historical JSON recipes remain unchanged as templates
and experiment records; their old frame counts do not constrain a new dataset.

First set the common storage/base/stats environment above, freeze the new data,
and recompute stats for it. The old `0..99` episode selection in the historical
example must not select only part of a new full-train snapshot:

```bash
export BIYI_DATASET_LOCAL_ROOT=/mnt/persistent/new-frozen-dataset
export BIYI_DATASET_REVISION=REPLACE_WITH_FULL_40_CHARACTER_DATASET_COMMIT
unset BIYI_TRAIN_EPISODES
bash scripts/biyi/train_pi05_stage1.sh compute-stats

# Read-only CPU plan. The metadata must exist; this does not start training.
python -m scripts.biyi.train_pi05_fft plan \
  --persistent-root "$BIYI_RUN_ROOT" \
  --dataset-root "$BIYI_DATASET_LOCAL_ROOT" \
  --dataset-revision "$BIYI_DATASET_REVISION" \
  --exp-name pi05_biyi_150k_fft_v1 \
  --num-train-steps 1987 --batch-size 128 --num-gpus 1 \
  --checkpoint_step 500, 1000, 1500, 1987
```

After completing the existing smoke/preflight requirements, replace `plan`
with `preflight` or `train` and retain the arguments. For resume add `--resume`.
Use a new versioned experiment name; names with an explicit `123ep` label must
match the actual episode count. Snapshot paths must be outside Git.

The shell forwards these formal arguments too:

```bash
bash scripts/biyi/train_pi05_stage1.sh train --dry-run \
  --dataset-root "$BIYI_DATASET_LOCAL_ROOT" \
  --exp-name pi05_biyi_150k_fft_v1 \
  --num-train-steps 1987 --batch-size 128 --num-gpus 1 \
  --checkpoint_step 500, 1000, 1500, 1987
```

- `--checkpoint_step`, `--checkpoint-step`, and `--checkpoint-steps` accept
  commas, spaces, a quoted CSV, or a mixture. Steps must be positive integers
  no larger than `num_train_steps`; duplicates are removed and values sorted.
- An explicit list replaces periodic `save_interval` saves. The exact final
  step is always saved, even if omitted. Atomic model/optimizer/metadata/stats
  saves and synchronous durability backups remain intact. There is no pruning.
- Without a list, the existing `save_interval` behavior is unchanged.
- Under `--from-stage1-env` (automatic in the shell), the environment equivalent
  is `BIYI_CHECKPOINT_STEPS='500,1000,1500,1987'`. Explicit CLI options override
  environment values; `BIYI_NUM_TRAIN_STEPS` and `BIYI_BATCH_SIZE` still work.
- The direct `scripts/train_pytorch.py CONFIG` entry also accepts
  `--checkpoint_step 500, 1000, 1500, 1987` or the canonical
  `--checkpoint-steps 500 1000 1500 1987`. Use the formal launcher for the
  complete frozen run provenance and warmup/decay configuration. Warmup defaults
  to 10%; set `BIYI_WARMUP_STEPS` to use explicit steps instead.
- The save list does not set training duration. At 150,000 training frames and
  global batch 128, 1.2 equivalent epochs are about 1407 steps. For that case use
  `--num-train-steps 1407 --checkpoint_step 500, 1000, 1407`.

Plans with snapshot metadata (or an explicit `--dataset-root`) resolve its
counts, but do not read media, load model weights, probe CUDA, authenticate,
create run directories, or claim full data integrity. Legacy command previews
without any snapshot metadata are marked `dataset_metadata_resolved: false`;
they retain template values only for preview. Actual preflight/train always
require metadata and resolve it before constructing the frozen run manifest.
Actual formal preflight still verifies the full dataset lock, matching norm
stats, source commit, base weights, storage, credentials, and GPU smoke.

## Full validation and early stopping (single GPU)

The PyTorch trainer can evaluate a held-out LeRobot split and stop after repeated
validation checks without a meaningful loss improvement. Both split roots must
contain the TestVLA `split_manifest.json`; source episode IDs must be disjoint.
Validation reuses the training split's normalization statistics. An optional
per-episode frame stride reduces the evaluation grid while covering every episode.

For the task-1 split with 500 training episodes (399,546 starting frames) and
100 validation episodes (77,816 starting frames), use these settings after
sourcing the machine's normal environment:

```bash
export BIYI_DATASET_LOCAL_ROOT=/path/to/task1_split/train
export BIYI_VAL_DATASET_LOCAL_ROOT=/path/to/task1_split/val
unset BIYI_TRAIN_EPISODES
export BIYI_VAL_EPISODES=100
export BIYI_MAX_EPOCHS=3
export BIYI_BATCH_SIZE=16
export BIYI_NUM_GPUS=1
export BIYI_NUM_TRAIN_STEPS=74913
export BIYI_WARMUP_STEPS=1000
export BIYI_VAL_BATCH_SIZE=16
export BIYI_VAL_FRAME_STRIDE=16
export BIYI_VAL_KEEP_CHECKPOINTS=3
export BIYI_EARLY_STOP_PATIENCE=3
export BIYI_EARLY_STOP_MIN_DELTA=0.0001
export BIYI_VALIDATION_STEPS=12486,24971,37457,49942,62428,74913
export BIYI_CHECKPOINT_STEPS="$BIYI_VALIDATION_STEPS"
export BIYI_SAVE_INTERVAL=74913
export BIYI_EXP_NAME=pi05_biyi_task1_bs16_ep3_es_v1

bash scripts/biyi/train_pi05_stage1.sh train --dry-run
```

The existing formal prerequisites still apply: frozen dataset inventory,
normalization fitted on the 500 training episodes, a clean committed source tree,
batch-16 GPU memory smoke, storage checks, and W&B authentication. Replace
`--dry-run` with the normal preflight/train workflow after preparation.

This example uses the native OpenPI `CosineDecaySchedule` default of 1,000
warmup steps, followed by cosine decay to the declared final training step.
The formal launcher freezes the explicit warmup in the recipe and passes the
same value to the trainer and preflight. Without `BIYI_WARMUP_STEPS`, historical
formal recipes retain their 10% warmup behavior. Smoke runs retain their short
independent schedule. Valid explicit values are positive integers below the
total number of training steps.

A training sample is a starting frame and its 50-step action chunk. Starting
frames have stride 1; the chunk length does not divide the dataset size.
At batch 16 with `drop_last=True`, each epoch has 24,971 optimizer iterations.
Each subsequent epoch reshuffles the same training set, sampling without
replacement within a pass and reusing data across passes. Ten starting frames
are omitted per pass. Three epochs is a maximum; early stopping can finish sooner.

Every listed validation step covers all 100 episodes. Within each episode,
starting frames 0, 16, 32, ... select full 50-step action chunks; the chunk itself
is not downsampled. This gives 4,910 chunks from the 77,816 source frames, in
307 batches; the final batch contains 14 samples. With stride 1, every starting
frame is evaluated as before.
Evaluation uses `model.eval()`, no training image augmentation, and fixed seed 42
while preserving the training RNG state. The monitored score is the
sample-weighted mean flow-matching loss. This is an offline loss metric;
robot task success still requires rollout evaluation.

An improvement of at least 0.0001 resets the early-stop counter. Three
consecutive checks without that improvement stop training. Independently,
every new lowest loss selects a best checkpoint, including smaller improvements.
A complete checkpoint is saved at each validation step before publishing the
relative `best` symlink and `best_checkpoint.json` in the experiment directory.
At completion, keep three evaluated checkpoints: best and one on each side; at
a boundary, fill from the available side. While training, also keep the two latest
checkpoints so a later best still has its predecessor and resume stays possible.
This temporarily retains at most five checkpoints. Pruning stays within the
experiment directory and happens after all retained checkpoints are complete.
`checkpoint_selection.json` records final selection and the complete stop state;
it prevents accidental resume after completion even if the stop checkpoint
is outside the final selection. Omitting `BIYI_VAL_KEEP_CHECKPOINTS` retains all
evaluated checkpoints as before.
`validation_metrics.jsonl` records each check. The checkpoint's `metadata.pt`
stores the best loss, patience counter, and history, so resume restores the
early-stopping state. A run that already stopped early requires a new experiment
to change its policy.

Validation currently supports a single GPU. With validation disabled, existing
training schedules and distributed training continue to use their normal path.

### Early-stopping smoke

The `local-smoke`, `gpu-smoke`, and `h20-smoke` profiles now run the early-stop
control-flow smoke before the normal model smoke. Dry runs do not execute it.
It runs the actual training loop, evaluator, checkpoint saving, best selection,
pruning, and finished-run resume guard with a synthetic one-parameter model and
an exact validation-loss plateau. Patience 3 must stop after validation 4, before
the eight-step budget, and retain exactly three complete checkpoints.
This fixture does not establish pi05 memory capacity or task accuracy; the
existing real pi05 smoke still follows it. Formal epoch/validation settings are
cleared for the short model smoke, which keeps its independent schedule.

The control-flow check can also run independently, without dataset stats:

```bash
"$BIYI_PYTHON" -m scripts.biyi.early_stopping_smoke --device cpu \
  --report /path/to/early_stopping_smoke_cpu.json
"$BIYI_PYTHON" -m scripts.biyi.early_stopping_smoke --device cuda:0 \
  --report /path/to/early_stopping_smoke_cuda.json
```

CUDA is required for the CUDA check; it fails if the GPU is unavailable.
`BIYI_EARLY_STOP_SMOKE_REPORT` chooses the report path for shell smoke profiles.

The early-stop smoke reads `BIYI_EARLY_STOP_PATIENCE` (default 3). Its
`--patience` option overrides that environment value for a specific test.
