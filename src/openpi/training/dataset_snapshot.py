"""The identity of a frozen dataset snapshot, and the check of it. Standard library only.

A snapshot is frozen once. The lock written beside its data records the contract its provenance states, every
episode's recorded rows by content, and the size and SHA-256 of every file in the snapshot; the lock's
``revision`` is the digest of all of that, so a lock cannot be edited to fit a changed file without becoming
another snapshot. A reader that asks here for the identity of a snapshot gets it only when the lock describes
itself, every file is the one the lock was written over and nothing else is there.

Whoever reads a frozen snapshot asks here: the launcher that freezes a run to a dataset
(``scripts.biyi.checkpoint_store``), the preflight, the training loader (``openpi.training.dagger``) and the
memory-smoke record. They read one identity, so a dataset is not taken on trust because the trainer, rather
than the launcher, was pointed at it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

# The lock of a DAgger snapshot. A base dataset frozen from the Hub carries ``dataset_lock.json`` instead.
LOCK = "dagger_lock.json"
BASE_LOCK = "dataset_lock.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def safe_relative(name):
    path = Path(name)
    require(not path.is_absolute() and path.parts and ".." not in path.parts, "Unsafe manifest path")
    require(path.as_posix() == name and "\\" not in name, "Non-canonical manifest path")
    return path


def file_at(root, name):
    path = Path(root)
    require(not path.is_symlink(), "Symlink root rejected")
    for part in safe_relative(name).parts:
        path = path / part
        require(not path.is_symlink(), "Symlinks are not permitted in artifacts")
    require(path.is_file() and path.stat().st_size > 0, f"Missing/empty file: {name}")
    return path


def inventory(root, names):
    return {
        name: {"sha256": digest(file_at(root, name)), "bytes": file_at(root, name).stat().st_size}
        for name in sorted(names)
    }


def check_inventory(root, entries):
    require(bool(entries), "Empty inventory")
    require(inventory(root, entries) == entries, "File size/checksum mismatch")


def every_file(root):
    """Every regular file of a snapshot by relative name, symlinks included, hidden files included."""
    root = Path(root)
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file() or path.is_symlink()}


def snapshot_files(root):
    """Every regular file of a snapshot by relative name, less the lock and download bookkeeping."""
    root = Path(root)
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name != LOCK
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    }


def metadata(path):
    """A snapshot's episode and frame counts, from both of its metadata tables."""
    info = read_json(file_at(path, "meta/info.json"))
    count, frames = info.get("total_episodes"), info.get("total_frames")
    require(type(count) is int and count > 0, "Invalid metadata total_episodes")
    require(type(frames) is int and frames > 0, "Invalid metadata total_frames")
    episodes = [json.loads(line) for line in file_at(path, "meta/episodes.jsonl").read_text().splitlines()]
    require(
        len(episodes) == count and [row.get("episode_index") for row in episodes] == list(range(count)),
        "Expected contiguous dataset episode IDs",
    )
    require(all(type(row.get("length")) is int and row["length"] > 0 for row in episodes), "Invalid episode length")
    require(sum(row["length"] for row in episodes) == frames, "Episode lengths disagree with total_frames")
    return {"dataset_episodes": count, "dataset_frames": frames}


def revision(lock):
    """What a lock's ``revision`` must be: the digest of everything else the lock says."""
    stated = {key: value for key, value in lock.items() if key != "revision"}
    return hashlib.sha256(json.dumps(stated, sort_keys=True).encode()).hexdigest()


def checked_lock(path, name, *, names):
    """The lock ``name`` of the snapshot at ``path``, with every file it lists checked against it, by content,
    and ``names(path)``, the files the snapshot holds for a reader, exactly those files."""
    lock = read_json(file_at(path, name))
    require(isinstance(lock, dict) and isinstance(lock.get("files"), dict), f"Invalid lock: {name}")
    check_inventory(path, lock["files"])
    require(names(path) == set(lock["files"]), "Frozen snapshot has files beyond or besides its lock")
    return lock


def identity(path, repo_id):
    """Identity of a frozen DAgger snapshot: read back from its lock, checked against its files. Its recorded
    labels are checked by the training preflight and by the loader (``openpi.training.dagger``), which compare
    them with the contract the lock keeps."""
    require(isinstance(repo_id, str), "Invalid DAgger repo")
    lock = read_json(file_at(path, LOCK))
    require(
        isinstance(lock, dict) and lock.get("repo_id") == repo_id, "DAgger snapshot was frozen for another repository"
    )
    require(lock.get("revision") == revision(lock), "DAgger snapshot lock does not describe itself")
    # Download bookkeeping beside the data is not part of it; anything else is.
    checked_lock(path, LOCK, names=snapshot_files)
    dimensions = metadata(path)
    return {
        "repo_id": repo_id,
        "local_root": str(Path(path).expanduser().resolve()),
        "episodes": dimensions["dataset_episodes"],
        "frames": dimensions["dataset_frames"],
        "revision": lock["revision"],
        "lock_sha256": digest(file_at(path, LOCK)),
        "contract": lock["contract"],
        "runs": {run: entry["content"] for run, entry in lock["runs"].items()},
    }


def base_lock(path):
    """The lock of a base dataset snapshot that carries one (``dataset_lock.json``, written when the dataset was
    frozen from the Hub), checked against the files; None when the dataset carries no lock, which the caller
    is told and decides about. A snapshot that carries a lock and is not what it says is refused here."""
    path = Path(path)
    if not (path / BASE_LOCK).is_file():
        return None
    # A base snapshot keeps every file, download bookkeeping included, under its lock.
    lock = checked_lock(path, BASE_LOCK, names=lambda root: every_file(root) - {BASE_LOCK})
    return {"repo_id": lock["repo_id"], "revision": lock["revision"], "lock_sha256": digest(path / BASE_LOCK)}
