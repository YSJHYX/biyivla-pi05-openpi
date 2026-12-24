"""The review of a finished G7 takeover recording: finalize it, validate it, keep it or discard it.

A takeover used to be archived as soon as its last arm send report arrived. Now the recording
stops there, and the operator decides. The live runner (``g7_dagger.LiveDaggerRunner``) and the
offline rehearsal's mock (``dagger_loop_mock.LoopRunner``) both hold one ``RecordingReview`` per
finished takeover and drive it through the same states, so what the rehearsal exercises is the
production decision path.

States, in the order a recording passes through them:

* ``finalizing`` -- the recording's media is being drained and the recording loaded and validated
  the way its RAW write would load it. Nothing is written under the raw root.
* ``review`` -- the recording is complete and valid: the operator may keep or discard it.
* ``unkeepable`` -- the recording is complete but the RAW write would refuse it: only a discard is
  taken, and the reason says why.
* ``archiving`` -- a keep was accepted; the RAW episode is being written.
* ``kept`` -- the RAW episode is written, and the recording's working copy of the media is gone
  with it (the RAW carries the same frames; the recording's small text files stay). This is the
  decision.
* ``keep_failed`` -- the RAW write failed; the recording is undecided again: keep may be retried,
  or the recording discarded.
* ``discard_failed`` -- the deletion of a discarded recording failed midway: what is left of the
  recording is named, the recording is undecided again, and the discard may be retried.
* ``discarded`` -- the operator discarded the recording: the recording directory is deleted, and a
  small record of what it was stays behind as ``<run>/discarded/<id>.json``. Nothing was written
  under the data dir.

A recording is decided once. The runner owns the recorder, the decision and the status seen by
the console. Its coordinator threads wait for the recorder and the child processes off the
control loop. Only the children parse recordings, build arrays, validate and write RAW episodes.
"""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import sg100_teleop

from scripts.biyi_real.offline_dagger import MEDIA_DRAIN_TIMEOUT_S
from scripts.biyi_real.offline_dagger import RECORDING_DRAIN_TIMEOUT_S

FINALIZING = "finalizing"
REVIEW = "review"
UNKEEPABLE = "unkeepable"
ARCHIVING = "archiving"
KEPT = "kept"
KEEP_FAILED = "keep_failed"
DISCARD_FAILED = "discard_failed"
DISCARDED = "discarded"
# A recording whose decision has not been made (or has been made and failed): the operator can
# still act on it, and a client that exits with one leaves it unarchived.
UNDECIDED = (FINALIZING, REVIEW, UNKEEPABLE, ARCHIVING, KEEP_FAILED, DISCARD_FAILED)
MAY_KEEP = (REVIEW, KEEP_FAILED)
MAY_DISCARD = (REVIEW, UNKEEPABLE, KEEP_FAILED, DISCARD_FAILED)
# What a status reply may carry: the reason of a refusal and the instruction are text, and the
# reply is one JSON line of a bounded size.
REASON_MAX = 240
INSTRUCTION_MAX = 100
# The operator-facing message of a data dir that does not pass its checks; the specific reason
# follows in parentheses.
DATA_DIR_MESSAGE = "请检查您输入的路径是否正确"
# The runner waits for each job only after device shutdown. Review also drains both writers.
ARCHIVE_TIMEOUT_S = 120.0
REVIEW_TIMEOUT_S = ARCHIVE_TIMEOUT_S - RECORDING_DRAIN_TIMEOUT_S - MEDIA_DRAIN_TIMEOUT_S


def _run_worker(directory, *, raw_root=None):
    """Pass paths to a fresh interpreter. No recorder, camera, socket or SDK object crosses over."""
    command = [sys.executable, "-B", "-m", "scripts.biyi_real.dagger_review_worker", str(Path(directory).absolute())]
    if raw_root is not None:
        command.extend(["--raw-root", str(raw_root.absolute())])
    # The client selects --avp-root through sys.path, which a new interpreter does not inherit.
    env = os.environ.copy()
    avp_root = str(Path(sg100_teleop.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (avp_root, env.get("PYTHONPATH"))))
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        stdin=subprocess.DEVNULL,
        # The dashboard sends Ctrl-C to the robot's whole process group. Let an accepted
        # keep finish under its own timeout while the client stops the devices.
        start_new_session=True,
        capture_output=True,
        timeout=REVIEW_TIMEOUT_S if raw_root is None else ARCHIVE_TIMEOUT_S,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"recording worker exited {result.returncode}: {detail[-1] if detail else 'no error text'}")
    return json.loads(result.stdout)


def validate_data_dir(path):
    """The checks a keep's data dir must pass, in the runner as the console applied it: absolute,
    existing, a directory, and writable by this user. ``None`` when it passes; otherwise the short
    reason that follows the message in a refusal."""
    if not path:
        return "没有给出保存目录"
    candidate = Path(path)
    if not candidate.is_absolute():
        return "不是绝对路径"
    if not candidate.exists():
        return "目录不存在"
    if not candidate.is_dir():
        return "不是目录"
    if not os.access(candidate, os.W_OK):
        return "目录不可写"
    return None


class RecordingReview:
    """One finished takeover's recording, from its finalization to the operator's decision."""

    def __init__(self, hook):
        self.hook = hook
        self.state = FINALIZING
        self.error = None  # why the recording cannot be kept, or why keeping or deleting it failed
        self.facts = None  # what the page shows of the recording, from its own manifest and status
        self.decision = None  # ``"kept"`` or ``"discarded"``, once the operator decided
        self.raw_episode = None  # the RAW episode a keep wrote, under the data dir of that keep
        self.data_dir = None  # the keep's data dir, as the request named it
        self.thread = None

    def start(self):
        """Schedule the recorder drain and process supervision without blocking a control tick."""
        self.thread = threading.Thread(target=self.finalize, name="g7-dagger-drain", daemon=True)
        self.thread.start()

    def finalize(self):
        """Close local writers and commit status.json before starting the read-only review."""
        hook = self.hook
        try:
            media = hook.finalize()
            if media != "ok":
                raise ValueError(f"incomplete recording: {media}")
            result = _run_worker(hook.directory)
            self.facts = result["facts"]
            if "error" in result:
                raise ValueError(result["error"])
            count = self.facts["frames"]
            self.state, self.error = REVIEW, None
            print(f"[G7-DAGGER] recording ready for review ({count} rows)", flush=True)
        except Exception as exc:  # the recording stays on disk; the operator reads why it cannot be kept
            self.state, self.error = UNKEEPABLE, short(f"{type(exc).__name__}: {exc}")
            print(f"[G7-DAGGER] recording cannot be kept: {self.error}", flush=True)

    def keep(self, data_dir):
        """Write the recording as the next RAW episode under ``<data_dir>/raw`` in a child
        process. The write is the production one (``write_raw_episode``): the same validation,
        the same identity, the numbering continued from what that folder already holds. On a
        failure the recording is undecided again and may be kept once more or discarded. After a
        success the recording's own copy of the media is deleted -- the RAW carries the same
        frames -- and its small text files stay where they are."""
        self.state = ARCHIVING
        self.data_dir = str(data_dir)
        raw_root = Path(data_dir) / "raw"
        try:
            result = _run_worker(self.hook.directory, raw_root=raw_root)
            episode = Path(result["raw_episode"])
            if episode.parent != raw_root.absolute() or not episode.is_file():
                raise RuntimeError(f"recording worker returned an invalid RAW path: {episode}")
            self.raw_episode = episode
            self.hook.write_status(decision="kept", raw_episode=str(self.raw_episode))
            self.state, self.error, self.decision = KEPT, None, "kept"
            print(f"[G7-DAGGER] RAW episode {self.raw_episode}", flush=True)
        except Exception as exc:
            self.state, self.error = KEEP_FAILED, short(f"{type(exc).__name__}: {exc}")
            print(f"[G7-DAGGER] RAW episode not written: {self.error}", flush=True)
            return
        media = Path(self.hook.directory) / "media"
        try:
            shutil.rmtree(media)
        except Exception as exc:  # the RAW is written; the stale copy of the frames is only noise
            print(f"[G7-DAGGER] the recording's working media could not be deleted: {exc}", flush=True)

    def discard(self):
        """Delete the discarded recording from the working directory. What stays is a small record
        of what it was, beside where the recording was: ``<run>/discarded/<id>.json`` with the
        time, the frame count, the task instruction and how the takeover ended. A deletion that
        fails midway is not a decision: whatever is left of the recording is named, and the
        discard may be retried."""
        directory = Path(self.hook.directory)
        facts = self.facts or {}
        record = {
            "discarded_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - also runs on Python 3.10
            "recording": directory.name,
            "frames": facts.get("frames"),
            "instruction": facts.get("instruction"),
            "end": facts.get("end"),
        }
        try:
            shutil.rmtree(directory)
        except Exception as exc:
            remains = sorted(entry.name for entry in directory.iterdir()) if directory.is_dir() else []
            note = f"{type(exc).__name__}: {exc}"
            if remains:
                note += f"；仍保留：{', '.join(remains)}"
            self.state, self.error = DISCARD_FAILED, short(note)
            print(f"[G7-DAGGER] the recording was not deleted: {self.error}", flush=True)
            return
        tombstone = directory.parent / "discarded" / f"{directory.name}.json"
        try:
            tombstone.parent.mkdir(parents=True, exist_ok=True)
            tombstone.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        except Exception as exc:  # the recording is gone; the small record could not be written
            print(f"[G7-DAGGER] the discard record could not be written: {exc}", flush=True)
        self.state, self.error, self.decision = DISCARDED, None, "discarded"
        print(f"[G7-DAGGER] recording deleted ({record['frames']} 帧)；记录 {tombstone}", flush=True)

    def snapshot(self):
        """What a status reply carries about this recording: small, and never the frames themselves."""
        review = {
            "state": self.state,
            "decision": self.decision,
            "raw_episode": None if self.raw_episode is None else str(self.raw_episode),
        }
        if self.facts is not None:
            review.update(self.facts)
        if self.error is not None:
            review["reason"] = self.error
        return review


def short(text, limit=REASON_MAX):
    return text if len(text) <= limit else text[: limit - 1] + "…"


def facts(manifest, status, rows, directory):
    """What the review shows of the recording, all of it from the recording's own ``manifest.json``
    and ``status.json``: no new bookkeeping. The frame a row shows is the row's own recorded camera
    frame -- the same source ``build_arrays`` reads for ``*_rgb_frame_index`` -- never the row's
    position in the file; today the writer enqueues one frame a row, so the sequence is said
    explicitly when it is the plain 0..N-1 and carried in full when it is not."""
    finish = status.get("finish") or {}
    mode = manifest.get("grasp_mode_source") or {}
    count = len(rows)
    hz = float(manifest.get("dataset_hz") or 30.0)
    index = [int(row["camera_frame"]) for row in rows]
    sequential = index == list(range(count))
    return {
        "media_dir": str(Path(directory) / "media"),
        "instruction": str(manifest.get("language_instruction") or "")[:INSTRUCTION_MAX],
        "frames": count,
        "hz": hz,
        "duration_s": round(count / hz, 2) if hz > 0 else None,
        "end": {
            "trigger": finish.get("trigger"),
            "basis": status.get("finish_basis"),
            "automatic_conditions_met": finish.get("automatic_conditions_met"),
            "reason": None
            if finish.get("automatic_conditions_met")
            else (finish.get("automatic_condition_reason") or finish.get("reason")),
        },
        "mode": {"value": mode.get("mode"), "trusted": mode.get("trusted") is True},
        "frame_index": None if sequential else index,
    }
