"""Process one finished G7 recording and return only the review summary or the RAW path."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from scripts.biyi_real import dagger_raw
from scripts.biyi_real import dagger_review
from scripts.biyi_real.offline_dagger import STATUS_FILE


def inspect_recording(directory):
    """Validate the closed recording without allocating an episode index or writing RAW."""
    manifest, rows = dagger_raw.load_recording(directory)
    status = json.loads((directory / STATUS_FILE).read_text())
    summary = dagger_review.facts(manifest, status, rows, directory)
    try:
        # The destination determines the real index only when the operator keeps the recording.
        arrays = dagger_raw.build_arrays(directory, manifest, rows, 0)
        report = dagger_raw.validate_episode(
            arrays,
            media_root=directory / "media",
            writer_drop_count=0,
            writer_error_count=0,
            telemetry_sequence_gap_count=0,
        )
        if report.errors:
            raise ValueError("; ".join(report.errors))
    except Exception as exc:
        # Keep the frame count and replay metadata available even for an invalid recording.
        return {"facts": summary, "error": dagger_review.short(str(exc))}
    return {"facts": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--raw-root", type=Path, help="Write RAW only for an explicit keep request")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        if args.raw_root is None:
            result = inspect_recording(args.recording)
        else:
            result = {"raw_episode": str(dagger_raw.write_raw_episode(args.recording, args.raw_root))}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
