#!/usr/bin/env python3
"""Make the closure evidence record a live G7 takeover requires (--closure-evidence).

The record is made of replay reports of recorded pinches of the hand that will take over: the
mode5_report.json of g7_mode5_replay_check.py for each recording, replayed with the calibration
file the takeover will load. Nothing is replayed here. Every report is read again with the
runner's own checks (scripts/biyi_real/g7_dagger.py), and a record is written only when every
take is a real recording and passes every check. A synthetic self-test report is refused.

Each report is judged on the closure source the record is for (the user's word of 2026-12-21):

* index_flexion (the default): the calibrated index-flexion closure of the recording follows the
  closing and reaches both ends of its travel, replayed with the calibration file the takeover
  will load;
* aperture: the thumb tip - index tip distance of the recording, put through the two endpoints
  given here, reaches both ends and is dwelt at. The index-flexion closure is not asked.

    python make_closure_evidence.py --out closure-evidence.json \
        --take pinch-1=/path/take-1/mode5_check/mode5_report.json \
        --take pinch-2=/path/take-2/mode5_check/mode5_report.json
    python make_closure_evidence.py --out closure-evidence-aperture.json \
        --closure-source aperture --neutral-mm 108.57 --active-mm 8.51 \
        --take pinch-1=/path/take-1/mode5_check/mode5_report.json

The default calibration is the one the takeover loads by default. Nothing touches hardware.
The AVP tree is G7_AVP_ROOT in the environment, the runner's default when it is not set.
A report under the record's own directory is named in the record by its path relative to it,
so that the two travel together (scripts/biyi_real/closure_evidence/ holds such a pair).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# The tree this file is part of, and the AVP tree whose calibration the takeover loads: G7_AVP_ROOT names
# it, and without it the runner's own default stands (DEFAULT_AVP_ROOT of run_pi05_real.py).
REPO_ROOT = Path(__file__).resolve().parents[2]
AVP_ROOT = Path(os.environ.get("G7_AVP_ROOT", "/home/khan/AVP-SG100"))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AVP_ROOT))

from scripts.biyi_real import g7_dagger  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="the evidence record to write (new file)")
    parser.add_argument(
        "--take",
        action="append",
        required=True,
        metavar="NAME=REPORT_JSON",
        help="one recorded pinch: a name and its mode5_report.json; repeat per recording",
    )
    parser.add_argument("--closure-source", choices=g7_dagger.CLOSURE_SOURCES, default="index_flexion")
    parser.add_argument("--calibration", type=Path, help="the index_flexion calibration file (default: the takeover's)")
    parser.add_argument("--neutral-mm", type=float, help="aperture source only: open-hand tip distance")
    parser.add_argument("--active-mm", type=float, help="aperture source only: pinched-hand tip distance")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists: an evidence record is never overwritten")
    from sg100_teleop.run_hand_teleop import DEFAULT_CALIBRATION

    calibration = args.closure_calibration = args.calibration or Path(DEFAULT_CALIBRATION)
    aperture = {"neutral_mm": args.neutral_mm, "active_mm": args.active_mm}
    if args.closure_source == "aperture" and None in aperture.values():
        parser.error("--closure-source aperture needs --neutral-mm and --active-mm")
    takes, refused = [], []
    for item in args.take:
        name, _, report_path = item.partition("=")
        report = json.loads(Path(report_path).read_text())
        checks = g7_dagger.closure_evidence_checks(report, closure_source=args.closure_source, aperture=aperture)
        failed = [check for check, ok in checks.items() if ok is not True]
        endpoints = None if args.closure_source == "aperture" else g7_dagger.index_flexion_endpoints_deg(calibration)
        replay = report.get("calibration") or {}
        if endpoints is not None and [replay.get(key) for key in ("neutral_deg", "active_deg")] != endpoints:
            failed.append("replayed_with_this_calibration")
        distance = (report.get("travel") or {}).get("aperture_mm") or {}
        travel = (report.get("travel") or {}).get("closure_raw") or {}
        if args.closure_source == "aperture":
            print(
                f"{name}: synthetic={report.get('synthetic')} "
                f"aperture_mm min/p05/p95/max={[distance.get(key) for key in ('min', 'p05', 'p95', 'max')]} "
                f"endpoints={aperture['neutral_mm']}/{aperture['active_mm']} mm "
                f"-> {'passed' if not failed and report.get('synthetic') is False else 'REFUSED: ' + (', '.join(failed) or 'synthetic')}"
            )
        else:
            print(
                f"{name}: synthetic={report.get('synthetic')} "
                f"spearman_closure_vs_closing={(report.get('direction') or {}).get('spearman_closure_vs_closing')} "
                f"closure_raw min/p05/p95/max={[travel.get(key) for key in ('min', 'p05', 'p95', 'max')]} "
                f"calibration={replay.get('neutral_deg')}/{replay.get('active_deg')} deg "
                f"({replay.get('source')}) -> {'passed' if not failed and report.get('synthetic') is False else 'REFUSED: ' + (', '.join(failed) or 'synthetic')}"
            )
        if failed or report.get("synthetic") is not False:
            refused.append(name)
        # Under the record's directory the report is named relative to it; elsewhere by its absolute path.
        shown = os.path.relpath(Path(report_path).resolve(), args.out.resolve().parent)
        if shown == os.pardir or shown.startswith(os.pardir + os.sep):
            shown = str(Path(report_path).resolve())
        takes.append(
            {
                "take": name,
                "report": shown,
                "report_sha256": g7_dagger.file_digest(report_path),
                "synthetic": report.get("synthetic"),
                "checks": checks,
            }
        )
    if refused:
        print(f"no record written: {', '.join(refused)} did not show the closure is calibrated for this hand")
        return 1
    record = {
        "schema": g7_dagger.CLOSURE_EVIDENCE_SCHEMA,
        "closure_source": args.closure_source,
        "takes": takes,
        "made_by": Path(__file__).name,
    }
    if args.closure_source == "aperture":
        record["aperture"] = aperture
    else:
        record["calibration"] = str(calibration.resolve())
        record["calibration_sha256"] = g7_dagger.file_digest(calibration)
    # The record exists only once the runner's own reader accepts it: written aside, read, moved in.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    aside = args.out.with_name(args.out.name + ".aside")
    aside.write_text(json.dumps(record, indent=2) + "\n")
    try:
        g7_dagger.load_closure_evidence(
            aside,
            closure_source=args.closure_source,
            calibration=calibration,
            aperture=None if args.closure_source != "aperture" else aperture,
        )
    except BaseException:
        aside.unlink()
        raise
    aside.replace(args.out)
    print(f"wrote {args.out}: {len(takes)} replayed recording(s), read again by the runner's own checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
