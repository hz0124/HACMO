#!/usr/bin/env python3
"""Compare keyed numeric fields in reproduced and expected CSV tables."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def read_rows(path: Path, keys: list[str], *, archived_figure9: bool = False) -> dict[tuple[str, ...], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if archived_figure9:
        from hacmo.overall.breakdown import attention_profile

        breakdown = [r for r in rows if r["scenario"] == "breakdown"]
        if (len(breakdown) != 6 or attention_profile(breakdown) != "16K"
                or any((r["model_key"], r["batch_per_worker"], r["context_len"])
                       != ("deepseek_v32", "32", "32768") for r in breakdown)):
            raise ValueError(f"Unexpected camera-ready Figure 9(e) provenance in {path}")
    indexed: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        # Only the archived lookup key uses the profile. Keep actual rows and all values intact.
        identity = row
        if archived_figure9 and row["scenario"] == "breakdown":
            identity = {**row, "context_len": "16384"}
        key = tuple(identity[name] for name in keys)
        if key in indexed:
            raise ValueError(f"duplicate key {key} in {path}")
        indexed[key] = row
    return indexed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True)
    parser.add_argument("--keys", nargs="+", required=True)
    parser.add_argument("--metrics", nargs="+", required=True)
    parser.add_argument("--figure9-profile-key", action="store_true",
                        help="Match camera-ready Figure 9(e) by its recorded TP1 profile")
    parser.add_argument("--rtol", type=float, default=0.05)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()

    expected = read_rows(args.expected, args.keys, archived_figure9=args.figure9_profile_key)
    actual = read_rows(args.actual, args.keys)
    if args.figure9_profile_key:
        from hacmo.overall.breakdown import attention_profile

        breakdown = [r for r in actual.values() if r["scenario"] == "breakdown"]
        if len(breakdown) != 6 or attention_profile(breakdown) != "16K":
            raise ValueError("Expected six Figure 9(e) results from the 16K profile")
    failures: list[str] = []
    extra = set(actual) - set(expected)
    if extra:
        print(f"note: actual table contains {len(extra)} additional rows")
    for key, expected_row in expected.items():
        actual_row = actual.get(key)
        if actual_row is None:
            failures.append(f"missing row {key}")
            continue
        for metric in args.metrics:
            reference = float(expected_row[metric])
            observed = float(actual_row[metric])
            if not math.isclose(observed, reference, rel_tol=args.rtol, abs_tol=args.atol):
                failures.append(
                    f"{key} {metric}: actual={observed:.9g} expected={reference:.9g}"
                )
    if failures:
        print(f"FAIL: {len(failures)} mismatches")
        for failure in failures[:40]:
            print(f"  {failure}")
        raise SystemExit(1)
    print(f"PASS: {args.actual} ({len(expected)} rows, metrics={','.join(args.metrics)})")


if __name__ == "__main__":
    main()
