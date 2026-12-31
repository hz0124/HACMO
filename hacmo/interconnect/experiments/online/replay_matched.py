"""Rebuild the five input sets from TP2 and replay all matched.csv controls."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from prepare import fingerprint, verify
from replay import GRID, ROOT, check_runtime, run
from summarize import MATCHED, read

CASES = ("A", "L", "P", "R", "T")
CONTROLS = ("off_idle", "off", "rail_budget", "plan_lane", "lane_exit", "alg2_online")


def prepare_inputs(tp2, work, jobs):
    from traffic import build_cell

    verify(tp2, jobs)
    inputs = work / "inputs"
    inputs.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=min(jobs, len(GRID))) as pool:
        tasks = [pool.submit(build_cell, tp2, inputs / f"{t}_{b}", t, b) for t, b in GRID]
        for task in tasks:
            task.result()


def check_inputs(work, jobs):
    """Check trace identities before replay. No reference latency enters the simulator."""
    def check(key):
        t, b, case = key
        folder = work / "inputs" / f"{t}_{b}" / case
        if not (folder / "plan.txt").is_file():
            raise FileNotFoundError(folder / "plan.txt")
        return fingerprint(folder)

    keys = [(t, b, s) for s in CASES for t, b in GRID]
    expected = {(r["topology"], int(r["batch_size"]), r["input"]): r["trace_sha256"]
                for r in read(MATCHED)}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        hashes = dict(zip(keys, pool.map(check, keys)))
    for key in keys:
        if hashes[key] != expected[key]:
            raise ValueError(f"Trace mismatch at {key}: {hashes[key]}")
    print(f"Verified {len(keys)} sets of 256 data and 256 control traces.", flush=True)
    return hashes


def simulate(tp2, work, hashes, jobs):
    """Run each policy on identical ETs. Keep raw per-rank logs in matched_runs/."""
    (work / "matched_runs").mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = {(t, b, s, p): pool.submit(run, work, tp2, t, b, p, case=s)
                 for t, b in sorted(GRID, key=lambda k: -k[1])
                 for s in ("A", "P", "R", "T", "L") for p in CONTROLS}
        results = {key: task.result() for key, task in tasks.items()}

    rows = []
    for (t, b, s), digest in hashes.items():
        row = dict(topology=t, batch_size=b, input=s, trace_sha256=digest)
        for policy in CONTROLS:
            comm, wall = results[t, b, s, policy]
            if s == "R" and b == 64 and (comm, wall) != results[t, b, "P", policy]:
                raise ValueError(f"B64 P/R per-rank mismatch at {t} for {policy}")
            field = "idle" if policy == "off_idle" else policy
            row[field + "_ns"] = max(comm)
        rows.append(row)
    path = work / "matched.csv"
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if read(path) != read(MATCHED):
        raise ValueError(f"Replay differs from matched.csv. Inspect {path} and matched_runs/.")
    print(f"Verified {len(rows)} rows against matched.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp2", type=Path, default=ROOT / "ae/work/tp2")
    parser.add_argument("--work", type=Path, required=True, help="Private build.sh output directory")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--stage", choices=("all", "prepare", "simulate"), default="all")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    work, tp2 = args.work.resolve(), args.tp2.resolve()
    if args.stage != "prepare":
        check_runtime()
        if not (work / "bin/online").is_file():
            parser.error("Run build.sh for this --work directory first.")
    if args.stage != "simulate":
        prepare_inputs(tp2, work, args.jobs)
    hashes = check_inputs(work, args.jobs)
    if args.stage != "prepare":
        simulate(tp2, work, hashes, args.jobs)


if __name__ == "__main__":
    main()
