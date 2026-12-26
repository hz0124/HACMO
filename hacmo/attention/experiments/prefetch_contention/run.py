"""Replay all paired scenarios for the B32 contention experiment."""
import argparse
import csv
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from .inputs import ARTIFACT, DIE, TOPO, WINDOWS, WORK, prepare_routes, prepare_traces, require, sha

HERE = Path(__file__).resolve().parent
BASE = WORK / "prefetch_contention"
POLICIES = ("S", "O_comm", "O_opportunistic")


def check(row, trace, route, window, policy):
    key = (route["step"], window, policy)
    require((row["step"], row["window"], row["policy"]) == key, f"wrong job {key}")
    for k in ("access", "P", "used", "dem"):
        require(row[k] == trace[k], f"{key} {k} mismatch")
    require(0 <= row["used_ready"] <= row["used"] <= row["P"], "useful predictions")
    require(row["used_ready"] <= row["P_ready"] <= row["P"], "ready predictions")
    require(row["P_expert_issue"] == 0 or policy == "O_opportunistic", "admission window")
    require(row["calls"] == route["calls"] and row["weight_HBM_B"] == 2 * 44040192, "expert work")
    require(row["pref_HBM_B"] == 768 * row["P"] and row["demand_HBM_B"] == 768 * row["dem"],
            "incomplete KV work")
    for phase, floor in (("dispatch", "dispatch"), ("compute", "floor_us"), ("combine", "combine")):
        require(row[phase + "_us"] + 1e-7 >= route[floor], f"{key} {phase} floor")
    phases = row["dispatch_us"] + row["compute_us"] + row["combine_us"]
    require(abs(phases - row["moe_us"]) < 1e-7, "MoE phase accounting")
    require(abs(phases + row["attention_us"] - row["total_us"]) < 1e-7, "joint phase accounting")
    require(0 < row["attention_us"] and row["total_us"] <= row["drain_us"], "completion order")


def summarize(records):
    index = {(r["step"], r["window"], r["policy"]): r for r in records}
    expected = set(product(range(112, 128), WINDOWS, POLICIES))
    require(len(records) == len(index) and index.keys() == expected, "incomplete or duplicate pairs")
    summary = []
    for policy in POLICIES:
        rows = [r for r in records if r["policy"] == policy]
        controls = [index[r["step"], r["window"], "S"] for r in rows]
        times = {k: mean(r[k] for r in rows) for k in
                 ("nominal_us", "moe_us", "attention_us", "total_us", "drain_us")}
        used = sum(r["used"] for r in rows)
        ready = sum(r["used_ready"] for r in rows)
        ratio = times["total_us"] / mean(r["total_us"] for r in controls)
        wins = sum(r["total_us"] < c["total_us"] for r, c in zip(rows, controls))
        summary.append(dict(policy=policy, pairs=len(rows), **times,
                            useful_ready_pct=100 * ready / used if used else None,
                            reduction_vs_S_pct=100 * (1 - ratio), faster_than_S=wins))
    return summary


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tp1", type=Path, default=WORK / "tp1/source")
    p.add_argument("--steps", type=Path, default=ARTIFACT / "sampled_inputs/seed17/bpd32/step_inputs.json")
    p.add_argument("--mapping", type=Path, default=WORK / "tp2/camera_ready_pack" / TOPO /
                   "runtime_windows/ours_dynamic_windows_bpd32.json")
    p.add_argument("--tp3", type=Path, default=WORK / "tp3/final/tp3_metrics.csv")
    p.add_argument("--engine", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--output", type=Path, default=BASE / "results")
    args = p.parse_args()
    if args.jobs < 1:
        p.error("--jobs must be positive")
    engine = args.engine or Path((BASE / "engine.txt").read_text().strip())
    engine = engine.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    (out / "empty.trace").write_text("# no offline traffic\n")
    shutil.copyfile(HERE / "hbm.yaml", out / "hbm.yaml")
    digests = {"engine": sha(engine), "library": sha(engine.with_name("libramulator.so")),
               "hbm": sha(out / "hbm.yaml")}
    routes = prepare_routes(args.steps, args.mapping, args.tp3, digests)
    stats = prepare_traces(args.tp1, out / "trace", digests)
    metadata = dict(die=DIE, sha256=digests, routes=routes, stats=stats)
    (out / "inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")

    # A shell set up for TP1 may still point at the read-only conference backend.
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(engine.parent) + (
        os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )

    def replay(job):
        route, w, policy = job
        argv = [w, policy, route["step"], route["calls"], *route["traffic"], route["floor_us"],
                route["dispatch"], route["combine"]]
        stdout = subprocess.check_output([engine, *map(str, argv)], cwd=out, text=True, env=env)
        row = json.loads(stdout)
        check(row, stats[policy[0]][w], route, w, policy)
        (out / "raw" / f"{w}_{policy}_{route['step']}.json").write_text(stdout)
        return row

    jobs = list(product(routes, WINDOWS, POLICIES))
    print(f"Replaying {len(jobs)} independent scenarios", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(replay, jobs))
    summary = summarize(records)
    write_csv(out / "samples.csv", records)
    write_csv(out / "summary.csv", summary)
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    main()
