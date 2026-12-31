"""Replay the same per-batch TP2 traces on the stock and instrumented networks."""

import argparse
import csv
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare import PREFIXES, TOPOLOGIES, trace_dir, verify

ROOT = Path(__file__).resolve().parents[4]
GRID = [(t, b) for t in TOPOLOGIES for b in (16, 32, 64, 128)]
POLICIES = ("port_exit", "greedy_port", "greedy_lane", "lane_exit", "alg2_online",
            "alg2_no_reuse", "rail_budget", "alg2_eps1")
# The unmodified network and the instrumented pass-through both run the idle ET.
RUNS = ("stock", "off", "stock_idle", "off_idle", *POLICIES)
TCMALLOC = Path("/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4")


def check_runtime():
    if not TCMALLOC.is_file():
        raise FileNotFoundError("Install libtcmalloc-minimal4 for the replay.")


def ranks(log, field):
    values = {}
    for rank, time in re.findall(r"sys\[(\d+)\], " + field + r" time: (\d+)", log):
        if values.setdefault(int(rank), int(time)) != int(time):
            raise ValueError(f"Inconsistent {field} time for rank {rank}")
    if set(values) != set(range(256)):
        raise ValueError(f"Incomplete {field} report")
    return tuple(values[i] for i in range(256))


def run(work, tp2, topology, batch, label, *, case=None):
    cell = f"{topology}_{batch}"
    folder = work / "runs" / cell / label
    directory = trace_dir(tp2, topology, batch)
    if case is not None:
        directory = work / "inputs" / cell / case
        folder = work / "matched_runs" / cell / case / label
    folder.mkdir(parents=True, exist_ok=False)
    name = label.removesuffix("_idle")
    binary = "stock" if name == "stock" else "online"
    policy = {"stock": "off", "alg2_eps1": "alg2_online"}.get(name, name)
    prefix = PREFIXES[int(label.endswith("_idle"))]
    traces = directory / prefix
    network = ROOT / "hacmo/moe/configs/network"
    config = network / ("hierarchical_" + topology.replace("_rail", "_mesh_rail") + ".yaml")
    astra = ROOT / "supernode_sim/configs/astra"
    command = [
        work / "bin" / binary,
        f"--workload-configuration={traces}",
        f"--system-configuration={astra}/system/p2p_only.json",
        f"--remote-memory-configuration={astra}/remote_memory/no_memory_expansion.json",
        f"--network-configuration={config}",
    ]
    env = dict(os.environ, ALG_POLICY=policy, ALG_NS="20", ALG_BETA="0.5",
               ALG_EPS="1" if name == "alg2_eps1" else "0.01", ALG_PIPE="20",
               LD_PRELOAD=str(TCMALLOC))
    env["ALG_FIRST_STEP"] = "0" if case in ("A", "L") else "112"
    env.pop("ALG_PLAN", None)
    if policy == "plan_lane":
        env["ALG_PLAN"] = str(directory / "plan.txt")
    path = folder / "astra.log"
    with path.open("x") as log:
        subprocess.run(command, env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    text = path.read_text()
    if binary == "online" and "SIDE_IO_OK " not in text:
        raise ValueError(f"Missing accounting checks in {path}")
    comm = ranks(text, "Comm")
    print(topology, batch, f"{case}/{label}" if case else label, max(comm), "ns", flush=True)
    return comm, ranks(text, "Wall")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp2", type=Path, default=ROOT / "ae/work/tp2")
    parser.add_argument("--work", type=Path, default=ROOT / "ae/work/online")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    check_runtime()
    verify(args.tp2, args.jobs)
    work = args.work.resolve()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {(t, b, name): pool.submit(run, work, args.tp2, t, b, name)
                   for t, b in GRID for name in RUNS}
        results = {key: task.result() for key, task in pending.items()}

    rows = []
    for t, b in GRID:
        for suffix in ("", "_idle"):
            if results[t, b, "stock" + suffix] != results[t, b, "off" + suffix]:
                raise ValueError(f"Pass-through timing mismatch for {t} B{b}{suffix}")
        row = {"topology": t, "batch_size": b}
        for name in ("stock_idle", "stock", *POLICIES):
            row[name + "_ns"] = max(results[t, b, name][0])
        rows.append(row)
    with (work / "timings.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
