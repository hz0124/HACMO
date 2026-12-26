"""Run the paired Figure 9 GPU-fabric sensitivity on the conference MoE routes."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from hacmo.overall.experiments.gpu_network.model import (
    DOMAIN, HERE, PAPER, RANKS, ROOT, STEPS, compare, tp16, traffic, windows, workload,
)
from supernode_sim.tracegen.chakra import write_moe_p2p_et

WORK = ROOT / "ae/work/gpu_network"
RUNTIME = ROOT / "ae/work/tp2/camera_ready_pack_overall/16w_4x4_rail_500/mapping_inputs/runtime"
CONFIGS = ROOT / "supernode_sim/configs/astra"


def write_csv(path, records):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def traces(out, build, dispatch, combine):
    prefix = write_moe_p2p_et(
        astra_sim_dir=build / "astra-sim", output_dir=out.parent, trace_prefix=out.name,
        num_ranks=RANKS, dispatch_matrices=dispatch, combine_matrices=combine,
        window_stats=[{} for _ in dispatch], mapping={},
        expert_compute_us_per_token=0, attention_us_per_die=0,
    )
    digest = sha256()
    for rank in range(RANKS):
        digest.update(sha256(Path(f"{prefix}.{rank}.et").read_bytes()).digest())
    return digest.hexdigest()


def rank_cycles(log):
    pairs = re.findall(r"sys\[(\d+)\], Comm time: (\d+)", log)
    values = {int(rank): int(ns) for rank, ns in pairs}
    if len(pairs) != RANKS or set(values) != set(range(RANKS)):
        raise ValueError("Expected one communication time for each of the 256 ranks")
    return [values[i] for i in range(RANKS)]


def simulate(binary, prefix, config, directory):
    directory.mkdir()
    with (directory / "astra.log").open("x") as log:
        subprocess.run(
            [str(binary), f"--workload-configuration={prefix}",
             f"--system-configuration={CONFIGS / 'system/p2p_only.json'}",
             f"--remote-memory-configuration={CONFIGS / 'remote_memory/no_memory_expansion.json'}",
             f"--network-configuration={config}"],
            cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    # Statistics.cc also writes to stdout, where messages can interleave
    # with the asynchronous logger. Read its dedicated file sink instead.
    return rank_cycles((directory / "log/log.log").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--build", type=Path, default=WORK / "build")
    parser.add_argument("--out", type=Path, default=WORK / "results")
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 7))
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 16, 64], choices=(16, 32, 64))
    args = parser.parse_args()
    batches = list(dict.fromkeys(args.batches))
    build, out = args.build.resolve(), args.out.resolve()
    binary = build / "astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
    if not binary.is_file():
        parser.error("First run the experiment's build.sh")
    tail = windows(args.runtime)
    out.mkdir(parents=True)
    control = out / "traces/control"
    empty = [{} for _ in tail]
    control_sha = traces(control, build, empty, empty)
    configs = {}
    for p in DOMAIN:
        configs[p, "paper"] = HERE.parents[1] / f"configs/network/{PAPER[p]}.yaml"
        for variant in ("flat", "lite"):
            configs[p, variant] = HERE / f"{p}_{variant}.yaml"

    def run(prefix, pair):
        p, variant = pair
        return simulate(binary, prefix, configs[pair], out / f"{prefix.name}_{p}_{variant}")

    # Use identical step walls for all batches. Each fabric has its own control.
    network, rank_data, stages = {}, [], []
    with ThreadPoolExecutor(args.jobs) as pool:
        walls = dict(zip(configs, pool.map(partial(run, control), configs)))
        for batch in batches:
            dispatch, combine, compute = workload(tail, batch)
            prefix = out / f"traces/b{batch}"
            digest = traces(prefix, build, dispatch, combine)
            for p in DOMAIN:
                stages.extend(tp16(p, batch)[2])
            for pair, raw in zip(configs, pool.map(partial(run, prefix), configs)):
                p, variant = pair
                control_ns, raw_ns = max(walls[pair]), max(raw)
                if raw_ns <= control_ns:
                    raise ValueError("Trace did not exceed its matched control")
                disp, ext = traffic(dispatch, DOMAIN[p])
                comb, back = traffic(combine, DOMAIN[p])
                if (comb, back) != (2 * disp, 2 * ext):
                    raise ValueError("Combine volume must be twice the reversed dispatch")
                rank_data.extend(dict(platform=p, batch=batch, fabric=variant, rank=i,
                                      raw_ns=value, control_ns=walls[pair][i])
                                 for i, value in enumerate(raw))
                record = dict(platform=p, batch=batch, fabric=variant,
                              dispatch_bytes=disp, combine_bytes=comb,
                              cross_fraction_by_placement=ext / disp,
                              compute_us=compute, raw_ns=raw_ns, control_ns=control_ns,
                              comm_us=(raw_ns - control_ns) / STEPS / 1000,
                              trace_sha256=digest, control_sha256=control_sha)
                network[p, batch, variant] = record
                print(f"{p} B{batch} {variant}: {record['comm_us']:.7f} us MoE communication", flush=True)
    write_csv(out / "cycles.csv", rank_data)
    write_csv(out / "network.csv", list(network.values()))
    write_csv(out / "tp16.csv", stages)
    results = compare(network, batches)
    write_csv(out / "overall.csv", results)
    print(f"Matched paper rows and generated {len(results)} comparisons in {out}")


if __name__ == "__main__":
    main()
