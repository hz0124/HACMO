"""Run fixed-window sensitivity tests on direct Figure 10 cells."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import resource
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hacmo.attention.tp1_core import generate_audited_tp1_pack as tp1
from supernode_sim.backends.tp1_astra import _astra_binary
from .replay import require

REFERENCE = Path("ae/expected-results/tp1/source")
TOPOLOGY = "16w_4x4_rail_500"
VARIANTS = ("communication", "full", "zero", "frozen")
GRID = tuple(itertools.product(("8k", "16k"), (20, 68), (16, 32, 64)))
FOCUS = (("8k", 68, 32), ("8k", 20, 64), ("16k", 68, 64))


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def durations(batch, phase, tp3):
    rows = [r for r in tp3 if r["bar_key"] == "full_tp2" and
            r["topology"] == TOPOLOGY and float(r["batch_per_die"]) == batch]
    require(len(rows) == 1, f"Expected one full_tp2 row for B{batch}")
    row = rows[0]
    comm, total, compute = (float(row[k]) for k in ("communication_us", "total_us", "compute_us"))
    dispatch, combine = float(row["dispatch_us"]), float(row["combine_us"])
    require(all(math.isfinite(x) and x > 0 for x in (comm, total, compute, dispatch, combine, phase[batch]))
            and abs(total - compute - comm) <= 2e-6 and abs(comm - dispatch - combine) <= 2e-6,
            "Invalid TP3 times")
    return dict(communication=comm, full=total, frozen=phase[batch], zero=0.0)


def extract(rows, cell):
    side = cell[1]
    group = [r for r in rows if (r["context_group"], int(r["array_rows"]),
                                 int(r["batch_size"])) == cell and int(r["array_cols"]) == side]
    methods = {r["method"]: r for r in group}
    require(len(group) == 4 and set(methods) == set("BCSO"), f"Missing or duplicate row for {cell}")
    return methods


def verify(cell, controls, ref, lead):
    for key, row in controls.items():
        for field in ("mapping_fingerprint", "hardware_fingerprint", "logical_accesses",
                      "prefetched_accesses", "hbm_dram_bytes", "astra_communication_bytes"):
            require(row[field] == ref[key][field], f"{cell}/{key} differs for {field}")
        require(int(row["sampled_windows"]) == 6 and
                float(row["preceding_phase_us_per_window"]) == lead and
                math.isclose(float(row["mean_exposed_us"]), float(ref[key]["mean_exposed_us"]),
                             rel_tol=0, abs_tol=0.05 * float(ref[key]["mean_exposed_us"])),
                f"Unexpected sampling, lead time or latency for {cell}/{key}")


def prepare(args):
    source, data, out = args.source.resolve(), args.data.resolve(), args.out.resolve()
    cells = [args.cell] if args.cell else list(FOCUS) + [c for c in GRID if c not in FOCUS]
    require(all(not out.is_relative_to(p) for p in
                (source, data, Path("ae/expected-results").resolve())), "Choose a separate output root")
    require(not out.exists(), "Output directory already exists")
    require(args.jobs > 0, "Use at least one worker")
    require(json.loads((source / "validation.json").read_text())["status"] == "ok",
            "TP1 source pack did not pass its validation")
    meta = json.loads((REFERENCE / "metadata.json").read_text())
    known = meta["offline_solver"]["training_profile_hashes"] + [
        p["sha256"] for group in meta["heldout_profiles"].values() for p in group]
    profiles = data / "profiles"
    files = sorted(profiles.glob("*_profile.pkl"))
    require(sorted(map(tp1._sha256, files)) == sorted(known), "Unexpected TP1 profile inputs")
    frozen = data / "tp2_serving_epoch_astra_comm_only_summary.csv"
    require(tp1._sha256(frozen) == meta["preceding_phase"]["source_sha256"], "Wrong TP1 window input")
    phase = tp1._load_preceding_phase_us(frozen, topology=TOPOLOGY, method="ours_dynamic",
                                         batches=sorted({c[2] for c in cells}))
    tp3 = read(args.tp3)
    source_csv = source / "csv/tp1_audited_metrics.csv"
    controls = read(source_csv)
    reference_csv = REFERENCE / "tp1_audited_metrics.csv"
    reference = read(reference_csv)
    paths = dict(tp3=args.tp3, frozen=frozen, tp1=source_csv, reference=reference_csv)
    if not args.plan:
        paths.update(ramulator=Path(tp1._resolve_ramulator_exec()), astra=_astra_binary(Path("astra-sim")))
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if any(side == 68 for _, side, _ in cells):
            require(soft == resource.RLIM_INFINITY or soft >= 8192, "Raise ulimit -n to 8192")
    tasks = []
    for cell in cells:
        ctx, side, batch = cell
        times = durations(batch, phase, tp3)
        baseline = extract(controls, cell)
        verify(cell, baseline, extract(reference, cell), times["frozen"])
        label = f"{ctx}_{side}x{side}_b{batch}"
        print(label, times, flush=True)
        for name, method in itertools.product(VARIANTS, "OCSB" if args.paired else "O"):
            row = baseline[method]
            subdir = name if method == "O" else f"{name}-{method}"
            trace = source / "cases" / f"{label}_{method}" / "trace"
            mapping = source / "offline_mapping" / f"{side}x{side}_b{batch}" / f"mapping_{method}.json"
            require(mapping.is_file() and all((trace / f"{f}.jsonl.gz").is_file() for f in
                    ("layer_prefetches", "per_core_kv_accesses")), f"Missing TP1 source files for {label}/{method}")
            tasks.append(dict(
                cell=cell, variant=name, lead_us=times[name], source=str(source), profiles=str(profiles),
                out=str(out / label / subdir), ramulator=str(paths.get("ramulator", "")),
                mapping=row["mapping_fingerprint"], hardware=row["hardware_fingerprint"],
                reference=row, controls={k: float(r["mean_exposed_us"]) for k, r in baseline.items()}))
    if args.plan:
        return []
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(inputs={k: dict(path=str(p), sha256=tp1._sha256(p)) for k, p in paths.items()},
                    profiles=sorted(known), cells=cells, variants=VARIANTS, topology=TOPOLOGY,
                    jobs=args.jobs, paired=args.paired, python=sys.version)
    (out / "inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")
    jobs = []
    for task in tasks:
        path = Path(task["out"]).with_suffix(".json")
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(task, indent=2) + "\n")
        jobs.append(path)
    # Complete the three comparison cases first, then sweep the other cells by window.
    first = len(FOCUS) * len(VARIANTS) * (4 if args.paired else 1)
    return jobs[:first] + sorted(jobs[first:], key=lambda p: VARIANTS.index(p.stem.split("-")[0]))


def launch(path):
    print(f"Running {path.parent.name} {path.stem}", flush=True)
    cmd = [sys.executable, "-u", "-B", "-m", "hacmo.attention.experiments.prefetch_window.replay", str(path)]
    with path.with_suffix(".log").open("x") as stream:
        proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False)
    print(f"Completed {path.parent.name} {path.stem}, exit {proc.returncode}", flush=True)
    return proc.returncode


def cell_arg(s):
    ctx, side, batch = s.split(",")
    value = ctx, int(side), int(batch)
    if value not in GRID:
        raise argparse.ArgumentTypeError("Use CONTEXT,SIDE,BATCH, e.g. 8k,68,32")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("ae/work/tp1/source"))
    parser.add_argument("--data", type=Path, default=Path("ae/data/tp1"))
    parser.add_argument("--tp3", type=Path, default=Path("ae/expected-results/tp3/tp3_metrics.csv"))
    parser.add_argument("--cell", type=cell_arg, help="one CONTEXT,SIDE,BATCH, e.g. 8k,20,64")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--paired", action="store_true", help="also replay B, C and S at each lead time")
    parser.add_argument("--plan", action="store_true", help="validate inputs and print the schedule only")
    args = parser.parse_args()
    jobs = prepare(args)
    if jobs:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(launch, jobs))
        require(not any(results), "Some runs failed. See the individual logs")
        from .report import summarize
        summarize(args.out.resolve())


if __name__ == "__main__":
    main()
