"""Run TP1 from profiles with the modeled MoE layer as the prefetch window."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import mean

from hacmo.attention.tp1_core import generate_audited_tp1_pack as tp1
from . import report, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp3", type=Path, default=Path("ae/expected-results/tp3/tp3_metrics.csv"))
    parser.add_argument("--cell", type=run.cell_arg, help="one CONTEXT,SIDE,BATCH, e.g. 8k,68,32")
    parser.add_argument("--out", type=Path, default=Path("ae/work/tp1-full-moe"))
    parser.add_argument("--plan", action="store_true", help="check TP3 and display the lead times only")
    args = parser.parse_args(argv)
    cells = [args.cell] if args.cell else run.GRID
    batches = sorted({cell[2] for cell in cells})
    leads = tp1._load_preceding_phase_us(args.tp3, topology=run.TOPOLOGY, method="full_tp2", batches=batches)
    for batch, lead in leads.items():
        print(f"B{batch}  B/C/S/O  full_tp2.total_us = {lead:.6f} us", flush=True)
    if args.plan:
        return

    out = args.out.resolve()
    for root in ("ae/data", "ae/expected-results", "ae/work/tp1"):
        run.require(not out.is_relative_to(Path(root).resolve()), "Choose a separate output root")
    run.require(not out.exists(), "Choose a new output directory")
    out.mkdir(parents=True, exist_ok=False)
    source = out / "source"
    options = ["--profile-dir", "ae/data/tp1/profiles", "--output-root", str(source),
               "--preceding-phase-csv", str(args.tp3), "--preceding-phase-method", "full_tp2",
               "--preceding-phase-topology", run.TOPOLOGY]
    if args.cell:
        ctx, side, batch = args.cell
        options += ["--context-groups", ctx, "--array-sides", str(side), "--batch-sizes", str(batch)]
    tp1.generate_pack(tp1._parser().parse_args(options))
    summarize(out, cells, leads)
    if not args.cell:
        from hacmo.attention.tools import build_tp1_hybrid_cp_pack as hybrid
        hybrid.build_pack(hybrid._parser().parse_args(
            ["--source-pack", str(source), "--output-root", str(out / "final")]))
        table = run.read(out / "final/csv/tp1_hybrid_cp2_summary.csv")
        reduction = mean(100 * (1 - float(r["O_us"]) / float(r["C_us"])) for r in table)
        print(f"Figure 10 mean latency reduction vs C ({len(table)} cells including CP2): {reduction:.2f}%")


def summarize(out, cells, leads):
    metrics = run.read(out / "source/csv/tp1_audited_metrics.csv")
    reference = run.read(run.REFERENCE / "tp1_audited_metrics.csv")
    rows = {}
    for cell in cells:
        ctx, side, batch = cell
        methods = run.extract(metrics, cell)
        lead = leads[batch]
        run.verify_inputs(cell, methods, run.extract(reference, cell), lead)
        times = {k + "_us": float(methods[k]["mean_exposed_us"]) for k in "BCSO"}
        run.require(all(math.isfinite(t) and t > 0 for t in times.values()), f"Invalid exposure for {cell}")
        rows[cell] = dict(context=ctx, side=side, batch=batch, variant="full", controls="paired",
                          lead_us=lead, **times, O_vs_C_reduction_pct=100 * (1 - times["O_us"] / times["C_us"]))
    report.write(out / "summary.csv", list(rows.values()))
    print((out / "summary.csv").read_text(), end="")
    point = rows.get(("8k", 68, 32))
    if point:
        estimate = list(report.estimate_figure9a({"full": point}))
        report.write(out / "figure9a_estimate.csv", estimate)
        print("Figure 9(a) estimate with other costs fixed")
        print((out / "figure9a_estimate.csv").read_text(), end="")


if __name__ == "__main__":
    main()
