"""Summarize a complete prefetch-window experiment, including unfavorable cases."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from .run import GRID, REFERENCE, VARIANTS, extract, read, require

ORDER = ("frozen", "full", "communication", "zero")


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(times, frozen):
    o, c, s = (times[m] for m in "OCS")
    return dict(O_vs_C_reduction_pct=100 * (1 - o / c), C_over_O=c / o,
                O_vs_S_reduction_pct=100 * (1 - o / s),
                O_minus_frozen_us=o - frozen, O_vs_frozen_change_pct=100 * (o / frozen - 1))


def collect(directory, cell, paired):
    main, timing = [], []
    signatures = {}
    ctx, side, batch = cell
    for name in ORDER:
        group = dict(context=ctx, side=side, batch=batch, variant=name)
        for method in ("OCSB" if paired else "O"):
            subdir = name if method == "O" else f"{name}-{method}"
            task = json.loads((directory / f"{subdir}.json").read_text())
            data = json.loads((directory / subdir / "result.json").read_text())
            require(all(task[k] == data[k] for k in ("cell", "variant", "lead_us", "mapping", "hardware"))
                    and tuple(data["cell"]) == cell and data["variant"] == name
                    and task["reference"]["method"] == method, f"Unexpected task in {directory}/{subdir}")
            value = data[method + "_us"]
            require(math.isfinite(value) and value > 0, "Invalid exposure")
            signature = (data["trace_sha256"], data["mapping"], data["hardware"])
            if name == "frozen":
                signatures[method] = signature
                require(abs(value / task["controls"][method] - 1) <= 0.05,
                        f"Frozen replay differs by over 5% for {cell}/{method}")
            require(signature == signatures[method], "Inputs changed between windows")
            if method == "O":
                lead = group["lead_us"] = data["lead_us"]
                times = task["controls"].copy()
                if name == "frozen":
                    frozen = value
                    controls = times.copy()
                windows = data["prefetch"]
                require(len(windows) == 6 and len({w["window"] for w in windows}) == 6 and
                        sum(w["requests"] for w in windows) == int(task["reference"]["prefetch_transfers"]),
                        "Incomplete window timing")
                timing.extend({**group, **w} for w in windows)
            require(data["lead_us"] == lead and task["controls"] == controls, "Inconsistent controls")
            times[method] = value
        main.append(dict(**group, controls="paired" if paired else "fixed",
                         **{k + "_us": times[k] for k in "BCSO"}, **compare(times, frozen),
                         O_source_us=controls["O"], prefetches=sum(w["requests"] for w in windows),
                         late=sum(w["late"] for w in windows), last_hbm_us=max(w["last_hbm_us"] for w in windows)))
    return main, timing


def aggregate(rows):
    for name in ORDER:
        group = [r for r in rows if r["variant"] == name]
        yield dict(variant=name, cells=len(group), controls=group[0]["controls"],
                   mean_O_vs_C_pct=mean(r["O_vs_C_reduction_pct"] for r in group),
                   max_O_vs_C_pct=max(r["O_vs_C_reduction_pct"] for r in group),
                   mean_C_over_O=mean(r["C_over_O"] for r in group),
                   mean_O_vs_S_pct=mean(r["O_vs_S_reduction_pct"] for r in group),
                   slower_than_C=sum(r["O_us"] > r["C_us"] for r in group),
                   slower_than_S=sum(r["O_us"] > r["S_us"] for r in group))


def project_cp2(rows):
    """Apply the paper's fixed analytical CP overhead to per-die batch 64."""
    model = json.loads((REFERENCE.parent / "hybrid/metadata.json").read_text())["cp_model"]
    cp_us = model["cp2_latency_us"]
    cp_bytes = model["element_bytes"] * 64 * model["vector_dim"] * model["topk"] // 2
    require(cp_bytes == model["cp2_bytes"] and math.isclose(
        cp_us, cp_bytes * model["cp2_hops"] / (model["bandwidth_tbps"] * 1e6)), "Invalid CP2 model")
    frozen = {(r["context"], r["side"]): r["O_us"] + cp_us for r in rows
              if r["batch"] == 64 and r["variant"] == "frozen"}
    require(bool(frozen), "CP2 projection requires a batch-64 replay")
    for row in rows:
        if row["batch"] != 64:
            continue
        times = {k: row[k + "_us"] + cp_us for k in "BCSO"}
        yield dict(context=row["context"], side=row["side"], batch="128+CP2",
                   variant=row["variant"], lead_us=row["lead_us"], controls=row["controls"],
                   result_class="hybrid_simulator_plus_analytical_cp", analytical_cp_us=cp_us,
                   **{k + "_us": v for k, v in times.items()},
                   **compare(times, frozen[row["context"], row["side"]]))


def project_figure9a(rows):
    """Replace only the TP1 exposure in the archived DeepSeek 8K B32 decode point."""
    cell = ("8k", 68, 32)
    group = [r for r in rows if (r["context"], int(r["side"]), int(r["batch"])) == cell]
    paired = {r["variant"]: r for r in group}
    require(len(group) == len(ORDER) and set(paired) == set(ORDER)
            and all(r["controls"] == "paired" for r in group),
            "Figure 9(a) requires all four paired leads for 8k,68,32")

    yield from estimate_figure9a({name: paired[name] for name in ORDER})


def estimate_figure9a(paired):
    """Hold all other components fixed and substitute the B and O exposures."""
    from hacmo.overall.scripts.run_overall_rebuttal import ATTENTION_TP1_METHOD, MODELS

    tp1 = extract(read(REFERENCE / "tp1_audited_metrics.csv"), ("8k", 68, 32))
    if "frozen" in paired:
        require(float(paired["frozen"]["lead_us"]) == float(tp1["O"]["preceding_phase_us_per_window"]),
                "Frozen lead differs from the TP1 reference")
    overall = read(REFERENCE.parents[1] / "overall/simulated_layers.csv")
    keys = {"dgx", "ls_vllm", "hacmo"}
    point = [r for r in overall if r["scenario"] == "model_compare" and r["model_key"] == "deepseek_v32"
             and r["phase"] == "decode" and int(r["context_len"]) == 8192
             and int(r["batch_per_worker"]) == 32 and r["baseline_key"] in keys]
    base = {r["baseline_key"]: float(r["tpot_ms"]) for r in point}
    require(len(point) == len(keys) and set(base) == keys and len({r["global_batch"] for r in point}) == 1,
            "Missing or inconsistent Figure 9(a) references")
    layers = MODELS["deepseek_v32"].layers
    for name, row in paired.items():
        lead = float(row["lead_us"])
        require(math.isfinite(lead) and lead >= 0, "Invalid lead time")
        ms = base.copy()
        for key in ("ls_vllm", "hacmo"):
            method = ATTENTION_TP1_METHOD[key]
            exposure = float(row[method + "_us"])
            require(math.isfinite(exposure) and exposure > 0, "Invalid TP1 exposure")
            # The replay already removed the lead. Preserve MoE and the attention collective.
            ms[key] += layers * (exposure - float(tp1[method]["mean_exposed_us"])) / 1000
        require(all(math.isfinite(t) and t > 0 for t in ms.values()), "Invalid projected TPOT")
        yield dict(variant=name, lead_us=lead, B_us=row["B_us"], O_us=row["O_us"],
                   dgx_ms=ms["dgx"], ls_vllm_ms=ms["ls_vllm"], hacmo_ms=ms["hacmo"],
                   hacmo_vs_dgx=ms["dgx"] / ms["hacmo"], hacmo_vs_ls_vllm=ms["ls_vllm"] / ms["hacmo"])


def summarize(out, cp2=False):
    meta = json.loads((out / "inputs.json").read_text())
    cells = list(map(tuple, meta["cells"]))
    require(set(meta["variants"]) == set(VARIANTS) and
            ((len(cells) == len(GRID) and set(cells) == set(GRID)) or
             (len(cells) == 1 and cells[0] in GRID)), "Unexpected experiment grid")
    rows, windows = [], []
    for cell in cells:
        ctx, side, batch = cell
        directory = out / f"{ctx}_{side}x{side}_b{batch}"
        main, timing = collect(directory, cell, meta.get("paired", False))
        rows.extend(main)
        windows.extend(timing)
    write(out / "summary.csv", rows)
    write(out / "windows.csv", windows)
    write(out / "aggregate.csv", list(aggregate(rows)))
    if cp2:
        projected = list(project_cp2(rows))
        write(out / "cp2_projection.csv", projected)
        write(out / "hybrid_aggregate.csv", list(aggregate(rows + projected)))
    print((out / "aggregate.csv").read_text(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cp2", action="store_true", help="also project the B64 rows in a separate CSV")
    mode.add_argument("--figure9a", action="store_true",
                      help="estimate the DeepSeek 8K B32 speedups from a paired summary.csv")
    args = parser.parse_args()
    if args.figure9a:
        output = args.out / "figure9a_estimate.csv"
        write(output, list(project_figure9a(read(args.out / "summary.csv"))))
        print(output.read_text(), end="")
    else:
        summarize(args.out, args.cp2)
