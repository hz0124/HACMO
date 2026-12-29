"""Replay Figures 11, 12 and 9 with 96 requests per offline trace source.

Use --stage plan to inspect the solves before running. The recorded 16w B128
replay used TCMalloc after a glibc abort. Both HACMO variants matched separate
glibc replays in compute, communication and total time.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from statistics import mean

from hacmo.moe.scripts import run_camera_ready_tp2 as tp2

ROOT = tp2.REPO_ROOT
DATA = ROOT / "ae/data"
REF = ROOT / "ae/expected-results"
WORK = ROOT / "ae/work/moe_mapping_budget"
BATCHES = (16, 32, 64, 128)
TOPOLOGIES = {"4w_8x8_rail_900": "ls_4w8x8", "16w_4x4_rail_500": "ls_16w4x4"}


def fixed_budget():
    """Select the two existing solves, including their original hash checks."""
    config = json.loads(tp2.MANIFEST_PATH.read_text(encoding="utf-8"))
    solves = config["static_mapping_solves"]
    selected = {k: v for k, v in solves.items() if v["library_max_requests"] == 96}
    by_topology = {spec["solver_topology"]: k for k, spec in selected.items()}
    if len(selected) != len(TOPOLOGIES) or by_topology.keys() != TOPOLOGIES.keys():
        raise ValueError("Expected one cap-96 placement per evaluation topology")
    config["cell_mapping_provenance"] = {
        topology: {str(b): key for b in BATCHES} for topology, key in by_topology.items()
    }
    config["static_mapping_solves"] = selected
    config.pop("authority", None)  # The conference CSV hash applies only to the original grid.
    config["version"] = "mapping-budget-96"
    return config


def placements(dry_run=False):
    # The conference CLI hardcodes its manifest path and plan label.
    manifest = WORK / "manifest.json"
    config = fixed_budget()
    manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    old_manifest, old_args, build_plan = tp2.MANIFEST_PATH, sys.argv, tp2.build_plan

    def sensitivity_plan(args):
        return {**build_plan(args), "version": config["version"]}

    try:
        tp2.MANIFEST_PATH = manifest
        tp2.build_plan = sensitivity_plan
        traces = DATA / "moe/cognitivecomputations/DeepSeek-R1-AWQ/mmlu"
        sys.argv = [tp2.__file__, "--trace-root", str(traces), "--work-root", str(WORK / "tp2")]
        if dry_run:
            sys.argv.append("--dry-run")
        tp2.main()
    finally:
        tp2.MANIFEST_PATH, sys.argv, tp2.build_plan = old_manifest, old_args, build_plan


def run(script, *args):
    subprocess.run([sys.executable, ROOT / "hacmo" / script, *args], check=True, cwd=ROOT)


def network():
    out = WORK / "tp3"
    pack = WORK / "tp2/camera_ready_pack"  # B64 runtime windows
    run("interconnect/scripts/run_tp3_experiment.py", "--tp2-results-dir", pack,
        "--output-root", out / "whole")
    run("interconnect/scripts/probe_lane_allocation.py", "--tp2-results-dir", pack,
        "--random-samples", "2", "--output-root", out / "probe")
    run("interconnect/scripts/build_lane_level_final_pack.py", "--whole-port-pack", out / "whole",
        "--lane-probe-dir", out / "probe", "--output-root", out / "final")


def overall():
    # Pair the replays with identical attention and GPU inputs. Only TP3 varies.
    support = DATA / "overall-support"
    source = WORK / "tp1/csv"
    source.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REF / "tp1/source/tp1_audited_metrics.csv", source / "tp1_audited_metrics.csv")
    for name, pack in (("control", REF / "tp3"), ("overall", WORK / "tp3/final")):
        run("overall/scripts/run_overall_rebuttal.py", "--output-root", WORK / name, "--skip-root-copy",
            "--tp1-final-pack", source.parent, "--tp1-support-pack", support / "tp1-support",
            "--tp1-context-16k-pack", support / "tp1-context-16k", "--tp1-profile-dir", DATA / "tp1/profiles",
            "--tp1-gpu-baseline-csv", REF / "tp1/source/tp1_gpu_measured_baseline.csv",
            "--deepseek-tp2-pack", WORK / "tp2/camera_ready_pack_overall",  # B32 GPU replay
            "--deepseek-tp3-pack", pack, "--qwen-tp2-pack", support / "qwen/tp2",
            "--qwen-tp3-pack", support / "qwen/tp3", "--llama-tp2-pack", support / "llama/tp2",
            "--llama-tp3-pack", support / "llama/tp3")


def summary():
    from ae.build_paper_results import grouped, one, read_csv

    keys = ("topology", "batch_size")
    moe = grouped(read_csv(WORK / "tp2/camera_ready_pack/paper_figures/paper_figure_summary.csv"), keys)
    net = grouped(read_csv(WORK / "tp3/final/tp3_metrics.csv"), keys)
    ref = grouped(read_csv(REF / "tp3/tp3_metrics.csv"), keys)
    rows = []
    for topology in TOPOLOGIES:
        for batch in BATCHES:
            k = topology, str(batch)
            vllm = one(moe[k], "method", "vllm")["total_us"]
            mapped = one(moe[k], "method", "ours_dynamic")["total_us"]
            for label, expected in (("naive_rail", vllm), ("rail_tp2", mapped)):
                if float(one(net[k], "bar_key", label)["total_us"]) != float(expected):
                    raise ValueError(f"TP2/TP3 mismatch at {k} for {label}")
            rows.append({
                "topology": topology, "batch_per_die": batch, "vllm_us": vllm,
                "moentwine_us": one(moe[k], "method", "moentwine")["total_us"],
                "static_us": one(moe[k], "method", "ours_static")["total_us"],
                "mapped_us": mapped,
                "crossbar_us": one(net[k], "bar_key", "crossbar_tp2")["total_us"],
                "full_us": one(net[k], "bar_key", "full_tp2")["total_us"],
                "conference_mapped_us": one(ref[k], "bar_key", "rail_tp2")["total_us"],
                "conference_full_us": one(ref[k], "bar_key", "full_tp2")["total_us"],
            })
    for name in ("control", "overall"):
        data = read_csv(WORK / name / "data/simulated_layers.csv")
        sweep = grouped([p for p in data if p["scenario"] == "topology" and p["model_key"] == "deepseek_v32"],
                        ("topology", "batch_per_worker"))
        for r in rows:
            point = TOPOLOGIES[r["topology"]], str(r["batch_per_die"])
            # The Figure 9(d) sweep stops at B64.
            r[name + "_tpot_ms"] = (
                "" if point[1] == "128" else one(sweep[point], "baseline_key", "hacmo")["tpot_ms"]
            )
        panels = grouped([p for p in data if p["scenario"] == "model_compare"], ("model_key",))
        for base in ("dgx", "ls_vllm"):
            ratios = [float(one(g, "baseline_key", "hacmo")["throughput_tps"]) /
                      float(one(g, "baseline_key", base)["throughput_tps"]) for g in panels.values()]
            print(f"{name} vs {base}: max {max(ratios):.2f}x")
    with (WORK / "cells.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for method, base in (("mapped_us", "vllm_us"), ("full_us", "vllm_us"), ("full_us", "mapped_us")):
        gains = [100 * (1 - float(r[method]) / float(r[base])) for r in rows]
        print(f"{method} vs {base}: mean {mean(gains):.2f}%, max {max(gains):.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "tp2", "tp3", "overall", "summary", "all"), default="all")
    stage = parser.parse_args().stage
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONPATH"] = str(ROOT)
    os.environ["MPLCONFIGDIR"] = str(WORK / "matplotlib")
    if stage == "plan":
        placements(dry_run=True)
        return
    for label, action in (("tp2", placements), ("tp3", network), ("overall", overall), ("summary", summary)):
        if stage in ("all", label):
            action()


if __name__ == "__main__":
    main()
