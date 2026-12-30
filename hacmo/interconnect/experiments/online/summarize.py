"""Compute MoE reductions and Figure 9(a) estimates from raw rank maxima."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from replay import GRID, POLICIES, ROOT

REFERENCE = ROOT / "ae/expected-results"
TIMINGS = Path(__file__).with_name("timings.csv")
LAYERS = 58


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def by_cell(rows):
    cells = {(r["topology"], int(r["batch_size"])): r for r in rows}
    if len(cells) != len(rows) or set(cells) != set(GRID):
        raise ValueError("Expected one row per topology and per-die batch size")
    return cells


def reductions(totals, baseline):
    return [100 * (1 - totals[cell] / baseline[cell]) for cell in GRID]


def estimate(communication):
    """Substitute only DeepSeek HACMO's MoE communication in the model comparison."""
    rows = read(REFERENCE / "overall/simulated_layers.csv")
    rates = {}
    for r in rows:
        if r["scenario"] != "model_compare":
            continue
        model, method = r["model_key"], r["baseline_key"]
        rate = float(r["throughput_tps"])
        if (model, method) == ("deepseek_v32", "hacmo"):
            if (r["topology"], r["batch_per_worker"], r["context_len"]) != ("ls_16w4x4", "32", "8192"):
                raise ValueError("Unexpected DeepSeek Figure 9(a) configuration")
            batch = int(r["global_batch"])
            delta = communication["16w_4x4_rail_500", 32] - float(r["moe_communication_us"])
            tpot_ms = batch * 1000 / rate + LAYERS * delta / 1000
            rate = batch * 1000 / tpot_ms
        rates.setdefault(model, {})[method] = rate
    return [max(r["hacmo"] / r[key] for r in rates.values()) for key in ("dgx", "ls_vllm")]


def summarize(path):
    raw = by_cell(read(path))
    bars = read(REFERENCE / "tp3/tp3_metrics.csv")
    rail = by_cell([r for r in bars if r["bar_key"] == "rail_tp2"])
    full = by_cell([r for r in bars if r["bar_key"] == "full_tp2"])
    baseline = {k: float(r["total_us"]) for k, r in rail.items()}
    totals = {"published_full": {k: float(r["total_us"]) for k, r in full.items()}}
    comm = {"published_full": {k: float(r["communication_us"]) for k, r in full.items()}}
    for name in ("stock", *POLICIES):
        # Subtract the control once per 16-step segment, then convert ns to us.
        comm[name] = {k: (int(r[name + "_ns"]) - int(r["stock_idle_ns"])) / 16000
                      for k, r in raw.items()}
        if min(comm[name].values()) <= 0:
            raise ValueError(f"Nonpositive communication time for {name}")
        if name == "stock":
            for k in GRID:
                if abs(comm[name][k] - float(rail[k]["communication_us"])) > 0.51e-6:
                    raise ValueError(f"Fixed Rail does not reproduce the archived timing at {k}")
            continue
        totals[name] = {k: float(rail[k]["compute_us"]) + comm[name][k] for k in GRID}

    print("Policy              vs Rail   vs slotted Rail    peak/DGX   peak/LS")
    for name, values in totals.items():
        dgx, ls = estimate(comm[name])
        rail_gain = mean(reductions(values, baseline))
        matched = mean(reductions(values, totals["rail_budget"]))
        print(f"{name:18} {rail_gain:7.2f}% {matched:14.2f}% {dgx:12.3f} {ls:9.3f}")
    delta = reductions(totals["alg2_online"], totals["lane_exit"])
    print(f"Algorithm 2 vs online lane_exit, mean MoE latency reduction: {mean(delta):.2f}%")
    if path != TIMINGS and raw != by_cell(read(TIMINGS)):
        raise ValueError("Replay differs from timings.csv. Compare the raw rank maxima.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", nargs="?", type=Path, default=TIMINGS)
    summarize(parser.parse_args().timings)
