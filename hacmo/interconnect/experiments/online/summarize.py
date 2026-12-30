"""Compute MoE reductions and Figure 9(a) estimates from raw rank maxima."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from prepare import _EXPECTED
from replay import GRID, POLICIES, ROOT

REFERENCE = ROOT / "ae/expected-results"
TIMINGS = Path(__file__).with_name("timings.csv")
MATCHED = TIMINGS.with_name("matched.csv")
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


def matched_inputs(path, raw, rail):
    """Compare grants within each traffic set, and normalize window plans to the paper Rail."""
    steps = {"A": 128, "L": 16, "P": 16, "R": 16, "T": 16}
    rows = read(path)
    if {r["input"] for r in rows} != set(steps):
        raise ValueError("Expected the five input sets A/L/P/R/T")
    inputs = {s: by_cell([r for r in rows if r["input"] == s]) for s in steps}
    for k in GRID:
        # P and R differ only in the source batch, so B64 is a built-in control.
        if k[1] == 64 and dict(inputs["P"][k], input="R") != inputs["R"][k]:
            raise ValueError(f"B64 source control mismatch at {k}")
        t = inputs["T"][k]
        if t["trace_sha256"] != _EXPECTED[k]:
            raise ValueError(f"TP2 trace mismatch at {k}")
        for field, ref in (("idle", "stock_idle"), ("off", "stock"),
                           ("rail_budget", "rail_budget"), ("lane_exit", "lane_exit"),
                           ("alg2_online", "alg2_online")):
            if t[field + "_ns"] != raw[k][ref + "_ns"]:
                raise ValueError(f"TP2 {field} timing mismatch at {k}")

    print("\nInput   Window lane vs archived Rail   Algorithm 2 vs fixed   wins")
    for s, count in steps.items():
        planned, live = [], []
        for k, row in inputs[s].items():
            idle = int(row["idle_ns"])
            comm = {p: (int(row[p + "_ns"]) - idle) / (1000 * count)
                    for p in ("off", "plan_lane", "rail_budget", "lane_exit", "alg2_online")}
            if idle < 0 or min(comm.values()) <= 0:
                raise ValueError(f"Invalid communication time for {s} at {k}")
            expert = float(rail[k]["compute_us"])
            # Only the window-plan diagnostic uses the archived communication scale.
            scaled = float(rail[k]["communication_us"]) * comm["plan_lane"] / comm["off"]
            planned.append(100 * (1 - (expert + scaled) / float(rail[k]["total_us"])))
            live.append(100 * (1 - (expert + comm["alg2_online"]) / (expert + comm["rail_budget"])))
        wins = sum(x > 0 for x in live)
        print(f"{s:5} {mean(planned):27.2f}% {mean(live):21.2f}%   {wins}/{len(live)}")


def summarize(path, matched_path=None):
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
        # The projection has no slotted fixed-port control.
        matched = "-"
        if name != "published_full":
            matched = f'{mean(reductions(values, totals["rail_budget"])):.2f}%'
        print(f"{name:18} {rail_gain:7.2f}% {matched:>15} {dgx:12.3f} {ls:9.3f}")
    delta = reductions(totals["alg2_online"], totals["lane_exit"])
    print(f"Algorithm 2 vs online lane_exit, mean MoE latency reduction: {mean(delta):.2f}%")
    if path != TIMINGS and raw != by_cell(read(TIMINGS)):
        raise ValueError("Replay differs from timings.csv. Compare the raw rank maxima.")
    if matched_path is not None:
        matched_inputs(matched_path, raw, rail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", nargs="?", type=Path, default=TIMINGS)
    parser.add_argument("--matched", type=Path, nargs="?", const=MATCHED,
                        help="Compare recorded input controls and check TP2 replay timings.")
    args = parser.parse_args()
    summarize(args.timings, args.matched)
