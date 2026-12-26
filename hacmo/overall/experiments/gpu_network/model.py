"""Network-only sensitivity study for the DeepSeek decode rows of Figure 9."""

from __future__ import annotations

import csv
import json
from hashlib import sha256
from pathlib import Path

import yaml

from supernode_sim.tracegen.moe import (
    build_combine_matrices,
    build_dispatch_matrices,
    build_rank_compute_us,
    build_rank_expert_compute_tokens,
)
from supernode_sim.types import MoEConfig, SimulationConfig, WorkloadConfig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REFERENCE = ROOT / "ae/expected-results"
RANKS, HIDDEN, STEPS = 256, 7168, 16
BASIS = 32
PAPER = {"dgx": "dgx_h200_32x8", "nvl72": "nvl72_4x64"}
FABRICS = {p: yaml.safe_load((HERE / f"{p}_lite.yaml").read_text()) for p in PAPER}
DOMAIN = {p: conf["npus_count"][0] for p, conf in FABRICS.items()}


def windows(runtime: Path) -> list[dict]:
    """Read the two eight-step tail windows of the B32 Overall replay."""
    manifest = ROOT / "hacmo/moe/configs/camera_ready_tp2_manifest.json"
    expected = json.loads(manifest.read_text())["expected_input_hashes"][str(BASIS)]

    def read(name):
        raw = (runtime / f"{name}.json").read_bytes()
        if sha256(raw).hexdigest() != expected[name]:
            raise ValueError(f"{name} differs from the pinned B32 Overall input")
        return json.loads(raw)

    stats, routes = read("window_stats"), read("window_src_expert_counts")
    if len(stats) != len(routes):
        raise ValueError("Mismatched window counts")
    active = [(s, r) for s, r in zip(stats, routes) if sum(s["tokens_per_die"].values())]
    if len(active) != 16:
        raise ValueError("Expected 16 active windows")
    tail = []
    for start, (s, r) in zip((113, 121), active[-2:]):
        if (s["start_token_idx"], s["end_token_idx"]) != (start, start + 7):
            raise ValueError("Expected decode steps 113 through 128")
        counts = r["src_expert_counts"]
        if sum(s["tokens_per_die"].values()) != RANKS * BASIS * 8:
            raise ValueError("Use the B32 Overall runtime, not a TP3 or rescaled pack")
        if set(map(int, counts)) != set(range(RANKS)):
            raise ValueError("Missing or invalid source rank")
        # Preserve numerical rank order when the JSON object keys are lexical.
        ordered = {}
        for src in sorted(counts, key=int):
            dest = counts[src]
            if any(not 0 <= int(d) < RANKS or not isinstance(n, int) or n < 0
                   for d, n in dest.items()):
                raise ValueError("Invalid expert ID or assignment count")
            if sum(dest.values()) != 8 * s["tokens_per_die"][src]:
                raise ValueError(f"Inconsistent top-8 assignments for source {src}")
            ordered[src] = {d: dest[d] for d in sorted(dest, key=int)}
        tail.append({"src_expert_counts": ordered})
    return tail


def workload(tail: list[dict], batch: int):
    """Use the conference trace generator and H200 roofline on identical assignments."""
    cfg = SimulationConfig(
        workload=WorkloadConfig(layer_type="moe", batch_size=RANKS * batch),
        moe=MoEConfig(num_requests=RANKS * BASIS, window_size=8,
                      dispatch_bytes_per_hidden_elem=1, combine_bytes_per_hidden_elem=2,
                      compute_backend="roofline_h200", hidden_size=HIDDEN,
                      expert_intermediate_size=2048, h200_effective_tflops=1979,
                      h200_hbm_bw_tbps=4.8),
    )
    placement = {i: [i] for i in range(RANKS)}
    dispatch = build_dispatch_matrices(cfg, tail, placement)
    combine = build_combine_matrices(cfg, dispatch)
    tokens = build_rank_expert_compute_tokens(cfg, tail, placement)
    times = build_rank_compute_us(cfg, [], tokens)
    compute_us = sum(max(t) for t in times) / STEPS
    return dispatch, combine, compute_us


def traffic(matrices, width):
    """Count each non-local message once at the sender."""
    total = external = 0
    for matrix in matrices:
        for src, row in matrix.items():
            for dst, size in row.items():
                if dst == src or size <= 0:
                    raise ValueError("Invalid P2P flow")
                total += size
                if src // width != dst // width:
                    external += size
    return total, external


def tp16(platform: str, batch: int):
    """Compare the original four startups with eight synchronized XOR rounds."""
    payload = batch * HIDDEN * 2
    # The original attention rates differ from the original MoE switch rates.
    flat_rate, startup = (50, 3500) if platform == "dgx" else (1800, 1200)
    fabric = FABRICS[platform]
    width, count = fabric["npus_count"]
    if width * count != RANKS or width < 2 or width & (width - 1):
        raise ValueError("TP16 requires power-of-two domains covering 256 ranks")
    stages = []
    for mask in (1, 2, 4, 8, 8, 4, 2, 1):
        size = payload // (2 * mask)
        # At each stage every rank sends and receives once. Contiguous domains
        # are powers of two. Each cross-domain gateway has one lane per rank.
        cross = mask >= width
        rate = fabric["bandwidth"][int(cross)]
        latency = fabric["latency"][int(cross)] * (4 if cross else 2)
        stages.append(dict(platform=platform, batch=batch, stage=len(stages),
                           xor=mask, bytes_per_rank=size, remote=cross,
                           latency_ns=latency, serialization_ns=size / rate))
    sent = sum(s["bytes_per_rank"] for s in stages)
    if sent != 2 * 15 * payload // 16:
        raise ValueError("Inconsistent TP16 volume")
    original = (4 * startup + sent / flat_rate) / 1000
    hierarchical = sum(s["latency_ns"] + s["serialization_ns"] for s in stages) / 1000
    return original, hierarchical, stages


def rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare(network: dict, batches: list[int]):
    """Reassemble the same layer counts with only the selected network terms changed."""
    measured = {(r["context"], int(r["batch"])): float(r["G_us"])
                for r in rows(REFERENCE / "tp1/source/tp1_gpu_measured_baseline.csv")}
    retained = [r for r in rows(REFERENCE / "overall/simulated_layers.csv")
                if r["model_key"] == "deepseek_v32" and r["phase"] == "decode"
                and r["topology"] == "ls_16w4x4" and int(r["batch_per_worker"]) in batches]
    hacmo = {(r["scenario"], int(r["context_len"]), int(r["batch_per_worker"])): float(r["tpot_ms"])
             for r in retained if r["baseline_key"] == "hacmo"}
    results = []
    for row in retained:
        p, batch = row["baseline_key"], int(row["batch_per_worker"])
        if p not in DOMAIN:
            continue
        context, scenario = int(row["context_len"]), row["scenario"]
        hacmo_ms = hacmo[scenario, context, batch]
        old, new, _ = tp16(p, batch)
        if scenario == "context_tps" and context >= 32768:
            # Keep both retained service-curve terms. The KV column includes TP16.
            attention = (float(row["attention_matrix_stack_ms"]) + float(row["kv_attention_stack_ms"])
                         - 61 * old / 1000)
            source = "retained_curve"
        else:
            # Breakdown has a nominal 32K CSV key and uses the 16K TP1 lookup.
            key = "8k" if context == 8192 else "16k"
            attention = 61 * measured[key, batch] / 1000
            source = "TP1_" + key
        for variant, fabric, collective in [
            ("paper", "paper", old), ("flat_si", "flat", old),
            ("domains_moe", "lite", old), ("domains_both", "lite", new),
        ]:
            n = network[p, batch, fabric]
            ms = attention + (61 * collective + 58 * (n["compute_us"] + n["comm_us"])) / 1000
            if variant == "paper":
                for field, actual in (("moe_compute_us", n["compute_us"]),
                                      ("moe_communication_us", n["comm_us"]), ("tpot_ms", ms)):
                    if abs(float(row[field]) - actual) > 2e-6:
                        raise ValueError(f"Paper replay mismatch: {p} B{batch} {scenario} {field}={actual}")
            results.append(dict(scenario=scenario, platform=p, batch=batch, context=context,
                                variant=variant, attention_source=source, attention_excl_tp_ms=attention,
                                tp16_us=collective, moe_compute_us=n["compute_us"],
                                moe_comm_us=n["comm_us"], tpot_ms=ms, tps=RANKS * batch * 1000 / ms,
                                reference_ms=row["tpot_ms"], retained_hacmo_ms=hacmo_ms,
                                retained_hacmo_speedup=ms / hacmo_ms))
    if len(results) != 8 * sum(8 if b == 32 else 1 for b in batches):
        raise ValueError("Incomplete Figure 9 reference grid")
    return results
