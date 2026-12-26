"""Replay one TP1 trace with a specified prefetch lead time, in a fresh process."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from hacmo.attention.tp1_core import generate_audited_tp1_pack as tp1
from hacmo.attention.tp1_core.mapping import CoreMapping, MappingPlan, validate_mapping_plan
from hacmo.attention.tp1_core.routing import summarize_accesses
from hacmo.attention.tp1_core.workload import selected_tokens


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_trace(directory, lanes, hardware, side):
    """Restore the public generator's canonical trace and verify the selected tokens."""
    windows = {}
    for step in (0, 1):
        for layer in (0, 30, 60):
            name = f"L{layer}-D{step}"
            windows[name] = tp1.WindowReplay(name, layer, step, [], [], {}, {}, None)
    hashes = {}
    for file, cls in (("layer_prefetches", tp1.PrefetchTransfer),
                      ("per_core_kv_accesses", tp1.RoutedAccess)):
        path = directory / (file + ".jsonl.gz")
        hashes[file] = tp1._sha256(path)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                window = windows[item.pop("window_id")]
                block = item["block"] = tp1.KVBlock(**item["block"])
                require(block.layer_id == window.layer_id, "Wrong layer in trace")
                if cls is tp1.PrefetchTransfer:
                    transfer = cls(**item)
                    require(block not in window.prefetch_by_block, "Duplicate block")
                    window.prefetches.append(transfer)
                    window.prefetch_by_block[block] = transfer
                else:
                    source = item.pop("runtime_source")
                    access = cls(**item)
                    expected = ("prefetch" if access.source == "hbm" and
                                block in window.prefetch_by_block else access.source)
                    require(source == expected and access.decode_step == window.decode_step,
                            "Inconsistent source or decode step")
                    window.accesses.append(access)
                    window.runtime_source[access.access_id] = source
    for window in windows.values():
        ref = tp1.WorkloadWindow(window.layer_id, window.decode_step, lanes)
        expected_tokens = ((lane.lane_id, lane.instance_id, token)
                           for lane in lanes for token in selected_tokens(ref, lane))
        for access, token in zip(window.accesses, expected_tokens, strict=True):
            require(token == (access.lane_id, access.block.request_id, access.block.token_id),
                    "Selected tokens differ from the held-out profiles")
        window.summary = summarize_accesses(
            window.accesses, rows=side, cols=side, cacheline_bytes=hardware.cacheline_bytes,
            num_hbm_ports=hardware.hbm_ports)
    return tuple(windows.values()), hashes


def run(task):
    out, source = Path(task["out"]), Path(task["source"])
    out.mkdir(parents=True, exist_ok=False)
    ctx, side, batch = task["cell"]
    key = f"{side}x{side}_b{batch}"
    method = task["reference"]["method"]
    entries = json.loads((source / "offline_mapping" / key / f"mapping_{method}.json").read_text())
    entries["cores"] = tuple(CoreMapping(**x) for x in entries["cores"])
    plan = MappingPlan(**entries)
    validate_mapping_plan(plan)
    hw = tp1.HardwareConfig()
    require(plan.policy == method and tp1._mapping_fingerprint(plan) == task["mapping"],
            "Unexpected mapping")
    require(tp1._hardware_fingerprint(hw, side, side) == task["hardware"],
            "Unexpected hardware")
    defaults = tp1._parser().parse_args([])
    profiles = tp1.load_profiles(Path(task["profiles"]))
    _, held_out = tp1.split_middle_train(profiles)
    group = tp1.evaluation_length_groups(held_out)[ctx]
    lanes = tp1.build_lanes(group, batch, tp1._stable_seed(defaults.seed, "heldout", ctx, side, batch))
    windows, hashes = read_trace(source / "cases" / f"{ctx}_{key}_{method}" / "trace", lanes, hw, side)
    lead = task["lead_us"]
    counts = Counter(src for w in windows for src in w.runtime_source.values())
    for label, field in (("local", "local_accesses"), ("remote", "remote_accesses"),
                         ("prefetch", "prefetched_accesses"), ("hbm", "hbm_demand_accesses")):
        require(counts[label] == int(task["reference"][field]), f"Wrong count for {label}")
    print("Verified trace. Running Ramulator2", flush=True)
    requests, events, by_access = tp1._build_hbm_events(
        windows=windows, preceding_phase_us=lead, window_gap_ns=defaults.ramulator_window_gap_ns,
        hardware=hw)
    hbm = tp1._run_ramulator_sequence(requests_by_port=requests, events=events,
                                      output_dir=out / "ramulator", hardware=hw,
                                      ramulator_exec=task["ramulator"])
    require(hbm["logical_requests"] == int(task["reference"]["hbm_requests"]) and
            hbm["dram_transaction_bytes"] == int(task["reference"]["hbm_dram_bytes"]),
            "HBM traffic differs from the reference")
    timing = []
    for i, window in enumerate(windows):
        end = [e.completion_local_ns / 1000 for e in events.values()
               if e.kind == "prefetch" and e.window_index == i]
        require(len(end) == len(window.prefetches), "Missing prefetch completion")
        timing.append(dict(window=window.window_id, requests=len(end),
                           late=sum(t > lead for t in end), last_hbm_us=max(end, default=0.0)))
    inputs = tp1._astra_windows(windows=windows, events=events, event_by_access=by_access,
                               hardware=hw, rows=side, cols=side)
    del windows, requests, events, by_access, profiles, lanes, held_out, group
    print("Running ASTRA-Sim", flush=True)
    result = tp1.run_tp1_astra_sequence(
        tp1.TP1AstraConfig(
            rows=side, cols=side, astra_sim_dir=Path(defaults.astra_sim_dir).resolve(),
            output_dir=out / "astra", system_config=Path(defaults.astra_system_config),
            remote_memory_config=Path(defaults.astra_remote_memory_config),
            link_bandwidth_gb_per_s=hw.noc_link_gb_per_s, link_latency_ns=hw.noc_link_latency_ns,
            die_compute_tflops=hw.die_compute_tflops, flops_per_access=hw.flops_per_selected_kv,
            preceding_phase_us=lead, time_scale=defaults.astra_time_scale,
            max_items_per_flow=defaults.astra_max_items_per_flow, retain_execution_traces=False),
        inputs)
    require(len(result.per_core) == side * side and
            result.communication_bytes == int(task["reference"]["astra_communication_bytes"]),
            "Incomplete core coverage or inconsistent ASTRA traffic")
    exposed = result.exposed_us / len(inputs)
    require(math.isfinite(exposed) and exposed > 0, "Invalid exposed time")
    data = dict(cell=task["cell"], variant=task["variant"], lead_us=lead,
                trace_sha256=hashes, prefetch=timing, mapping=task["mapping"],
                hardware=task["hardware"], astra_trace_sha256=result.trace_sha256)
    data[method + "_us"] = exposed
    (out / "result.json").write_text(json.dumps(data, indent=2) + "\n")
    print("Mean exposed time (us)", exposed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    run(json.loads(parser.parse_args().task.read_text()))
