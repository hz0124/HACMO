"""Rebuild the conference B windows and replace the fused compute suffix."""

import argparse
import json
import resource
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from hacmo.attention.tp1_core import generate_audited_tp1_pack as tp1
from supernode_sim.backends import tp1_astra as tp

from .attention import B, Mapped, P

ROOT = Path(__file__).resolve().parents[4]


def prepare(data, context, output):
    """Use the published B selection, port addresses and Ramulator service."""
    hw = tp1.HardwareConfig()
    _, heldout = tp1.split_middle_train(tp1.load_profiles(data / "profiles"))
    profiles = tp1.evaluation_length_groups(heldout)[context]
    lanes = tp1.build_lanes(
        profiles, B, tp1._stable_seed(20260723, "heldout", context, P, B)
    )
    plan = tp1.build_mapping_plan(
        policy="B",
        rows=P,
        cols=P,
        batch_size=B,
        topk=hw.topk,
        kv_entry_bytes=hw.kv_entry_bytes,
        total_sram_bytes=hw.total_sram_bytes,
        cache_ratio=0,
    )
    windows = tp1._replay_policy(
        method="B",
        plan=plan,
        lanes=lanes,
        layers=(0, 30, 60),
        decode_steps=(0, 1),
        all_layer_ids=tuple(range(hw.n_layers)),
        hardware=hw,
    )
    lengths = []
    for w in windows:
        counts = Counter(a.lane_id for a in w.accesses)
        assert len(counts) == B and all(
            a.lane_id <= b.lane_id for a, b in zip(w.accesses, w.accesses[1:])
        )
        lengths.append([counts[i] for i in range(B)])
    pre = tp1._load_preceding_phase_us(
        data / "tp2_serving_epoch_astra_comm_only_summary.csv",
        topology="16w_4x4_rail_500",
        method="ours_dynamic",
        batches=[B],
    )[B]
    requests, events, ids = tp1._build_hbm_events(
        windows=windows, preceding_phase_us=pre, window_gap_ns=1_000_000.0, hardware=hw
    )
    print(context, "Ramulator", [sum(v) for v in lengths], flush=True)
    summary = tp1._run_ramulator_sequence(
        requests_by_port=requests,
        events=events,
        output_dir=output / "ramulator",
        hardware=hw,
        ramulator_exec=tp1._resolve_ramulator_exec(),
    )
    assert summary["dram_transaction_bytes"] == sum(map(sum, lengths)) * 768
    source = tp1._astra_windows(
        windows=windows, events=events, event_by_access=ids, hardware=hw, rows=P, cols=P
    )
    config = tp.TP1AstraConfig(
        rows=P,
        cols=P,
        astra_sim_dir=ROOT / "astra-sim",
        output_dir=output,
        system_config=ROOT / "supernode_sim/configs/astra/system/p2p_only.json",
        remote_memory_config=ROOT
        / "supernode_sim/configs/astra/remote_memory/no_memory_expansion.json",
        link_bandwidth_gb_per_s=hw.noc_link_gb_per_s,
        link_latency_ns=hw.noc_link_latency_ns,
        die_compute_tflops=hw.die_compute_tflops,
        flops_per_access=hw.flops_per_selected_kv,
        preceding_phase_us=pre,
        retain_execution_traces=False,
    )
    manifest = {
        "context": context,
        "preceding_us": pre,
        "lengths": lengths,
        "windows": [w.window_id for w in windows],
        "profiles": [p.sha256 for p in profiles],
        "ramulator_sha256": tp1._sha256(Path(tp1._resolve_ramulator_exec())),
        "astra_sha256": tp1._sha256(tp._astra_binary(config.astra_sim_dir)),
    }
    (output / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return config, source, lengths


def simulate(kind, config, windows, lengths):
    output = config.output_dir / kind
    output.mkdir()
    # The backend launches ASTRA with its installation as cwd. Keep simulator
    # logs isolated across concurrent replays and preserve the build tree.
    astra = output / "runtime"
    binary = tp._astra_binary(config.astra_sim_dir).relative_to(config.astra_sim_dir)
    for member in [
        binary,
        "extern/graph_frontend/chakra/schema/protobuf/et_def_pb2.py",
        "extern/graph_frontend/chakra/src/third_party/utils/protolib.py",
    ]:
        target = astra / member
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config.astra_sim_dir / member, target)
    cfg = replace(config, output_dir=output, astra_sim_dir=astra)
    if kind == "B":
        graph, summary = tp._merge_window_graphs(cfg, windows)
    else:
        mapped = Mapped(kind, 32, windows, lengths)
        # Scope the callback to this worker and only to graph construction.
        with patch.object(tp, "_build_graph", mapped.build):
            graph, summary = tp._merge_window_graphs(cfg, windows)
        (output / "mapping.json").write_text(
            json.dumps(mapped.windows, indent=2) + "\n"
        )
    assert len(graph.flows) == summary["flow_count"]
    del summary["flows"]
    print(output, "ASTRA", len(graph.flows), flush=True)
    pre = cfg.preceding_phase_us * len(windows)
    result = tp._run_graph(cfg, graph, summary, preceding_phase_us=pre)
    if not all(c["astra_finish_us"] > pre for c in result.per_core):
        raise RuntimeError(f"Missing ASTRA completion in {output}")
    print(output, result.exposed_us / len(windows), "us", flush=True)


def run(data, output, contexts, jobs):
    if not __debug__:
        raise ValueError("Assertions must be enabled")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < 8192:
        resource.setrlimit(resource.RLIMIT_NOFILE, (8192, hard))
    output.mkdir(parents=True, exist_ok=False)
    futures = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for ctx in contexts:
            work = output / ctx
            work.mkdir()
            cfg, windows, lengths = prepare(data, ctx, work)
            for kind in ("W4", "W5", "B"):
                futures.append(pool.submit(simulate, kind, cfg, windows, lengths))
        for job in futures:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp1-data", type=Path, default=ROOT / "ae/data/tp1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--contexts", nargs="+", choices=["8k", "16k"], default=["8k", "16k"]
    )
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 7))
    args = parser.parse_args()
    run(args.tp1_data.resolve(), args.output.resolve(), args.contexts, args.jobs)
