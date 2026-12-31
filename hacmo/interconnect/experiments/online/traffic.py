"""Build matched ASTRA traces and offline Figure 12 lane plans from TP2 outputs."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from prepare import PREFIXES, TOPOLOGIES, trace_dir

ROOT = Path(__file__).resolve().parents[4]
TP3 = ROOT / "hacmo/interconnect"
sys.path.insert(0, str(TP3 / "scripts"))
import probe_lane_allocation as probe
from hacmo.moe.tp2_core.route_steps import build_routed_steps
from hacmo.moe.tp2_core.utils_topology import load_topology
from supernode_sim.plugins.crossbar import build_projected_edge_traffic, edge_groups, load_crossbar_config
from supernode_sim.tracegen.chakra import write_moe_p2p_et
from supernode_sim.tracegen.moe import build_dispatch_matrices
from supernode_sim.types import MoEConfig, SimulationConfig, SupernodeConfig, WorkloadConfig

RANKS = 256
TOKEN_BYTES = 7168


def _steps(tp2, manifest, batch):
    # Both topologies share the same pinned source samples.
    t = TOPOLOGIES[0]
    path = (tp2 / "runs" / t / f"bpd{batch}" / manifest["case"] / t
            / "sampled_inputs/seed17" / f"bpd{batch}" / "step_inputs.json")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["expected_input_hashes"][str(batch)]["step_inputs"]:
        raise ValueError(f"Unexpected TP2 source samples in {path}")
    return json.loads(data)["steps"]


def _dense(matrix):
    data = np.zeros((RANKS, RANKS), dtype=np.int64)
    for src, row in matrix.items():
        for dst, count in row.items():
            data[int(src), int(dst)] = count
    return data


def _sparse(matrix):
    # Chakra writes sends and receives in iteration order.
    return {i: {int(j): int(row[j]) for j in np.flatnonzero(row)} for i, row in enumerate(matrix)}


def _tp2_dispatch(steps, windows, network, summary):
    """Recover matrices for T's offline plan without changing its TP2 traces."""
    topo = load_topology(network)
    for step in steps:
        row = build_routed_steps(
            steps=[step], static_mapping=windows[0]["mapping"], window_mappings=windows,
            topo=topo, dispatch_bytes_per_token=TOKEN_BYTES, combine_bytes_per_token=2 * TOKEN_BYTES,
            routing_policy="hacmo_cost_aware",
        )["steps"][0]
        dispatch = _dense(row["dispatch_bytes"])
        recorded = summary["steps"][step["step_id"]]
        if (dispatch.sum() != recorded["dispatch_bytes"]
                or 2 * dispatch.sum() != recorded["combine_bytes"]
                or not np.array_equal(2 * dispatch.T, _dense(row["combine_bytes"]))):
            raise ValueError(f"TP2 byte mismatch at step {step['step_id']}")
        yield dispatch


def _plan(path, dispatch, span, side):
    """Only plan_lane consumes future window demand. Order is window, wafer, edge, die."""
    windows = dispatch.reshape(-1, span, RANKS, RANKS).sum(axis=1)
    wafers = RANKS // (side * side)
    with path.open("x") as out:
        print(span, len(windows), file=out)
        for matrix in windows:
            projected = build_projected_edge_traffic(
                _sparse(matrix), _sparse(2 * matrix.T), side * side, side, num_wafers=wafers)
            shares = probe._alloc_lane_shares("lane_exit", projected, side, 0.5)
            for wafer in range(wafers):
                for edge, dies in edge_groups(side).items():
                    ports = [float(shares[wafer][edge][i]["ports"]) for i in dies]
                    if min(ports) <= 0 or abs(sum(ports) - side) > 1e-10:
                        raise ValueError(f"Invalid lane budget in {path}")
                    print(*ports, file=out)


def _write_et(folder, prefix, dispatch):
    n = len(dispatch)
    write_moe_p2p_et(
        astra_sim_dir=ROOT / "astra-sim", output_dir=folder, trace_prefix=prefix, num_ranks=RANKS,
        dispatch_matrices=[_sparse(d) for d in dispatch],
        combine_matrices=[_sparse(2 * d.T) for d in dispatch],
        window_stats=[{}] * n, mapping={}, expert_compute_us_per_token=0., attention_us_per_die=0.,
        rank_compute_us=[[0.] * RANKS] * n,
    )


def build_cell(tp2: Path, output: Path, topology: str, batch: int):
    """Keep the target placement fixed as the sources, granularity and routes change."""
    manifest = json.loads((ROOT / "hacmo/moe/configs/camera_ready_tp2_manifest.json").read_bytes())
    art = tp2 / "camera_ready_pack" / topology
    xbar = TP3 / "configs/network" / ("hierarchical_" + topology.replace("_rail", "_mesh_crossbar") + ".yaml")
    cfg, rail = load_crossbar_config(xbar), probe.rail_yaml_for_crossbar(xbar)
    summary = probe.load_json(probe.traffic_matrix_path(art, "ours_dynamic", batch))
    windows = probe.load_json(probe.runtime_windows_path(art, batch))
    mappings = probe.runtime_windows_to_mappings(windows)
    src = art / "mapping_inputs/runtime/window_src_expert_counts.json"
    if hashlib.sha256(src.read_bytes()).hexdigest() != manifest["expected_input_hashes"]["64"]["window_src_expert_counts"]:
        raise ValueError(f"Expected B64 source counts in {src}")

    # The Figure 12 handoff supplies B64 counts at unit scale for every placement.
    args = SimpleNamespace(num_requests=64, window_size=1, hidden_size=TOKEN_BYTES,
                           dispatch_bytes_per_hidden_elem=1, combine_bytes_per_hidden_elem=2,
                           num_experts=256, topk=8)
    d, c, scale, width = probe._build_matrices(args, art, rail, batch, cfg, summary)
    if (scale, width, len(d), len(c)) != (1, 8, 16, 16):
        raise ValueError("Expected 16 unscaled eight-step windows")
    aggregate = np.stack([_dense(m) for m in d])

    # The same nearest-replica rule applied to each step, with no batch rescaling.
    sim = SimulationConfig(
        workload=WorkloadConfig(batch_size=batch),
        moe=MoEConfig(num_requests=batch, hidden_size=TOKEN_BYTES, dispatch_bytes_per_hidden_elem=1),
        supernode=SupernodeConfig(num_wafers=cfg["num_wafers"], dies_per_wafer=cfg["dies_per_wafer"],
                                  network_config=str(rail)),
    )

    def nearest(steps):
        plans = [mappings[s["window_id"]] for s in steps]
        return [_dense(m) for m in build_dispatch_matrices(sim, steps, {}, window_mappings=plans)]

    base = _steps(tp2, manifest, 64)
    for i, matrix in enumerate(aggregate):
        per_step = nearest(base[i * width:(i + 1) * width])
        if not np.array_equal(sum(per_step), matrix) or not np.array_equal(_dense(c[i]), 2 * matrix.T):
            raise ValueError(f"Figure 12 matrix mismatch at window {i}")
    own = base[-16:] if batch == 64 else _steps(tp2, manifest, batch)[-16:]
    individual = np.stack(nearest(base[-16:]))
    target = individual if batch == 64 else np.stack(nearest(own))
    routed = np.stack(list(_tp2_dispatch(own, windows, rail, summary)))
    original = trace_dir(tp2, topology, batch)
    for name, matrices in (("A", aggregate), ("L", aggregate[-2:]), ("P", individual),
                           ("R", target), ("T", routed)):
        folder = output / name
        folder.mkdir(parents=True)
        _plan(folder / "plan.txt", matrices, 1 if name in ("A", "L") else width, cfg["side"])
        if name != "T":
            _write_et(folder, PREFIXES[0], matrices)
        if name == "L":
            _write_et(folder, PREFIXES[1], np.zeros_like(matrices))
        else:
            # All sixteen-round runs use TP2's existing idle trace.
            for prefix in (PREFIXES if name == "T" else PREFIXES[1:]):
                for rank in range(RANKS):
                    filename = f"{prefix}.{rank}.et"
                    (folder / filename).symlink_to(original / filename)
