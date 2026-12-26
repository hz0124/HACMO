"""Prepare paired TP1 trace windows and per-step TP2 traffic for one fixed die."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from hacmo.moe.tp2_core.compute_model import H200RooflineConfig
from hacmo.moe.tp2_core.route_steps import build_routed_steps
from hacmo.moe.tp2_core.utils_topology import load_topology

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "ae/work"
CONFIG = ROOT / "hacmo/moe/configs"
TOPO = "16w_4x4_rail_500"
CASE = "high_drift_uniform_pool_law_math_elem_human_aging"
ARTIFACT = WORK / "tp2/runs" / TOPO / "bpd32" / CASE / TOPO
DIE = 68
WINDOWS = [f"L{layer}-D{decode}" for decode in (0, 1) for layer in (0, 30, 60)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def block(row):
    b = row["block"]
    return b["request_id"], b["layer_id"], b["token_id"]


def grouped(path):
    result = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            result[row["window_id"]].append(row)
    return result


def convert(path, requests, predictions, occupied):
    hits = {block(r): r for r in requests if r["runtime_source"] == "prefetch"}
    demands = sorted((r for r in requests if r["runtime_source"] == "hbm"), key=block)
    prefetched = set(map(block, predictions))
    require(len(prefetched) == len(predictions), "duplicate prefetch")
    require(prefetched.isdisjoint(map(block, demands)), "duplicate demand and prefetch")
    counts = Counter(r["runtime_source"] for r in requests)
    require(counts.keys() <= {"local", "remote", "hbm", "prefetch"}, "unknown source")

    def emit(kind, row, core, other):
        require(row["size_bytes"] == 656, "unexpected KV size")
        address, port = 0, -1
        if kind in ("P", "D"):
            address, port = row["hbm_address"], row["hbm_port"]
            require(0 <= port < 8 and address >= 0 and address % 128 <= 112, "invalid transfer")
            address -= address % 128
            # Reserve a disjoint 256 MiB region in the effective 34-bit address space.
            occupied.update((x >> 28) & 63 for x in (address, address + 767))
        print(kind, port, address, core, -1 if other is None else other, file=stream)

    with path.open("x") as stream:
        for pred in sorted(predictions, key=lambda r: r["transfer_id"]):
            hit = hits.pop(block(pred), None)
            emit("P", pred, pred["target_core"], hit["consumer_core"] if hit else None)
        require(not hits, "missing prediction for a prefetch hit")
        # Match the lexical transfer-ID order in the source replay.
        for i in sorted(range(len(demands)), key=lambda i: f"demand:{i}"):
            r = demands[i]
            emit("D", r, r["consumer_core"], r["cache_target_core"])
        for r in requests:
            if r["runtime_source"] in ("local", "remote"):
                emit(r["runtime_source"][0].upper(), r, r["consumer_core"], r["source_core"])
    return dict(access=len(requests), P=len(predictions), dem=counts["hbm"], used=counts["prefetch"],
                local=counts["local"], remote=counts["remote"])


def prepare_traces(source, dest, digests):
    dest.mkdir()
    occupied, logical, stats = set(), {}, {}
    reference = rows(ROOT / "ae/expected-results/tp1/source/tp1_audited_metrics.csv")
    keys = dict(access="logical_accesses", P="prefetch_transfers", dem="hbm_demand_accesses",
                used="prefetched_accesses", local="local_accesses", remote="remote_accesses")
    for method in ("S", "O"):
        folder = source / "cases" / f"8k_68x68_b32_{method}" / "trace"
        reads = folder / "per_core_kv_accesses.jsonl.gz"
        transfers = folder / "layer_prefetches.jsonl.gz"
        for path in (reads, transfers):
            digests[f"{method}/{path.name}"] = sha(path)
        requests, predictions = grouped(reads), grouped(transfers)
        require(set(requests) == set(WINDOWS) and predictions.keys() <= requests.keys(), "TP1 windows")
        stats[method] = {}
        for w in WINDOWS:
            batch = requests.pop(w)
            signature = sorted((block(r), r["access_id"], r["consumer_core"], r["size_bytes"])
                               for r in batch)
            require(len(set(map(block, batch))) == len(batch), "duplicate logical block")
            if method == "S":
                logical[w] = signature
            else:
                require(logical.pop(w) == signature, "S and O logical requests differ")
            stats[method][w] = convert(dest / f"{method}-{w}.txt", batch, predictions.pop(w, []), occupied)
        ref, = [r for r in reference if r["context_group"] == "8k" and r["batch_size"] == "32"
                and r["array_rows"] == r["array_cols"] == "68" and r["method"] == method]
        for key, field in keys.items():
            require(sum(v[key] for v in stats[method].values()) == int(ref[field]), f"TP1 {field}")
    base = next(i for i in range(1, 64) if i not in occupied)
    (dest / "base").write_text(f"{base << 28}\n")
    return stats


def route(step, cfg):
    counts = step["rank_expert_tokens"]
    require(sum(sum(c.values()) for c in counts.values()) == 65536, "routing volume")
    require(len(counts[str(DIE)]) == 1, "replay requires one routed expert on the selected die")

    def service(c):
        n = sum(c.values())
        mac = n * cfg.expert_ffn_flops_per_token / (cfg.effective_tflops * 1e6)
        traffic = len(c) * cfg.expert_weight_bytes + n * cfg.activation_bytes_per_expert_token
        return max(mac, traffic / (cfg.hbm_bw_tbps * 1e6))

    traffic = []
    for matrix in (step["dispatch_bytes"], step["combine_bytes"]):
        traffic.append(sum(src.get(str(DIE), 0) for src in matrix.values()))
        traffic.append(sum(matrix.get(str(DIE), {}).values()))
    di, do, ci, co = traffic
    require(2 * di == co and 2 * do == ci, "inconsistent dispatch/combine")
    return dict(step=step["step_id"], calls=sum(counts[str(DIE)].values()), traffic=traffic,
                floor_us=max(map(service, counts.values())))


def prepare_routes(steps, mapping, tp3, digests):
    manifest = json.loads((CONFIG / "camera_ready_tp2_manifest.json").read_text())
    digests.update(steps=sha(steps), mapping=sha(mapping), tp3=sha(tp3))
    require(digests["steps"] == manifest["expected_input_hashes"]["32"]["step_inputs"], "TP2 hash")
    require(digests["mapping"] == "93de00e2aae12c0d0791cb736397556bea32e8b0e24de0e667a3145bf007b8f2",
            "unexpected TP2 dynamic mapping")
    phase, = [r for r in rows(tp3) if r["topology"] == TOPO and r["batch_per_die"] == "32"
              and r["bar_key"] == "full_tp2"]
    plan = build_routed_steps(
        steps=json.loads(steps.read_text())["steps"][112:128],
        static_mapping={str(i): [i] for i in range(256)},
        window_mappings=json.loads(mapping.read_text()),
        topo=load_topology(str(CONFIG / "network/hierarchical_16w_4x4_mesh_rail_500.yaml")),
        dispatch_bytes_per_token=7168, combine_bytes_per_token=14336, routing_policy="hacmo_cost_aware")
    cfg = H200RooflineConfig()
    require((cfg.effective_tflops, cfg.hbm_bw_tbps, cfg.expert_weight_bytes,
             cfg.activation_bytes_per_expert_token) == (1979, 4.8, 44040192, 43008), "TP2 settings")
    routes = [route(s, cfg) for s in plan["steps"]]
    require([r["step"] for r in routes] == list(range(112, 128)), "unexpected step IDs")
    floor = mean(r["floor_us"] for r in routes)
    require(abs(floor - float(phase["compute_us"])) < 5.1e-7, "TP2/TP3 compute mismatch")
    for r in routes:
        r.update(dispatch=float(phase["dispatch_us"]), combine=float(phase["combine_us"]))
        require(abs(floor + r["dispatch"] + r["combine"] - float(phase["total_us"])) < 2e-6,
                "TP3 phase mismatch")
    return routes
