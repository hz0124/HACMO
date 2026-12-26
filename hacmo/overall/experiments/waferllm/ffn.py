"""TP2 roofline with local FFN schedules for routed experts.

The original TP2 function supplies all rank memory times unchanged. The
mapped branch uses a PE dependency schedule with analytical XY line traffic.
H200 arithmetic and HBM bandwidth are decimal. The nominal ASTRA link uses
2^30 bytes/s per configured GB/s. Both interpretations are evaluated.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import random
from dataclasses import replace
from functools import cache
from statistics import mean

import numpy as np

from hacmo.moe.tp2_core import compute_model

from . import mesh


def close(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-8), (a, b)


P, H, F = 68, 7168, 2048
BINARY = 256.0 * (1 << 30) / 1e9
D = np.arange(P)
A = np.asarray(mesh.sizes(H, P), dtype=np.int64)
Z = np.asarray(mesh.sizes(F, P), dtype=np.int64)
FILES = [
    "ffn.json",
    "ffn_steps.csv",
    "ffn_ranks.csv",
    "ffn_tiles.csv",
    "ffn_sensitivity.csv",
]


def link(nbytes, hops, hw):
    """Store-and-forward packets with a pipelined tail, no physical self-send."""
    return np.where(
        hops > 0,
        nbytes / hw.bw
        + hops * hw.hop
        + (hops - 1) * np.minimum(nbytes, hw.packet) / hw.bw,
        0.0,
    )


def chain_finish(line, ready, nbytes, hw):
    """Per-output-line clocks in ns. Columns are PE positions along a chain.

    A PE cannot start an add before both its own partial and the incoming
    fragment have arrived. Forwarding can overlap the next add. The two
    arms meet at a shared single-issue vector adder. Last fragment padded,
    with padding discarded by the destination. Lines are edge-disjoint.
    """
    k = len(line) // 2
    root = ready[:, line[k]]
    if len(line) == 1:
        return root
    f = np.minimum(nbytes, hw.frag)
    n = (nbytes + f - 1) // f
    add = np.maximum(f / (4 * hw.vec), 2 * f / hw.sram_bw)
    period = np.maximum(f / hw.bw, add)
    arrivals = []
    for arm in (line[: k + 1], line[k:][::-1]):
        if len(arm) < 2:
            continue
        t = ready[:, arm[0]]
        for u, v in itertools.pairwise(arm):
            t = t + link(f, abs(u - v), hw)
            if v != line[k]:
                t = np.maximum(t, ready[:, v]) + add
        arrivals.append(t)
    # Uniform trains arriving at a work-conserving root. For any arrival
    # its time plus service for all remaining items gives a lower bound.
    # The maximum of those bounds and the local-start bound is exact.
    # Endpoints may inject faster than add, throttling to add in that case
    # preserves final drain time. Checked against a per-fragment simulator.
    end = root + len(arrivals) * n * add
    if len(arrivals) == 1:
        return np.maximum(end, arrivals[0] + (n - 1) * period + add)
    first = np.minimum(*arrivals)
    last = np.maximum(*arrivals)
    gap = (last - first) / period
    lower = np.floor(gap + 1e-10)
    upper = np.ceil(gap - 1e-10)
    # For the earlier train the service bound changes slope at lower.
    # For the later train it is convex, so only the endpoints can win.
    for j in (np.minimum(n - 1, lower), n - 1):
        end = np.maximum(
            end, first + j * period + (2 * n - j - np.maximum(0, j - lower)) * add
        )
    for j in (0, n - 1):
        end = np.maximum(
            end, last + j * period + (2 * n - j - np.minimum(n, j + upper)) * add
        )
    return end


def reduce_lines(ready, elems, hw, g):
    phases, root = mesh.plan(hw.p, g)
    phase_end = []
    block = ready
    for phase in phases:
        t = np.maximum.reduce([chain_finish(z, block, 4 * elems, hw) for z in phase])
        phase_end.append(t)
        # Group roots on this line wait for all of its local reductions.
        # Once this happens no first-stage link or reducer is still busy.
        block = np.broadcast_to(t[:, None], ready.shape)
    assert np.all(t >= np.max(ready, axis=1) - 1e-8)
    return t, phase_end, root


def explicit(line, clocks, b, hw):
    """Slow independent reference for one line, one clock per link/adder."""
    k = len(line) // 2
    mid = line[k]
    frag = min(b, hw.frag)
    count = math.ceil(b / frag)
    alu = max(frag / 4 / hw.vec, 2 * frag / hw.sram_bw)
    incoming = []
    for path in (line[: k + 1], line[k:][::-1]):
        times = [clocks[path[0]]] * count
        for u, v in itertools.pairwise(path):
            free = [0.0] * abs(u - v)
            adder = clocks[v]
            nxt = []
            for start in times:
                for offset in range(0, frag, hw.packet):
                    arrival = start
                    pkt = min(hw.packet, frag - offset)
                    for i in range(len(free)):
                        free[i] = max(free[i], arrival) + pkt / hw.bw
                        arrival = free[i] + hw.hop
                if v == mid:
                    incoming.append(arrival)
                else:
                    adder = max(adder, arrival) + alu
                    nxt.append(adder)
            times = nxt
    end = clocks[mid]
    for arrival in sorted(incoming):
        end = max(end, arrival) + alu
    return end


def self_test(hw):
    rng = random.Random(437)
    err = []
    for i in range(256):
        p = rng.randint(1, P)
        line = tuple(sorted(rng.sample(range(P), p)))
        test = replace(
            hw,
            frag=rng.choice((128, 256, 512, 2048)),
            bw=rng.choice((256.0, BINARY, 128.0, 512.0)),
        )
        clocks = np.array([[rng.random() * 1000 for _ in D]])
        b = 4 * rng.randint(1, 768)
        fast = float(chain_finish(line, clocks, np.array([b]), test)[0])
        slow = explicit(line, clocks[0], b, test)
        err.append(abs(fast - slow))
    assert max(err) < 1e-7
    # Test both decomposition and numerical layout at the exact 68x68
    # partition, with independent dense reference on a synthetic 1-token FFN.
    gen = np.random.default_rng(437)
    x = gen.integers(-2, 3, H, dtype=np.int8).astype(np.float32) / 32.0
    tt = np.split(x, np.cumsum(A)[:-1])
    gate = gen.integers(-1, 2, (H, F), dtype=np.int8)
    up = gen.integers(-1, 2, (H, F), dtype=np.int8)
    down = gen.integers(-1, 2, (F, H), dtype=np.int8)

    def swiglu(a, b):
        return (
            (a / (1.0 + np.exp(-np.clip(a, -80.0, 80.0))) * b)
            .astype(np.float16)
            .astype(np.float32)
        )

    ref_z = swiglu(x @ gate.astype(np.float32), x @ up.astype(np.float32))
    ref_y = ref_z @ down.astype(np.float32)
    tests = {}
    for kind, g in (("W4", 1), ("W5", 8)):
        mesh.verify_tree(P, g)
        root, contributors = mesh.combine(list(np.eye(P, dtype=np.int32)), g)
        assert all(contributors == 1) and root == (34 if kind == "W4" else 40)
        z = []
        for sl in mesh.slices(F, P):
            parts = []
            for xu, s in zip(tt, mesh.slices(H, P)):
                parts.append(
                    np.concatenate(
                        [
                            xu @ gate[s, sl].astype(np.float32),
                            xu @ up[s, sl].astype(np.float32),
                        ]
                    )
                )
            r, pair = mesh.combine(parts, g)
            assert r == root
            z.append(swiglu(*np.split(pair, 2)))
        assert np.array_equal(np.concatenate(z), ref_z)
        # W4 sends the result to (j,j), then fans out on row j.
        # W5 broadcasts it along column j from (root,j).
        pe = {}
        for i, hs in enumerate(mesh.slices(H, P)):
            for j, fs in enumerate(mesh.slices(F, P)):
                owner = (j, i) if kind == "W4" else (i, j)
                pe[owner] = z[j] @ down[fs, hs].astype(np.float32)
        y = []
        for i in range(P):
            parts = [pe[j, i] if kind == "W4" else pe[i, j] for j in range(P)]
            r, v = mesh.combine(parts, g)
            assert r == root
            y.append(v)
        got = np.concatenate(y)
        rounded, reference = got.astype(np.float16), ref_y.astype(np.float16)
        rel = float(
            np.linalg.norm(rounded.astype(np.float32) - reference.astype(np.float32))
            / np.linalg.norm(reference.astype(np.float32))
        )
        assert (
            np.isfinite(rounded).all() and np.isfinite(reference).all() and rel < 5.0e-4
        )
        tests[kind] = {
            "root": root,
            "output_max_abs_before_cast": float(np.max(np.abs(got - ref_y))),
            "output_fp16_relative_l2": rel,
            "output_fp16_changed": int(np.sum(rounded != reference)),
        }
    return {
        "seed": 437,
        "random_chain_tests": len(err),
        "max_clock_error_ns": float(max(err)),
        "synthetic_full_shape": tests,
    }


def schedule(m, hw, g, alt, matrix=True):
    """One m-token local microbatch, X and Y resident at diagonal PEs."""
    assert 1 <= m <= hw.micro
    root = mesh.plan(P, g)[1]
    x = 2 * m * A
    z = 2 * m * Z
    # Balanced shards with exact tails. X arrives when each PE's own slice
    # drains. Independent PEs launch without a full-array broadcast barrier.
    t_x = link(x[:, None], np.abs(D[:, None] - D), hw)
    mm = np.outer(A, Z)
    perf = float(matrix) * m / hw.pe
    gu = t_x + 4 * perf * mm
    gu_end, cones, _ = reduce_lines(gu.T, 2 * m * Z, hw, g)
    if alt:
        z_source = gu_end
        # Shape [hidden slice, intermediate slice], physical PE (i,j).
        z_dest = z_source[None, :] + link(z[None, :], np.abs(D[:, None] - root), hw)
        down_ready = z_dest
    else:
        z_source = gu_end + link(z, np.abs(D - root), hw)
        z_source = np.maximum(z_source, t_x.max(axis=1))  # reuse each X row
        # Physical PE (j,i). The original column of that PE must finish its
        # reduction and free its Y link after its diagonal transfer.
        z_dest = z_source[None, :] + link(z[None, :], np.abs(D[:, None] - D), hw)
        down_ready = np.maximum(z_dest, z_source[:, None])
    down_done = down_ready + 2 * perf * mm
    # A down line can start reducing once all members have released the
    # gate/up partial buffers. Do not wait for unrelated lines or GEMMs.
    can_send = np.maximum(down_done, down_ready.max(axis=1)[:, None])
    reduced, fins, _ = reduce_lines(can_send, m * A, hw, g)
    y = reduced + link(x, np.abs(D - root), hw)
    assert np.all(down_ready >= z_dest) and np.all(gu >= t_x)
    assert np.all(can_send >= down_done) and np.all(y >= reduced)
    # Fence-to-fence differences telescope to the actual makespan. They
    # are exposed increments on an overlapping schedule, not busy times.
    ends = [
        t_x.max(),
        gu.max(),
        cones[0].max(),
        cones[-1].max(),
        z_source.max(),
        z_dest.max(),
        down_done.max(),
        fins[0].max(),
        fins[-1].max(),
        y.max(),
    ]
    assert min(np.diff([0.0] + ends)) > -1.0e-7
    keys = (
        "x_bcast",
        "gate_up_mm",
        "gate_up_local",
        "gate_up_roots",
        "z_relayout",
        "z_bcast",
        "down_mm",
        "down_local",
        "down_roots",
        "out_diag",
    )
    return dict(zip(keys, map(float, np.diff([0.0] + ends))))


@cache
def tile(m, hw, g, alt):
    a, b = int(max(A)), int(max(Z))
    root = mesh.plan(P, g)[1]
    # Bound both received partial arrays on the central PE. Valid words only
    # are retained. Each incoming arm has up to 2048 B of staging for padding.
    # All gate/up partials retire on a line before down reductions can arrive.
    weights = 3 * a * b
    gate_live = weights + 2 * m * a + 3 * 8 * m * b + 2 * m * b + 4096
    down_live = weights + 2 * m * b + 3 * 4 * m * a + 4096
    write_live = weights + 2 * m * b + 4 * m * a + 2 * m * a + 4096
    live = max(gate_live, down_live, write_live)
    mesh.require_sram(live, hw)
    x, z = [2 * m * int(v) for v in A], [2 * m * int(v) for v in Z]
    dist = [abs(i - root) for i in range(P)]
    # Build the matching fully fenced schedule and independent traffic ledger.
    r = [mesh.broadcast("x.row", x, range(P), hw)]
    gu = mesh.reduce_line("gate_up", [2 * m * int(t) for t in Z], hw, g)
    dw = mesh.reduce_line("down", [m * int(t) for t in A], hw, g)
    r += gu
    if not alt:
        r.append(mesh.diag("z.diagonal", z, root, hw))
    r.append(mesh.broadcast("z.broadcast", z, [root] * P if alt else range(P), hw))
    r += dw + [mesh.diag("y.diagonal", x, root, hw)]
    # Counts for a separate walk over the reduction tree, with no partial
    # contributed twice and no reused directed edge within a phase.
    phases, _ = mesh.plan(P, g)
    steps = sum(abs(u - v) for ph in phases for line in ph for u, v in mesh.chain(line))
    jump = sum(item["byte_hops"] for item in gu + dw)
    padded = lambda size: (
        size if size <= hw.frag else math.ceil(size / hw.frag) * hw.frag
    )
    payloads = [4 * m * int(v) for v in A] + [8 * m * int(v) for v in Z]
    assert jump == steps * sum(map(padded, payloads))
    assert sum(t["logical_B"] for t in gu + dw) == (P - 1) * sum(payloads)
    assert sum(t["add_ops"] for t in gu + dw) == (P - 1) * m * (H + 2 * F)
    out_hops = sum(d * s for d, s in zip(dist, x))
    z_hops = 0 if alt else sum(d * s for d, s in zip(dist, z))
    bcast = (P - 1) * sum(x + z)
    total_hops = sum(t["byte_hops"] for t in r)
    assert total_hops == jump + bcast + out_hops + z_hops
    flops = 6 * m * int(A.sum() * Z.sum())
    assert flops == 6 * m * H * F
    tail = 6 * m * a * b / hw.pe
    fenced = tail + sum(t["ns"] for t in r)
    inc = schedule(m, hw, g, alt)
    mapping = sum(inc.values())
    empty = sum(schedule(m, hw, g, alt, False).values())
    lower = max(tail, empty)
    assert lower - 1.0e-7 <= mapping <= fenced + 1.0e-7
    return dict(
        tokens=m,
        root=root,
        live_B=live,
        flops=flops,
        tail_matrix_ns=tail,
        communication_only_ns=empty,
        ideal_overlap_ns=lower,
        fenced_ns=fenced,
        mapped_ns=mapping,
        reduction_wire_B=sum(t["wire_B"] for t in gu + dw),
        reduction_byte_hops=jump,
        bcast_byte_hops=bcast,
        z_diag_byte_hops=z_hops,
        out_diag_byte_hops=out_hops,
        total_byte_hops=total_hops,
        reduction_ops=sum(t["add_ops"] for t in gu + dw),
        **{k + "_exposed_ns": v for k, v in inc.items()},
    )


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def historical(steps):
    """Map the original layer-23 counts to single-copy owners in die order."""
    cfg = compute_model.H200RooflineConfig()
    assert [s["step_id"] for s in steps] == list(range(112, 128))
    assert (
        cfg.expert_weight_bytes == 3 * H * F
        and cfg.activation_bytes_per_expert_token == 3 * H * 2
    )
    records = []
    for step in steps:
        v = [int(step["expert_counts"].get(str(i), 0)) for i in range(256)]
        assert min(v) >= 0 and sum(v) == 8192 * 8
        native = compute_model.compute_rank_roofline_from_rank_expert_tokens(
            [{d: n} if n else {} for d, n in enumerate(v)], cfg
        )
        assert native["rank_expert_tokens"] == v
        ranks = []
        for d, n in enumerate(v):
            # Check unmodified TP2 bytes and FLOPs before constructing the
            # new compute branch. The expert weights enter once per step.
            weight = 3 * H * F if n else 0
            act = 3 * H * 2 * n
            assert native["rank_active_experts"][d] == int(n > 0)
            assert native["rank_bytes"][d] == weight + act
            assert native["rank_flops"][d] == 6 * H * F * n
            mem = native["rank_memory_us"][d]
            peak = native["rank_compute_us"][d]
            close(mem, (weight + act) / (cfg.hbm_bw_tbps * 1e6))
            close(peak, 6 * n * H * F / (cfg.effective_tflops * 1e6))
            close(native["rank_total_us"][d], max(mem, peak))
            ranks.append(
                {
                    "step_id": step["step_id"],
                    "die": d,
                    "tokens": n,
                    "matrix_flops": int(native["rank_flops"][d]),
                    "tp2_weight_B": weight,
                    "tp2_activation_B": act,
                    "tp2_memory_us": mem,
                    "original_peak_compute_us": peak,
                    "original_roofline_us": native["rank_total_us"][d],
                }
            )
        records.append(ranks)
    return records, cfg


def evaluate(steps, hw, g, alt, kind, detailed=False):
    units = {m: tile(m, hw, g, alt) for m in range(1, hw.micro + 1)}
    # Microbatches share one resident weight set. They reuse the same
    # accumulators, so overlap is modeled within but not across batches.
    per_load = {}
    for n in {r["tokens"] for rows in steps for r in rows}:
        q, t = divmod(n, hw.micro)

        def aggregate(key, q=q, t=t):
            return q * units[hw.micro][key] + (units[t][key] if t else 0)

        assert aggregate("flops") == 6 * n * H * F
        per_load[n] = dict(
            full_tiles=q,
            tail_tokens=t,
            tail_matrix_us=aggregate("tail_matrix_ns") / 1000,
            mapped_branch_us=aggregate("mapped_ns") / 1000,
            mapping_only_us=aggregate("communication_only_ns") / 1000,
            ideal_branch_us=aggregate("ideal_overlap_ns") / 1000,
            fenced_branch_us=aggregate("fenced_ns") / 1000,
            sram_peak_B=units[min(hw.micro, n)]["live_B"] if n else 0,
            **{
                k: aggregate(k)
                for k in units[1]
                if k.endswith(("_byte_hops", "_exposed_ns"))
                or k in ("reduction_wire_B", "reduction_ops")
            },
        )
    all_ranks, maxima = [], []
    for rows in steps:
        completions = []
        for base in rows:
            a = per_load[base["tokens"]]
            mem = base["tp2_memory_us"]
            final = max(mem, a["mapped_branch_us"])
            no_network = max(mem, a["tail_matrix_us"])
            low = max(mem, a["ideal_branch_us"])
            high = max(mem, a["fenced_branch_us"])
            assert base["original_roofline_us"] - 1.0e-8 <= no_network <= low + 1.0e-8
            assert low - 1.0e-8 <= final <= high + 1.0e-8
            assert (
                abs(
                    sum(v for k, v in a.items() if k.endswith("_exposed_ns")) / 1000
                    - a["mapped_branch_us"]
                )
                < 1.0e-8
            )
            completions.append(
                dict(
                    variant=kind,
                    **base,
                    **a,
                    ffn_die_us=final,
                    tail_no_noc_us=no_network,
                    ideal_overlap_us=low,
                    fully_fenced_us=high,
                    memory_bound=int(mem > a["mapped_branch_us"]),
                )
            )
        hotspot = max(completions, key=lambda c: c["ffn_die_us"])
        summary = {
            "variant": kind,
            "step_id": hotspot["step_id"],
            "critical_die": hotspot["die"],
            "tokens": hotspot["tokens"],
            "memory_bound_dies": sum(c["memory_bound"] for c in completions),
        }
        # Re-select the maximum independently under every counterfactual.
        for key in (
            "ffn_die_us",
            "original_roofline_us",
            "tail_no_noc_us",
            "ideal_overlap_us",
            "fully_fenced_us",
        ):
            winner = max(completions, key=lambda c: c[key])
            summary[key] = winner[key]
            summary[key[:-3] + "_die"] = winner["die"]
        for k, v in hotspot.items():
            if k.endswith("_exposed_ns") or k in (
                "tp2_memory_us",
                "original_peak_compute_us",
                "tail_matrix_us",
                "mapped_branch_us",
                "mapping_only_us",
                "total_byte_hops",
                "sram_peak_B",
                "reduction_wire_B",
                "reduction_ops",
            ):
                summary[k] = v
        maxima.append(summary)
        if detailed:
            all_ranks.extend(completions)
    fields = (
        "ffn_die_us",
        "original_roofline_us",
        "tail_no_noc_us",
        "ideal_overlap_us",
        "fully_fenced_us",
        "tp2_memory_us",
        "tail_matrix_us",
        "mapped_branch_us",
        "mapping_only_us",
        "total_byte_hops",
    )
    result = dict(
        variant=kind,
        groups=g,
        down_alternates_axis=alt,
        fragment_B=hw.frag,
        packet_B=hw.packet,
        link_B_per_ns=hw.bw,
        microbatch=hw.micro,
        vec_ratio=hw.vec_ratio,
        **{key: mean(s[key] for s in maxima) for key in fields},
    )
    result.update(
        sram_peak_B=max(r["live_B"] for r in units.values()),
        sram_capacity_B=hw.capacity,
        incremental_noc_us=result["ffn_die_us"] - result["tail_no_noc_us"],
        tail_cost_us=result["tail_no_noc_us"] - result["original_roofline_us"],
    )
    if detailed:
        result["critical_dies"] = [s["critical_die"] for s in maxima]
        result["exposed_us"] = {
            k[:-11]: mean(s[k] for s in maxima) / 1000
            for k in maxima[0]
            if k.endswith("_exposed_ns")
        }
        close(sum(result["exposed_us"].values()), result["mapped_branch_us"])
    tiles = [dict(variant=kind, **x) for x in units.values()]
    return result, maxima, all_ranks, tiles


def run(tail, out):
    steps, cfg = historical(tail)
    hw = mesh.HW(bw=BINARY, tflops=cfg.effective_tflops, hbm=cfg.hbm_bw_tbps * 1000.0)
    evidence = {"config": cfg.to_dict(), "tests": self_test(hw)}
    allsteps, ranks, tiles, variants = [], [], [], []
    for kind, g, alt in [("W4", 1, False), ("W5", 8, True)]:
        result, step_rows, die_rows, unit_rows = evaluate(steps, hw, g, alt, kind, True)
        evidence[kind] = result
        allsteps.extend(step_rows)
        ranks.extend(die_rows)
        tiles.extend(unit_rows)
        for case, config, control in [
            ("base", hw, alt),
            ("fragment_256", replace(hw, frag=256), alt),
            ("fragment_512", replace(hw, frag=512), alt),
            ("fragment_2048", replace(hw, frag=2048), alt),
            ("decimal_link", replace(hw, bw=256.0), alt),
            ("both_alternate", hw, True),
            ("both_fixed", hw, False),
            ("micro_32", replace(hw, micro=32), alt),
            ("vec_1_16", replace(hw, vec_ratio=1 / 16), alt),
            ("vec_1_4", replace(hw, vec_ratio=1 / 4), alt),
        ]:
            data = evaluate(steps, config, g, control, kind)[0]
            if case == "base":
                close(data["ffn_die_us"], result["ffn_die_us"])
            variants.append(dict(case=case, **data))
        print(kind, "mean FFN critical die (us)", result["ffn_die_us"], flush=True)
    assert len(allsteps) == 32 and len(ranks) == 8192 and len(tiles) == 128
    evidence["sensitivity"] = variants
    for filename, rows in zip(FILES[1:], (allsteps, ranks, tiles, variants)):
        write_csv(out / filename, rows)
    with (out / "ffn.json").open("x", encoding="utf8") as f:
        json.dump(evidence, f, indent=2, allow_nan=False)
        f.write("\n")
    return evidence
