"""Replace the TP1 compute suffix, preserving the original timer graph and
the native per-rank window merge, trace writer and congestion-aware backend.
No historic aggregate latency is an input to this mapped simulation.
"""

import collections
import math
from collections import Counter
from dataclasses import replace

from supernode_sim.backends import tp1_astra as tp

from .mesh import chain, plan, sizes, verify_tree

H = 128
P = 68
B = 32
D = 576
CAP = 440 * 1024**2 // P**2
_build_tp1_graph = tp._build_graph


def groups(n, kind):
    return 1 if kind == "W4" else round(math.sqrt(n))


def tile_layout(lens):
    # row-major 4x8 uniform partition of the physical mesh. No traffic or
    # hotness enters this decision. x is feature, y is selected sequence.
    assert len(lens) == 32
    launch = []
    placements = []
    occupied = set()
    for lane, n in enumerate(lens):
        y0 = 17 * (lane // 8)
        nx = sizes(P, 8)[lane % 8]
        x0 = sum(sizes(P, 8)[: lane % 8])
        ids = [[P * (y0 + y) + x0 + x for x in range(nx)] for y in range(17)]
        ny = sizes(n, 17)
        for row, tokens in zip(ids, ny):
            assert not occupied.intersection(row)
            occupied.update(row)
            placements.extend(row[i % nx] for i in range(tokens))
        launch.append((ids, ny, nx))
    assert occupied == set(range(P * P)) and len(placements) == sum(lens)
    return placements, launch


class Mapped:
    def __init__(self, kind, panel, windows, lengths):
        if kind not in ("W4", "W5"):
            raise ValueError(kind)
        self.ids = [w.window_id for w in windows]
        self.kind = kind
        self.panel = panel
        self.windows = []
        self.lengths = lengths
        assert H % panel == 0
        for n in (8, 9, 17):
            verify_tree(n, groups(n, kind))

    def compute(self, r, name, deps, ops=0, vector=False):
        # one native PE compute engine. Vector throughput is only used for
        # the reduction adds/comparisons, common epilogues have no new fee.
        rate = self.cfg.die_compute_tflops * 1e6 / (P * P) / (8 if vector else 1)
        us = ops / rate
        ticks = tp._scaled_duration_us(us, self.cfg.time_scale)
        self.busy[r] += us
        self.work[name] += ops
        self.quant[name] += ticks
        return self.g.add_node(
            r, tp._Node("compute", name, tuple(dict.fromkeys(deps)), duration_us=ticks)
        )

    def send(self, name, u, v, dep, b):
        if u == v:
            return dep
        _, rec = self.g.add_flow(
            family=name, src=u, dst=v, size_bytes=b, item_count=1, send_deps=(dep,)
        )
        return rec

    def spread(self, name, line, root, dep, b):
        out = {line[root]: dep}
        for step, end in ((1, len(line)), (-1, -1)):
            for i in range(root + step, end, step):
                u, v = line[i - step], line[i]
                out[v] = self.send(name, u, v, out[u], b)
        assert len(out) == len(line)
        return out

    def reduce(self, name, line, dep, num):
        n = len(line)
        phases, root = plan(n, groups(n, self.kind))
        out = dep.copy()
        witness = {v: 1 << j for j, v in enumerate(line)}
        for i, phase in enumerate(phases):
            for block in phase:
                incoming = collections.defaultdict(list)
                # Pairwise nearest-neighbor chains in each phase. Both arms
                # receive before the root's vector combine. Intermediate root
                # arrivals are independently ready, no global phase barrier.
                for a, b in chain(block):
                    u, v = line[a], line[b]
                    assert not (witness[u] & witness[v])
                    witness[v] |= witness.pop(u)
                    if incoming[u]:
                        out[u] = self.compute(
                            u,
                            name + "_add",
                            [out[u], *incoming[u]],
                            num * len(incoming[u]),
                            True,
                        )
                    incoming[v].append(
                        self.send(name + str(i + 1), u, v, out.pop(u), 4 * num)
                    )
                v = line[block[len(block) // 2]]
                if incoming[v]:
                    out[v] = self.compute(
                        v,
                        name + "_add",
                        [out[v], *incoming[v]],
                        num * len(incoming[v]),
                        True,
                    )
        assert witness == {line[root]: (1 << n) - 1}
        assert set(out) == {line[root]}
        return root, out[line[root]]

    def one_lane(self, grid, seq, nx, landing):
        cols = [list(col) for col in zip(*grid)]
        latent = sizes(512, nx)
        rope = sizes(64, nx)
        dims = [l + r for l, r in zip(latent, rope)]
        center = 8
        assert sum(dims) == 576
        m = self.panel
        # One aggregated exchange per pair of landing cores in an S row.
        # During ingress keep raw slots and decoded column shards. The Q
        # owner reuses emitted head slots for O. Softmax works in-place.
        k_ready = {}
        prev = {}
        for row, s in zip(grid, seq):
            counts = sizes(s, nx)
            for x, r in enumerate(row):
                assert counts[x] == self.counts[r]
                prev[r] = 0
                self.ram = max(
                    self.ram,
                    counts[x] * 768 + 2 * s * dims[x] + 2 * H * dims[x] + 4096,
                    2 * s * dims[x]
                    + 2 * H * dims[x]
                    + 2 * m * dims[x]
                    + 3 * 4 * m * s
                    + 4096,
                )
            for x, r in enumerate(row):
                deps = []
                for a, u in enumerate(row):
                    deps.append(
                        self.send("kv_split", u, r, landing[u], 2 * counts[a] * dims[x])
                    )
                k_ready[r] = self.compute(r, "kv_ready", deps)
                self.local_kv += 2 * counts[x] * dims[x]
        for off in range(0, H, m):
            q = {}
            partial = {}
            for x, col in enumerate(cols):
                q.update(
                    self.spread(
                        "q_column", col, center, prev[col[center]], 2 * m * dims[x]
                    )
                )
            logits = {}
            for row, s in zip(grid, seq):
                nodes = {
                    r: self.compute(
                        r, "qk", [prev[r], q[r], k_ready[r]], 2 * m * s * dims[i]
                    )
                    for i, r in enumerate(row)
                }
                xr, logit = self.reduce("qk_sum", row, nodes, m * s)
                logits[row[xr]] = logit
            # Keep the softmax collective dependencies. As in TP1 we charge
            # no distinct local exp/div cost. Compute a global normalizer
            # for each head, not per sequence stripe.
            spine = cols[xr]
            ry, mx = self.reduce("max", spine, logits, m)
            norms = self.spread("max_cast", spine, ry, mx, 4 * m)
            starts = {
                r: self.compute(r, "exp_sum_ready", [logits[r], norms[r]])
                for r in spine
            }
            ry, z = self.reduce("den", spine, starts, m)
            sums = self.spread("den_cast", spine, ry, z, 4 * m)
            for row, s in zip(grid, seq):
                probs = self.spread("prob", row, xr, sums[row[xr]], 2 * m * s)
                for x, r in enumerate(row):
                    # 512 latent columns, plus 64 zero value slots, so the
                    # same 2*2*128*576 total work as the audited TP1.
                    partial[r] = self.compute(
                        r, "sv", [probs[r], k_ready[r]], 2 * m * s * dims[x]
                    )
            for x, col in enumerate(cols):
                yr, val = self.reduce(
                    "sv_sum", col, {r: partial[r] for r in col}, m * dims[x]
                )
                # Hold the panel until the reduction send has been issued.
                restored = self.send(
                    "out_owner", col[yr], col[center], val, 2 * m * latent[x]
                )
                for y, r in enumerate(col):
                    prev[r] = restored if y == center else len(self.g.nodes[r]) - 1
            # The center for each x launches the next Q only after receiving
            # the entire previous output, which depends on all contributions.

    def build(self, cfg, accesses, prefetches):
        assert not prefetches
        wi = len(self.windows)
        placements, regions = tile_layout(self.lengths[wi])
        assert len(placements) == len(accesses)
        moved = tuple(
            replace(a, consumer_core=r, cache_target_core=r)
            for a, r in zip(accesses, placements)
        )
        self.cfg = cfg
        self.g, s = _build_tp1_graph(cfg, moved, ())
        self.busy = [0.0] * (P * P)
        self.counts = s["access_counts"]
        self.work = Counter()
        self.quant = Counter()
        self.local_kv = self.ram = 0
        self.removed = 0
        landing = {}
        for r, nodes in enumerate(self.g.nodes):
            # Recover the exact predecessor set after packetization. Remove
            # every old fused QK+SV measurement before emitting any new ones.
            deps = set()
            while nodes and nodes[-1].name.startswith("hbm_compute_"):
                spec = nodes.pop()
                deps.update(spec.deps)
                self.removed += 1
            assert deps and 0 in deps and max(deps) < len(nodes)
            assert all(
                n.kind != "compute" or n.name == "preceding_phase" for n in nodes
            )
            landing[r] = self.compute(r, "kv_landed", sorted(deps))
        for region in regions:
            self.one_lane(*region, landing)
        assert self.ram <= CAP, (self.ram, CAP)
        n = len(accesses)
        assert self.work["qk"] == self.work["sv"] == n * D * H * 2
        count = Counter()
        byte = Counter()
        hops = Counter()
        for f in self.g.flows:
            count[f.family] += 1
            byte[f.family] += f.size_bytes
            hops[f.family] += f.size_bytes * (
                abs(f.src // P - f.dst // P) + abs(f.src % P - f.dst % P)
            )
        assert byte["kv_split"] + self.local_kv == 2 * D * n
        assert (
            byte["hbm_demand"]
            + sum(a.hbm_wire_bytes for a in moved if a.consumer_core == a.hbm_port_core)
            == 768 * n
        )
        assert byte["q_column"] == 32 * 2 * D * H * 16
        assert sum(byte["sv_sum" + str(i)] for i in (1, 2)) == 32 * 4 * D * H * 16
        assert sum(byte["qk_sum" + str(i)] for i in (1, 2)) == sum(
            sum(y) * 4 * H * (nx - 1) for _, y, nx in regions
        )
        assert byte["prob"] == sum(sum(y) * 2 * H * (nx - 1) for _, y, nx in regions)
        for fam in ("den", "max"):
            assert (
                sum(byte[fam + str(i)] for i in (1, 2))
                == byte[fam + "_cast"]
                == 32 * 4 * H * 16
            )
        report = {
            "window": self.ids[wi],
            "n": n,
            "removed_fused_nodes": self.removed,
            "flows": count,
            "bytes": byte,
            "byte_hops": hops,
            "work": self.work,
            "charged_ticks": self.quant,
            "sram_upper_B": self.ram,
            "kv_local_B": self.local_kv,
            "hbm_wire_B": 768 * n,
        }
        print(report["window"], len(self.g.flows), "flows", self.ram, "B", flush=True)
        self.windows.append(report)
        s.update(
            compute_busy_us=self.busy,
            flow_count=len(self.g.flows),
            communication_bytes=sum(byte.values()),
        )
        del s["flows"]
        return self.g, s
