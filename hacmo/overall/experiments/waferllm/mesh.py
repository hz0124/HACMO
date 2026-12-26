"""Single-die mapping primitives. Internal units are ns, byte, operation.
An axis reduction consumes one partial from each PE. A grouped plan is a list
of chains toward local middle roots followed by ONE chain of those roots.
"""

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache as cache

import numpy as np


def sizes(n, p):
    q, r = divmod(n, p)
    return tuple(q + (i < r) for i in range(p))


def slices(n, p):
    i = 0
    for m in sizes(n, p):
        yield slice(i, i + m)
        i += m


@dataclass(frozen=True)
class HW:
    p: int = 68
    tflops: float = 1979.0
    bw: float = 256.0
    hop: float = 2.0
    packet: int = 128
    frag: int = 128  # reducer processes a fragment before forwarding
    vec_ratio: float = 0.125
    sram_bw: float = 512.0
    hbm: float = 4800.0  # aggregate
    micro: int = 64

    @property
    def pe(self):
        return self.tflops * 1000 / (self.p * self.p)

    @property
    def vec(self):
        return self.pe * self.vec_ratio

    @property
    def capacity(self):
        return 440 * 1024**2 // self.p**2


@cache(None)
def plan(p, g):
    assert 0 < g <= p
    groups = [tuple(range(z.start, z.stop)) for z in slices(p, g)]
    roots = tuple(z[len(z) // 2] for z in groups)
    phases = [tuple(groups)]
    if g > 1:
        phases.append((roots,))
    return tuple(phases), roots[g // 2]


def chain(z):
    # edge order is a valid topological order, even for unequal halves
    j = len(z) // 2
    return [(z[k], z[k + 1]) for k in range(j)] + [
        (z[k], z[k - 1]) for k in range(len(z) - 1, j, -1)
    ]


def verify_tree(p, g):
    phases, root = plan(p, g)
    active = {i: {i} for i in range(p)}
    for phase in phases:
        dirs = set()
        for z in phase:
            for u, v in chain(z):
                assert active[u].isdisjoint(active[v])
                active[v].update(active.pop(u))
                step = 1 if v > u else -1
                for s in range(u, v, step):
                    assert (s, s + step) not in dirs
                    dirs.add((s, s + step))
    assert active == {root: set(range(p))}


def combine(parts, g, op=np.add):
    phases, root = plan(len(parts), g)
    work = list(parts)
    for phase in phases:
        for z in phase:
            for u, v in chain(z):
                work[v] = op(work[v], work[u])
                work[u] = None
    assert sum(x is not None for x in work) == 1
    return root, work[root]


def wire(b, h, hw):
    if b == 0 or h == 0:
        return 0.0
    return b / hw.bw + h * hw.hop + (h - 1) * min(b, hw.packet) / hw.bw


def traffic(name, t=0.0, **kw):
    assert math.isfinite(t) and t >= 0
    return dict(stage=name, ns=float(t), **kw)


def line(name, b, h, hops, hw, **kw):
    return traffic(
        name,
        wire(b, h, hw),
        peak_link_B=int(b),
        max_hops=int(h),
        byte_hops=int(hops),
        **kw,
    )


@cache(None)
def reduction_phase(z, b, hw):
    """Fluid-speed FIFO pipeline on two non-intersecting chains.
    Within a phase every directed link has one producer. Each interior
    reducer forwards a segment after the add. Two arms share the root ALU.
    At the root, process the first completed arm first in each segment.
    Final short segments are charged in full (padded accumulator slots).
    """
    if len(z) == 1 or not b:
        return 0.0
    frag = min(hw.frag, b)
    count = math.ceil(b / frag)
    add = max(frag / 4 / hw.vec, frag * 2 / hw.sram_bw)
    period = max(frag / hw.bw, add)
    k = len(z) // 2
    arms = []
    for a in (z[: k + 1], z[k:]):
        if len(a) > 1:
            arms.append(
                sum(wire(frag, v - u, hw) for u, v in itertools.pairwise(a))
                + (len(a) - 2) * add
            )
    # arrivals of each arm have constant spacing 'period'. For sorted
    # streams the final completion is max_j(arrival[j]+remaining[j]*add).
    # Between changes of arm overlap this function is linear up to a
    # constant staircase, with identical increments each period.
    finish = 0.0
    for start in arms:
        cand = {0, count - 1}
        for other in arms:
            for delta in (0, (count - 1) * period):
                x = math.floor((other + delta - start) / period)
                cand.update([x - 1, x, x + 1])
        for i in cand:
            if 0 <= i < count:
                t = start + i * period
                remaining = sum(
                    count - max(0, min(count, math.ceil((t - s) / period - 1e-8)))
                    for s in arms
                )
                finish = max(finish, t + remaining * add)
    return finish


def reduce_line(name, elems, hw, g):
    # elems has one element count per independent line (possibly one active).
    phases, root = plan(hw.p, g)
    bs = [4 * int(x) for x in elems]
    padded = [math.ceil(b / hw.frag) * hw.frag if b > hw.frag else b for b in bs]
    out = []
    for i, phase in enumerate(phases):
        dist = sum(z[-1] - z[0] for z in phase)
        edges = sum(len(z) - 1 for z in phase)
        ns = max(reduction_phase(z, max(bs), hw) for z in phase)
        out.append(
            traffic(
                name + "." + str(i + 1),
                ns,
                peak_link_B=max(padded) if edges else 0,
                byte_hops=sum(padded) * dist,
                wire_B=sum(padded) * edges,
                logical_B=sum(bs) * edges,
                add_ops=sum(elems) * edges,
                root=root if i == len(phases) - 1 else -1,
                groups=len(phase),
                edges_per_line=edges,
            )
        )
    assert sum(x["edges_per_line"] for x in out) == hw.p - 1
    return out


def broadcast(name, blocks, roots, hw):
    assert len(blocks) == len(roots)
    # One outward multicast per line, both directions independent.
    h = [max(r, hw.p - 1 - r) for r in roots]
    t = line(
        name,
        max(blocks),
        max(h),
        sum(blocks) * (hw.p - 1),
        hw,
        delivered_B=sum(blocks) * (hw.p - 1),
    )
    t["ns"] = max(wire(b, d, hw) for b, d in zip(blocks, h))
    return t


def diag(name, blocks, root, hw):
    # Move each independent output slice to the die's diagonal SRAM buffers.
    d = [abs(i - root) for i in range(hw.p)]
    t = line(
        name,
        max(b if h else 0 for b, h in zip(blocks, d)),
        max(d),
        sum(b * h for b, h in zip(blocks, d)),
        hw,
    )
    t["ns"] = max(wire(b, h, hw) for b, h in zip(blocks, d))
    return t


def require_sram(used, hw):
    if used > hw.capacity:
        raise MemoryError((used, hw.capacity))
