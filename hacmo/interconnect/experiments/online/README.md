# Online port allocation in ASTRA-Sim

[Figure 12](../../README.md) estimates bandwidth shares from projected
window traffic. Its Full configuration uses the batch-64 source counts
with each batch's placement. The mean per-configuration reduction in total
MoE latency is 11.08% relative to Rail+Mapping. Here we replay each batch's
own traffic and assign bandwidth from live queues in ASTRA-Sim.
Both the traffic inputs and the timing method change, so the difference
from Figure 12 cannot be attributed to the allocation rule alone.

## Results

Each percentage is the mean of `100 × (1 − policy latency / baseline latency)`
over eight configurations. We use two baselines, the original Rail+Mapping
and fixed ports with the same arbitration period and pipeline delay as
the online policies.

| Online policy | vs. Rail+Mapping | vs. fixed ports with matched timing |
| --- | ---: | ---: |
| One per active die, then maximize `q/(x+1)` (`port_exit`) | 16.87% | 17.39% |
| Queue-only marginal gain, whole ports (`greedy_port`) | 17.60% | 18.11% |
| Queue-only marginal gain, discrete lanes (`greedy_lane`) | 17.91% | 18.43% |
| Continuous shares proportional to current queue bytes (`lane_exit`) | 18.72% | 19.23% |
| Algorithm 2, whole ports and idle-port reuse (`alg2_online`) | 17.60% | 18.11% |

With ε = 0.01, Algorithm 2 takes 1.46% longer on average than
online `lane_exit`. Disabling idle-port reuse (`alg2_no_reuse`) leaves
the reduction against Rail+Mapping at 17.60% after rounding. Increasing
only ε to 1 (`alg2_eps1`) raises the reduction to 19.23%, reversing the
ordering with online `lane_exit`.

For Figure 9(a), the default Algorithm 2 run (16 wafers of 4×4, 8K, B32,
ε = 0.01) gives estimated peak throughput ratios of 9.08× over vLLM+DGX
and 2.07× over vLLM+LS. We replace only the MoE communication term for
DeepSeek HACMO across 58 routed layers in the
[reference table](../../../../ae/expected-results/overall/simulated_layers.csv).

## Model and timing

- DeepSeek-V3.2, 256 dies, 16 wafers of 4×4 or 4 wafers of 8×8, batches
  16/32/64/128 per die, seed 17. All policies replay TP2 steps 112–127
  with the same placement, routes, mesh links and completion callbacks.
- We model a 20 ns arbitration period. Each 4×4 edge has four full-duplex
  ports at 500 GiB/s each. Each 8×8 edge has eight at 900 GiB/s each
  ([ASTRA-Sim units](../../../../astra-sim/extern/network_backend/analytical/common/NetworkFunction.cpp)).
  Each external hop adds 20 ns of pipeline delay once per chunk.
  `greedy_lane` divides a port into 10 or 18 equal lanes.
- For Algorithm 2 (Section VII-B), start each round with zero grants.
  Give each successive port to the die maximizing
  `(q + 0.5 t) / ((x + ε)(x + 1 + ε))`, where `x` counts grants,
  `q` sums outstanding transmit and receive bytes and `t` counts transit
  bytes arriving since the last round. Corners split demand equally
  between adjacent edges. Only Algorithm 2 can reuse idle port time for
  complete, queued local chunks along the same edge.
- [Timings](timings.csv) are maximum rank communication times in ns.
  Subtract the maximum idle-control time, divide by 16,000 for µs per
  step and add the archived Rail+Mapping expert compute time once.
  The original Rail (`stock`) uses native links. The matched fixed-port control
  (`rail_budget`) uses the same time slots and rounding as Algorithm 2.

## Reproduce

From the repository root, summarize the included timings with Python 3.10+.

```bash
exp=hacmo/interconnect/experiments/online
python "$exp/summarize.py"
```

For a fresh simulation, follow the [setup instructions](../../../../docs/REPRODUCING.md)
on Linux x86-64, install `libtcmalloc-minimal4` and run
`bash ae/run_full.sh tp2` once. Keep its per-batch traces in place.
Use a new output directory for each replay.

```bash
exp=hacmo/interconnect/experiments/online
out=ae/work/online
ulimit -n 8192
bash "$exp/build.sh" "$out"
python "$exp/replay.py" --work "$out" --jobs 4
python "$exp/summarize.py" "$out/timings.csv"
```

The build applies [the network hooks](astra.patch) only to a private source
copy and tests the [allocator](SideIO.cpp). The replay verifies all 4,096
trace files and checks the unmodified and disabled-controller timings rank
by rank. The final command compares all eight rows with the included timings.
