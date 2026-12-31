# Algorithm 2 in ASTRA-Sim

[Figure 12](../../README.md#figure-12) uses projected lane shares for Full
(11.08% lower MoE latency than Rail+Mapping). Here the [allocator](SideIO.cpp)
assigns whole ports every 20 ns from live traffic. To measure the effect of
reassigning ports, compare `alg2_online` with `rail_budget` on the same traces.

## Results

Each reduction is the mean of `100 × (1 − policy latency / baseline latency)`
over eight configurations. We use two baselines, the original Rail+Mapping
and fixed ports with the same arbitration period and pipeline delay as
the online policies. All policies here use each batch's own TP2 traces (T).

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

## Traffic inputs

The [matched replay](replay_matched.py) keeps each target batch's placement
and expert compute time fixed. It checks all 128 Figure 12 windows against
the per-step traffic. The projection specifies bytes without arrival
times, so A sends each eight-step window as one round.

| Replay | Traffic and routing | Window lane vs. archived Rail¹ | Algorithm 2 vs. matched fixed ports |
| --- | --- | ---: | ---: |
| A | All Figure 12 windows, B64 sources, TP3 replica selection | 16.95% | 22.47% |
| L | Last two windows only | 22.42% | 29.42% |
| P | Same two windows sent as 16 steps | 19.93% | 27.04% |
| R | Each batch's own source counts | 17.98% | 22.03% |
| T | TP2 cost-aware replica selection, as in the results above | 14.71% | 18.11% |

¹ Only `plan_lane` reads the [precomputed shares](traffic.py). Each edge
serves the earliest window at its queue heads. Packets may wait for their
window's grants. Scale archived Rail communication by the ratio of
`plan_lane` to native Rail (`off`) communication on that input, then add
expert compute once. A changes injection, routing, link timing and queueing
relative to the original projection.

The last column uses the replay times directly, with no Rail scaling.
Algorithm 2 is faster than fixed ports at all eight points in each row.

## Figure 9(a) estimate

For Figure 9(a), the default Algorithm 2 run on T (16 wafers of 4×4, 8K, B32,
ε = 0.01) gives estimated peak throughput ratios of 9.08× over vLLM+DGX
and 2.07× over vLLM+LS. We replace only the MoE communication term for
DeepSeek HACMO across 58 routed layers in the
[reference table](../../../../ae/expected-results/overall/simulated_layers.csv).

## Model and timing

- DeepSeek-V3.2, 256 dies, 16 wafers of 4×4 or 4 wafers of 8×8, batches
  16/32/64/128 per die, seed 17. T uses TP2 steps 112–127. Within each
  input set the policies share placement, routes, links and callbacks.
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
  Subtract the maximum idle-control time and divide by 16,000 (128,000 for A)
  for µs per step. L uses its own two-round idle control. Add the archived
  Rail+Mapping expert compute time once.
  The original Rail (`stock`) uses native links. The matched fixed-port control
  (`rail_budget`) uses the same time slots and rounding as Algorithm 2.

## Reproduce

To summarize the included [online](timings.csv) and [matched](matched.csv)
timings, run from the repository root with Python 3.10+.

```bash
exp=hacmo/interconnect/experiments/online
python "$exp/summarize.py" --matched
```

For a fresh simulation, follow the [setup instructions](../../../../docs/REPRODUCING.md)
on Linux x86-64 and install `libtcmalloc-minimal4`. Keep the TP2 samples,
placements and traces in place. Use a new output directory.

```bash
exp=hacmo/interconnect/experiments/online
out=ae/work/online
ulimit -n 8192
bash ae/run_full.sh tp2  # skip if the full TP2 output is ready
bash "$exp/build.sh" "$out" --buffered
python "$exp/replay.py" --work "$out" --jobs 4
python "$exp/replay_matched.py" --work "$out" --jobs 4
python "$exp/summarize.py" "$out/timings.csv" --matched "$out/matched.csv"
```

The build tests the [allocator](SideIO.cpp) in a private ASTRA-Sim copy.
Optional `--buffered` caches immutable traces in host memory for the
instrumented binary. The stock binary retains the original reader.

- `replay.py` regenerates the online comparison on T and checks stock and
  disabled-controller timings rank by rank.
- `replay_matched.py` rebuilds A, L, P and R, uses the original T traces
  and generates offline plans for all five sets. It verifies 40 trace
  fingerprints, runs five policies plus an idle control per input and
  checks all 40 output rows. P and R must agree rank by rank at B64.
  This command can also run independently after the build.
