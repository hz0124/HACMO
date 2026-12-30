# Interconnect allocation (TP3)

## Crossbar bandwidth allocation

The crossbar in Section VII-A lets dies on each wafer edge share a fixed
I/O bandwidth budget. Figure 12 models projected demand per window.
[Algorithm 2](experiments/online/SideIO.cpp) in Section VII-B assigns
whole ports from live queue and transit statistics in ASTRA-Sim.

## Figure 12

When most groups are active, assigning one port to each leaves few ports
for hotspots. To balance service times, the Full configuration models
lane-level allocation as continuous shares of a port's bandwidth.

| Figure 12 configuration | Policy | Allocation rule |
| --- | --- | --- |
| Crossbar | `port_exit` | Give each active group one port, then assign remaining ports by exit demand. |
| Full | `lane_exit` | Allocate bandwidth in proportion to projected exit bytes in the same window. |

Both [ae-v2](https://doi.org/10.5281/zenodo.21543359) and
[camera-ready-v1](https://doi.org/10.5281/zenodo.22658850) use `lane_exit`
for Full. Figure 9 also uses this policy for HACMO on DeepSeek.
Across the [eight camera-ready configurations](../../ae/expected-results/tp3/tp3_metrics.csv),
Full reduces total MoE latency by an average of 11.08% relative to
Rail+Mapping and 4.64% relative to Crossbar.

## Algorithm 2

The [online replay](experiments/online/) compares `alg2_online` with fixed
ports under the same traffic, port budget and arbitration clock. With
each batch's TP2 traces, it reduces MoE latency in all eight configurations
by 18.11% on average. The [input comparison](experiments/online/#traffic-inputs)
also tests the original Figure 12 traffic matrices.

## Reproduction

The [window model](scripts/probe_lane_allocation.py) uses B64 source counts
and each batch's placement. It scales the simulated TP2 Rail communication
time by the [modeled](../../supernode_sim/plugins/crossbar.py) policy-to-Rail
time ratio. The [final pack](scripts/build_lane_level_final_pack.py) uses
`lane_exit` for Full and adds the same expert compute time to both policies.

Run from the repository root after setup. Figure 12 uses
`ae/work/tp3/final/tp3_metrics.csv`.

```bash
bash ae/run_full.sh tp2  # skip if ae/work/tp2/camera_ready_pack is ready
bash ae/run_full.sh tp3
```

See [reproduction](../../docs/REPRODUCING.md),
[expected results](../../docs/EXPECTED_RESULTS.md), and
[source map](../../docs/repository-map.md) for dependencies and outputs.
Optional exploratory helpers retain historical input defaults; the `ae/`
workflow supplies explicit paths for the supported conference experiment.
