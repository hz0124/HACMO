# Interconnect allocation (TP3)

## Crossbar bandwidth allocation

The crossbar in Section VII-A lets dies on each wafer edge share a fixed
I/O bandwidth budget at different granularities. Algorithm 2 in Section VII-B
assigns whole ports by marginal gain using queue and transit statistics.
Figure 12 evaluates two other policies based on projected exit traffic.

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

A separate [ASTRA-Sim replay](experiments/online/) compares Algorithm 2
with four online allocation policies using the same TP2 traffic per batch.

## Reproduction

The Figure 12 scripts use the batch-64 TP2 pack and the
[crossbar model](../../supernode_sim/plugins/crossbar.py).

Run from the repository root after the setup in the main README:

```bash
bash ae/run_full.sh tp3
```

See [reproduction](../../docs/REPRODUCING.md),
[expected results](../../docs/EXPECTED_RESULTS.md), and
[source map](../../docs/repository-map.md) for dependencies and outputs.
Optional exploratory helpers retain historical input defaults; the `ae/`
workflow supplies explicit paths for the supported conference experiment.
