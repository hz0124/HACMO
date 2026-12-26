# GPU network sensitivity for Figure 9

This optional simulation varies the GPU fabric for DeepSeek-V3.2 decode.
Both platforms keep 256 H200-equivalent workers, identical expert placements
and routing, and the conference compute terms. NVL72 uses 64 active GPUs
per domain for equal worker counts. Neither system was measured end to end.

## Run from the repository root

Install the [Linux source-build prerequisites](../../../../README.md).
If `bash ae/run_full.sh tp2` has completed, skip the next block.
Otherwise accept the pinned trace source's
access terms, set `HF_TOKEN` and prepare only the B32 inputs.

```bash
python ae/download_moe_traces.py --profile camera-ready-v1 --output ae/data/moe
work=ae/work/gpu_network
python hacmo/moe/scripts/run_camera_ready_tp2.py \
  --trace-root ae/data/moe/cognitivecomputations/DeepSeek-R1-AWQ/mmlu \
  --work-root "$work/tp2" --batch-sizes 32 --stages mapping prepare \
  --topologies hacmo/moe/configs/network/hierarchical_16w_4x4_mesh_rail_500.yaml
case_name=high_drift_uniform_pool_law_math_elem_human_aging
runtime="$work/tp2/runs/16w_4x4_rail_500/bpd32/$case_name/16w_4x4_rail_500/mapping_inputs/runtime"
```

```bash
experiment=hacmo/overall/experiments/gpu_network
python -m pytest -q hacmo/overall/tests/test_gpu_network.py
JOBS=4 bash "$experiment/build.sh"
ulimit -n 8192
runtime=${runtime:-ae/work/tp2/camera_ready_pack_overall/16w_4x4_rail_500/mapping_inputs/runtime}
python "$experiment/run.py" --runtime "$runtime" --jobs 2
```

The build [patches](fabric.patch) a private ASTRA-Sim copy under
`ae/work/gpu_network/build` and tests routing, contention, duplex transfers
and B32 TP16 rounds. The event index preserves FIFO callback order.
Use `--batches 32` to limit the sweep or `--out` for a fresh run.
`ae/work/gpu_network/results` contains rank times (`cycles.csv`), volumes
and trace hashes (`network.csv`), rounds (`tp16.csv`) and panel comparisons
(`overall.csv`).

## What changes

| Variant | MoE network | Attention AllReduce |
| --- | --- | --- |
| paper | [Conference Switch](../../configs/network), nominal 50 / 180 | Conference TP16 |
| flat_si | Single switch, decimal 50 / 180 GB/s | Conference TP16 |
| domains_moe | [DGX 32×8](dgx_lite.yaml) / [NVL72 4×64](nvl72_lite.yaml) | Conference TP16 |
| domains_both | Same domains | Eight synchronized TP16 rounds |

The conference Switch uses store-and-forward, converts each nominal unit
to 2³⁰ B/s and charges 3500 / 1200 ns per hop. The flat control uses
cut-through with those delays end to end. The domain model uses two local
hops at 600 ns and 450 GB/s per GPU, or four hops via gateways and a
nonblocking spine at 875 ns and 50 GB/s per GPU. All rates are one-way.
Each GPU has one NIC. Each gateway pools 8 or 64 such lanes per
direction to the spine. Flows queue in header-arrival order for the first
free lane on each edge. Concurrent arrivals to the same GPU still share
its single receive link. Local and remote ports can overlap.

Rates, delays and gateway provisioning are shared modeling assumptions
without per-platform fabric calibration. The model
omits PCIe limits, oversubscription, backpressure and packet interleaving.
Compare `flat_si` with `domains_moe` to isolate the change in routes and
capacities under the same timing rules.

The [conference TP16 formula](../../scripts/run_overall_rebuttal.py) uses
four startup terms and 50 / 1800 GB/s. The domain model uses contiguous
groups, XOR masks 1, 2, 4, 8, 8, 4, 2, 1 and one path startup per round.
Both send 860,160 bytes per rank at B32. The C++ check rounds each stage
up to integer ns. The overall calculation uses unrounded analytical times.

## Workload and accounting

The [TP2 manifest](../../../moe/configs/camera_ready_tp2_manifest.json)
pins both window files. DeepSeek-R1-AWQ layer 23 supplies the top-8
routing proxy for steps 113–128 in two eight-step windows. Expert *i* runs
on rank *i*. Local tokens still incur compute. B16 and B64 rescale the same
B32 counts by 0.5 and 2 as in Overall. Contexts reuse the routing replay.

Each trace contains dispatch and reverse combine with one and two bytes
per hidden element respectively. Subtract the matching empty step-wall
control from peak rank communication time, then divide by 16. Add the
[expert roofline](../../../../supernode_sim/tracegen/moe.py) separately.
TPOT sums 58 MoE and 61 Attention layers. Throughput is global batch
divided by TPOT in seconds. The retained HACMO column uses the matching
conference row and is held fixed.

For 8K and 16K, use the [fixed-top-2048 H200 measurement](../../../../ae/expected-results/tp1/source/tp1_gpu_measured_baseline.csv)
taken at 32K. At 32K and 64K in the context sweep, preserve the
[archived service-curve components](../../../../ae/expected-results/overall/simulated_layers.csv)
after removing the original collective once. The breakdown row keeps its
32K key and 16K lookup. No new projection or Indexer times are added.

## Results

The 20 retained DeepSeek GPU rows match the paper replay within 0.000002 ms.
At 8K, B32, the table reports simulated TPOT in ms. The last column divides
GPU TPOT by the fixed HACMO reference of 4.818405 ms.

| Platform | paper | flat_si | domains_moe | domains_both | HACMO speedup, paper → domains_both |
| --- | ---: | ---: | ---: | ---: | ---: |
| DGX | 42.889 | 45.069 | 44.142 | 43.284 | 8.90× → 8.98× |
| NVL72 | 18.263 | 18.868 | 35.690 | 36.070 | 3.79× → 7.49× |

DGX MoE communication rises by 1.253 ms across 58 layers while TP16 saves
0.858 ms across 61 layers. DGX throughput falls 0.91%. On NVL72, 75.40%
of nonlocal bytes cross domains and use the 50 GB/s NIC. The original
single switch gave each GPU a nominal 180 GiB/s port for all traffic. NVL72 throughput falls
49.37%, so its advantage over DGX narrows from 2.35× to 1.20×. These ratios
depend on the assumed external fabric.

| Decode point | DGX ms, paper → domains_both | NVL72 ms, paper → domains_both |
| --- | ---: | ---: |
| 8K, B16 | 23.471 → 23.651 | 10.844 → 19.903 |
| 8K, B64 | 81.061 → 81.885 | 32.437 → 67.738 |
| 16K, B32 | 42.889 → 43.284 | 18.263 → 36.070 |
| 32K, B32 | 51.208 → 51.603 | 26.583 → 44.389 |
| 64K, B32 | 55.716 → 56.111 | 31.090 → 48.897 |
