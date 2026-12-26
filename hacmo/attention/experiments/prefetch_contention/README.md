# Prefetch with shared HBM and mesh traffic

The [lead-time sweep](../prefetch_window/) varies when KV demand can
start. Here we also let expert reads and writes compete with the KV
requests. The unit of comparison is one MoE interval followed by the
next sparse attention core on a selected die, in µs. The model excludes
projections, the indexer and the rest of the decoder.

## Results

DeepSeek-V3.2, 8K, 32 requests per die, 68 × 68 cores. Each policy uses
the same 96 combinations of six attention windows and sixteen routing
steps. Reported times are arithmetic means.

| Policy | MoE | Exposed attention | Sum | Including drain | Useful prefetches ready | Time saved vs S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S, no prefetch | 83.543 | 44.100 | 127.643 | 127.643 | — | — |
| O_comm | 83.352 | 39.211 | 122.563 | 123.707 | 39.27% | 3.98% |
| O_opportunistic | 83.609 | 29.287 | 112.896 | 112.896 | 92.92% | 11.55% |

Both policies improve on S in all 96 paired scenarios. Allowing prefetch
during expert execution costs 0.257 µs in the MoE phase relative to
O_comm and saves 9.925 µs in exposed attention. A sufficiently long MoE
phase alone does not guarantee that useful KV data reaches SRAM on time.

The sum ends at the last useful attention computation. The drain column
also includes outstanding cache fills and unused predictions. Readiness
counts predictions consumed by this window that reached their target
SRAM by the end of combine, pooled over all pairs. Each sample starts
independently with its TP1 placement. These combinations are a sensitivity
study with reused traces, not 96 independent hardware measurements.

## Reproduce

From the repository root, follow the [paper setup](../../../../README.md#reproduce-the-paper)
and complete TP1, TP2 and TP3. The default paths use the intermediate
artifacts under `ae/work`. A full paper run already produces these files.

```bash
experiment=hacmo/attention/experiments/prefetch_contention
JOBS=4 bash "$experiment/build.sh"
python -m hacmo.attention.experiments.prefetch_contention.run --jobs 4
python -m pytest -q hacmo/attention/tests/test_prefetch_contention.py
```

The Linux build applies [a write completion callback](write-completion.patch)
to a private copy of the bundled Ramulator2 under
`ae/work/prefetch_contention`. It records the executable in `engine.txt`.
The replay uses one process per sample and writes `results/inputs.json`,
the converted traces, raw counters, `samples.csv` and `summary.csv`.
Use a new `--output` directory for a repeat. The runner rejects missing
pairs and checks HBM bytes, mesh deliveries, phase bounds and completion
order. Use `--help` to specify alternate input locations.

## What the replay models

- **TP1** supplies block addresses, consumers and predictions for layers
  0, 30 and 60 at decode steps 0 and 1. S and O have identical logical
  requests. Both O policies issue the same planned transfers. Each 656 B
  KV block occupies six aligned 128 B lines.
- **TP2** supplies the B32 seed-17 routing trace and dynamic placement
  for the 16-wafer topology. We rebuild all 256 rank loads for steps
  112–127 from the DeepSeek-R1-AWQ routing proxy. Die 68 hosts a single
  routed expert throughout this interval. We replay its local traffic in
  detail. Other ranks contribute to the global compute floor. This sampling
  does not establish which die finishes last under contention.
- **TP3** supplies dispatch and combine floors of 11.322776 and 12.564138 µs.
  The per-step maximum TP2 expert roofline averages 34.896678 µs. Each
  phase waits for both its floor and its local dependencies. The 58.783592 µs
  nominal interval is counted once. The explicit memory and mesh schedule
  can extend it, even in S.
- **Expert traffic** uses synthetic addresses, endpoints and packet arrival
  times because the routing traces record counts. One shared expert starts
  with dispatch and one routed expert starts after dispatch. Both use a
  single 1979 TFLOP/s compute resource, eight FFN tiles and two-tile weight
  lookahead. Each expert streams 44,040,192 B of weights. Per invocation
  the activation budget covers 14,336 B each for input and output plus
  a 7,168 B intermediate written and read back. The sparse attention
  compute proxy retains the TP1 rate of 2250 TFLOP/s.
- **Contention** uses eight 16-channel HBM ports and a packet-level XY mesh
  with 256 GB/s per direction and 2 ns per hop. The mesh is implemented in
  [replay.cpp](replay.cpp). The [HBM preset](hbm.yaml) retains the TP1 clock
  and burst timing. Its sequential read ceiling is about 2.4 TB/s under
  this transaction model, below the nominal 4.8 TB/s roofline. The callback
  waits for write latency, burst and recovery. The timing is simulated.
- **Admission** gives priority to foreground work. O_comm admits speculative
  traffic during dispatch and combine. O_opportunistic also uses spare
  service during expert execution. Accepted transactions finish even when
  admission closes. At attention release, actual IDs promote outstanding
  useful predictions. Late work remains on the critical path.
