# Sparse-attention mapping (TP1)

The `tp1_core/` package loads measured profiles, constructs placements and
routes, and evaluates attention using ASTRA-Sim and Ramulator2. Direct batches
16/32/64 feed the hybrid `128+CP2` analytical derivation.

Run from the repository root after the setup in the main README:

```bash
bash ae/run_full.sh tp1
```

See [reproduction](../../docs/REPRODUCING.md),
[expected results](../../docs/EXPECTED_RESULTS.md), and
[source map](../../docs/repository-map.md) for dependencies and outputs.
Optional exploratory helpers retain historical input defaults; the `ae/`
workflow supplies explicit paths for the supported conference experiment.

## Prefetch sensitivity

Run `bash ae/run_full.sh tp1-full-moe` to rebuild TP1 with the
[modeled MoE layer as the prefetch window](experiments/prefetch_window/#full-moe-layer).

For DeepSeek-V3.2 at 8K, B32, the [lead-time sweep](experiments/prefetch_window/)
shortens the original 227.07 µs window to one modeled MoE layer (58.78 µs).
The estimated Figure 9(a) speedups still round to 8.90× over vLLM+DGX
and 2.03× over vLLM+LS. We test [HBM and mesh contention](experiments/prefetch_contention/)
separately on one die.
