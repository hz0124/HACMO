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

## Prefetch overlap

Figure 10 uses a batch-dependent lead time from an earlier MoE trace
(227.07 µs at B32). Using the final MoE layer duration (58.78 µs) leaves
the [estimated Figure 9(a) speedups](experiments/prefetch_window/#figure-9a-estimate-at-deepseek-8k-b32)
at 8.90× over vLLM+DGX and 2.03× over vLLM+LS to two decimals for DeepSeek
8K, B32. Across the [paired sweep](experiments/prefetch_window/),
the mean exposed attention time reduction over uniform caching is 53.86%
with the original lead, 51.20% with the final MoE layer duration and 26.81%
with dispatch and combine alone. The sweep excludes competing MoE traffic.
A [shared-resource replay](experiments/prefetch_contention/) evaluates
expert and KV traffic together on one die at 8K, B32.
