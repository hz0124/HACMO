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

Run `bash ae/run_full.sh tp1-full-moe` to use [one modeled MoE layer](experiments/prefetch_window/#full-moe-layer)
per batch as the prefetch window, assuming the entire interval is available.
The default `tp1` run keeps the [original trace durations](experiments/prefetch_window/#prefetch-windows).

With the full-layer window, the [Figure 10 mean latency reduction](experiments/prefetch_window/#paired-controls)
against uniform caching changes from 53.86% to 51.20%. At DeepSeek 8K, B32,
the [Figure 9(a) estimates](experiments/prefetch_window/#figure-9a-estimate-at-deepseek-8k-b32)
still round to 8.90× over vLLM+DGX and 2.03× over vLLM+LS.
The sweep also tests a communication-only window. A [separate replay](experiments/prefetch_contention/)
models shared HBM and mesh bandwidth on one die.
