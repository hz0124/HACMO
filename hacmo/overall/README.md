# Overall performance

`scripts/run_overall_rebuttal.py` aggregates method outputs and support
curves. The required workflow regenerates DeepSeek while consuming archived
Qwen/Llama support packs. TP1, TP2 and TP3 must finish first.

Run from the repository root after the setup in the main README:

```bash
bash ae/run_full.sh overall
```

See [reproduction](../../docs/REPRODUCING.md),
[expected results](../../docs/EXPECTED_RESULTS.md), and
[source map](../../docs/repository-map.md) for dependencies and outputs.
Optional exploratory helpers retain historical input defaults; the `ae/`
workflow supplies explicit paths for the supported conference experiment.

## Figure 9 baselines

For DeepSeek-V3.2 at 8K and B32, Figure 9(a) estimates throughput from
the combined latency of core attention over selected KV entries,
attention collectives, and routed MoE computation and communication.

- **GPU network.** The conference model uses an equivalent switch. With
  [separate network domains and TP16](experiments/gpu_network/), simulated
  throughput falls by 0.91% on DGX-Lite and 49.37% on NVL72-Lite at this
  point. The NVL72 result depends on the assumed 50 GB/s external link.
- **WaferLLM.** The conference implementation approximates the core mapping
  described in Section VIII with a compute adjustment and a collective
  estimate. The [PE-level study](experiments/waferllm/) compares two
  schedules under common assumptions. Their ordering depends on reduction
  fragment size. Both omit the inter-die attention collective used in Figure 9.

## Figure 9(e)

Figure 9(e) uses the **16K attention profile** at 32 requests per worker
for all six methods. WaferLLM uses a two-tree reduction in this panel.
To use the deployment collective from Figure 9(c) instead, run
`ae/build_paper_results.py` with `--extra-breakdown-context 16384`.
