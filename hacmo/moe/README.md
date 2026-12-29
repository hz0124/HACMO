# Expert mapping (TP2)

`tp2_core/` owns mapping input construction, the static solver, causal runtime
scheduling, and dispatch/combine traffic. `scripts/run_camera_ready_tp2.py`
executes the frozen per-cell protocol in `configs/camera_ready_tp2_manifest.json`.
It emits separate batch-64 and batch-32 packs for TP3 and Overall.

Run from the repository root after the setup in the main README:

```bash
bash ae/run_full.sh tp2
```

See [reproduction](../../docs/REPRODUCING.md),
[expected results](../../docs/EXPECTED_RESULTS.md), and
[source map](../../docs/repository-map.md) for dependencies and outputs.
Optional exploratory helpers retain historical input defaults; the `ae/`
workflow supplies explicit paths for the supported conference experiment.

## Offline mapping sensitivity

We use 96 requests per trace source and solve one placement per topology
for all four batch sizes (seed 17). The table shows mean / maximum latency
reductions across the [eight configurations](experiments/mapping_budget.csv).

| Comparison | [Conference](../../docs/adr/0001-tp2-per-cell-mapping-provenance.md) | Fixed budget |
| --- | ---: | ---: |
| Fig. 11 · Static+Dynamic vs. vLLM | 33.39% / 44.86% | 34.48% / 44.87% |
| Fig. 12 · Full vs. Rail+Naive | 41.07% / 49.33% | 41.18% / 49.33% |
| Fig. 12 · Full vs. Rail+Mapping | 11.08% / 19.00% | 10.11% / 16.46% |

Figure 9(a) peak throughput ratios remain 8.90× over vLLM+DGX and 2.03×
over vLLM+LS. In Figure 9(d), the largest throughput drop is 6.56% at 16w B16.

```bash
python -m hacmo.moe.experiments.mapping_budget
```

After full setup, this optional run writes to `ae/work/moe_mapping_budget/`.
It reuses the archived TP1 profile and Qwen/Llama support packs.
