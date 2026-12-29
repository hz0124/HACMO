# Reusing expert placements across batch sizes

We solve one offline expert placement for each topology (4w and 16w) using
the first 96 requests from each trace source. We reuse each placement at
batch sizes 16, 32, 64 and 128 per die (seed 17).

Relative to the [conference settings](../../../docs/adr/0001-tp2-per-cell-mapping-provenance.md),
the request cap drops from 256 to 96 at 4w B16/B64/B128 and 16w B16/B128.
At those two 16w points, the solver also switches from the 4w to the 16w topology.

## Results

The table shows mean / maximum latency reductions across the
[eight configurations](mapping_budget.csv).

| Comparison | Conference | Fixed budget |
| --- | ---: | ---: |
| Fig. 11 · Static+Dynamic vs. vLLM | 33.39% / 44.86% | 34.48% / 44.87% |
| Fig. 12 · Full vs. Rail+Naive | 41.07% / 49.33% | 41.18% / 49.33% |
| Fig. 12 · Full vs. Rail+Mapping | 11.08% / 19.00% | 10.11% / 16.46% |

In Figure 9(a), peak throughput ratios remain 8.90× over vLLM+DGX and
2.03× over vLLM+LS. In the DeepSeek 8K sweep (Figure 9(d)), the largest
drop in HACMO throughput is 6.56% at 16w B16 relative to the paired control.

## Run

After [setting up the simulators and data](../../../docs/REPRODUCING.md#1-prepare-the-environment-and-data),
run from the repository root.

```bash
python -m hacmo.moe.experiments.mapping_budget
```

The experiment reuses the archived TP1 profile and Qwen/Llama support
packs and writes results to `ae/work/moe_mapping_budget/`.
