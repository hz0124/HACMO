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

## Follow-up comparisons

The [WaferLLM experiment](experiments/waferllm/) compares two PE schedules
under the same placement and timing assumptions. The conference baseline
uses a matrix roofline adjustment and a collective estimate. The
[GPU network experiment](experiments/gpu_network/) replaces the equivalent
switch with local and inter-domain paths and varies TP16 separately.
Each experiment reports its own controls and writes a separate set of tables.

## Figure 9(e)

The conference breakdown uses the **16K attention profile** at 32 requests
per worker. The archived `context_len=32768` records the requested length.
The TP1 lookup selected `context=16k` in `attn_source` for all six methods.
For 32K latency, use the 32K `context_tps` rows from Figure 9(c).

To compare panels at exactly the same operating point, add
`--extra-breakdown-context 16384` to `ae/build_paper_results.py`. This writes
`figure9_overall_breakdown_16384.{png,pdf}` alongside the conference plot
using the six 16K rows from panel (c) for panel (e). In the reference table,
only WaferLLM differs between the two breakdowns. Its context sweep uses the
deployment collective, while the conference breakdown uses the two-tree
estimate.
