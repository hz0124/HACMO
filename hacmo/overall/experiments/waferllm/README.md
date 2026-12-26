# Single-die WaferLLM decode experiment

This optional experiment compares two mappings for DeepSeek-V3.2 decode on
the same 68 × 68 processing-element (PE) mesh. W4 uses bidirectional
nearest-neighbor reductions and a fixed FFN layout. W5 uses two-stage
reductions and alternates the FFN projection axes. We adapt the decode
algorithms in [WaferLLM, §§4.2–4.3 and 6.2](https://www.usenix.org/system/files/osdi25-he.pdf)
and the [pinned Decode implementation](https://github.com/chrono-foundry/WaferLLM/tree/2becc49ec540e451347312c3ecc6cd2eb187eee9/Decode)
to sparse selected-KV attention and routed experts. These are modeled
times on HACMO's platform. The experiment does not execute Cerebras code.

## Reproduce

Run from the repository root in the [artifact environment](../../../../README.md).
Build the simulators, install the fixed Zenodo archive with `ae/setup_data.sh`
and fetch the pinned MoE traces under their original access terms. The
following subset of TP2 prepares the input if `bash ae/run_full.sh tp2`
has not already done so.

```bash
python hacmo/moe/scripts/run_camera_ready_tp2.py \
  --trace-root ae/data/moe/cognitivecomputations/DeepSeek-R1-AWQ/mmlu \
  --work-root ae/work/tp2 \
  --topologies hacmo/moe/configs/network/hierarchical_16w_4x4_mesh_rail_500.yaml \
  --batch-sizes 32 --stages mapping prepare
```

Use fresh output directories. Each context runs Ramulator for eight ports
and three congestion-aware ASTRA-Sim jobs. The default runs one ASTRA job
at a time. Each job can exceed 10 GiB of RAM. Use `--jobs 6` on a large host
or add `--contexts 8k` to both commands for a shorter replay.

```bash
export LD_LIBRARY_PATH="$PWD/build/third_party/ramulator2-src:$PWD/ae-env/lib:${LD_LIBRARY_PATH:-}"
ulimit -n 8192
python -m hacmo.overall.experiments.waferllm.replay \
  --output ae/work/waferllm/attention
python -m hacmo.overall.experiments.waferllm \
  --attention ae/work/waferllm/attention --output ae/work/waferllm/results
```

The second command verifies the SHA-256 of the B32 `step_inputs.json` against
the [TP2 manifest](../../../moe/configs/camera_ready_tp2_manifest.json).
Use `--step-inputs FILE` for a different location. The default Rail timing
comes from the [published TP2 table](../../../../ae/expected-results/tp2/paper_figure_summary.csv).
To regenerate it, run the full TP2 stage and pass
`--tp2-summary ae/work/tp2/camera_ready_pack/paper_figures/paper_figure_summary.csv`.
The short preparation step alone does not regenerate Rail timing.

## Timing and scope

- **Attention.** The TP1 B identity control uses held-out profiles, layers
  0/30/60 and decode steps 0/1. We check its traffic and mean time against
  the archive. W4 and W5 retain the same HBM port timestamps and replace
  the fused compute nodes. The 32 requests occupy 17 × 8 or 17 × 9 tiles.
  Rows split the sequence, columns split 512 latent and 64 RoPE coordinates.
  Four panels of 32 heads perform QK, global softmax reductions, probability
  broadcast and SV. SV pads 64 zero coordinates to preserve TP1 work.
  The time per layer is the last PE finish across six linked windows,
  less six preceding phases, divided by six.
- **MoE.** We use TP2's DeepSeek-R1-AWQ MMLU routing proxy, layer 23,
  seed 17, steps 112–127. The TP2 router assigns expert e to die e and
  verifies the resulting 256 loads against each step. For each active expert
  the 7168 × 2048 gate, up and down projections share resident 8-bit weights.
  The PE schedule uses FP16 activations, FP32 reductions and microbatches of
  at most 64 tokens. W5 reduces first inside eight groups and then across
  their roots. Its down projection consumes the intermediate on the other
  axis, avoiding W4's diagonal transfer. Each die takes the maximum of the
  mapped schedule and the original TP2 memory time. We average the slowest
  die per step. FFN links use an analytical schedule, with a per-line fence
  between stages and no pipeline across microbatches.
- **Composition.** The existing Overall runner charges 61 attention layers
  and 58 routed FFNs, each FFN with a single 51.234687 µs Rail dispatch and
  combine term. Each die serves 32 independent requests, 8192 globally.
  Both mappings omit inter-die attention collectives. A sensitivity case
  restores the old common TP16 term. Attention and MoE use separate samples
  and retain their respective 2250 and 1979 TFLOP/s settings.
- **Limits.** This comparison covers the selected-KV and routed-expert
  components. It excludes Q/K/V/O projections, the indexer, the three
  dense FFNs and the shared expert. Local exp, division and SwiGLU preserve
  dependencies without extra timing charges. FFN memory uses the original
  roofline without PE-level HBM injection. The vector rate is one eighth of
  peak, reduction SRAM bandwidth is 512 B/ns, and the default link uses
  256 GiB/s and 2 ns per hop. Each 128 B packet and each reduction fragment
  are modeled separately.

## Reading the results

`archive.csv` selects the original vLLM+LS and WaferLLM proxy rows unchanged.
The archived 8K model comparison reports 9.760040 and 9.708149 ms per token.
Its context sweep reports 9.760040 and 9.337558 ms at 8K, then 10.498043 and
10.075561 ms at 16K. The two branches charge different attention collectives.
Use only the paired W4 and W5 rows of `mapped.csv` to assess the mapping.

| Context, B32 | W4 attention (µs/layer) | W5 attention (µs/layer) | W4 TPOT (ms) | W5 TPOT (ms) | W5 throughput vs W4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K | 66.026 | 65.835 | 11.875 | 12.313 | −3.56% |
| 16K | 80.715 | 80.494 | 12.771 | 13.208 | −3.30% |

At 8K, W5 saves 0.012 ms over 61 attention layers. The routed FFN takes
91.825 µs per layer versus 84.071 µs for W4, adding 0.450 ms across 58
layers. The FFN schedule therefore determines the ordering. At a 2 KiB
FFN reduction fragment, W5 has 4.95% higher throughput at 8K. The default
uses 128 B. See `sensitivity.csv` for both outcomes and the controls.

The [conference path](../../scripts/run_overall_rebuttal.py) uses analytical
collectives and rescales the vLLM expert compute term by 1979/2250.
It does not replay the PE-level operator schedule above. Moving from
an archived row to W5 changes both the timing model and the collective
scope. That difference cannot be attributed to the mapping alone.

`attention.csv` records the three replay times, traffic totals and trace
digests per context. The raw timing logs and per-window traffic ledgers
remain in the attention directory. `routing.csv`, `ffn_ranks.csv`,
`ffn_steps.csv` and `ffn_tiles.csv` expose traffic, loads, critical dies and
tile schedules. `sources.json` records input hashes. The following tests
cover layout, global softmax, dense FFN equivalence, packet clocks, uniform
routing, input validation and the single Rail charge without external data.

```bash
python -m pytest -q hacmo/overall/tests/test_waferllm.py
```
