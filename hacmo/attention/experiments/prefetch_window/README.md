# Figure 10 prefetch lead time

How much of the reduction in core attention time depends on how early
prefetch starts? This optional CPU experiment replays the six sampled TP1
windows under four lead times. It leaves the paper workflow, mappings,
prefetch decisions and reference tables unchanged.

## Run

Use the Linux environment, simulators and data archive described in the
[reproduction guide](../../../../docs/REPRODUCING.md). The default TP3 table
is already in the checkout. This experiment needs no additional MoE traces.
Run from the repository root.

```bash
export LD_LIBRARY_PATH="$PWD/build/third_party/ramulator2-src:$PWD/ae-env/lib:${LD_LIBRARY_PATH:-}"
ulimit -Sn 8192
bash ae/run_full.sh tp1   # skip if ae/work/tp1/source is already complete
module=hacmo.attention.experiments.prefetch_window
python -m "$module.run" --plan --out ae/work/prefetch_window
python -m "$module.run" --out ae/work/prefetch_window
```

This runs 48 O simulations across 8K and 16K, 20×20 and 68×68 arrays,
and per-die batch sizes 16, 32 and 64. By default, B, C and S stay at the
latencies in the input TP1 source pack. For a paired comparison, replay all
four methods at each lead time. To check the paper's peak cell and run
small software tests independently, use

```bash
python -m "$module.run" --paired --cell 8k,20,64 --out ae/work/prefetch_window_peak
python -m pytest -q hacmo/attention/tests/test_prefetch_window.py
```

Omit `--cell` for the entire grid. `--paired` then runs 192 simulations.
Use a fresh `--out` each time. `--jobs` defaults to one concurrent simulation.
Each runs multiple Ramulator2 ports in parallel and writes temporary traces.
Check memory and disk use before increasing it. `--plan` checks inputs and
lists the schedule without running either simulator.

## What changes

| Batch per die | Frozen (µs) | Full (µs) | Communication (µs) | Zero (µs) |
| --- | ---: | ---: | ---: | ---: |
| 16 | 114.089315 | 40.116919 | 19.061208 | 0 |
| 32 | 227.073091 | 58.783592 | 23.886914 | 0 |
| 64 | 452.735345 | 108.976208 | 41.939536 | 0 |

- **Frozen** uses `ours_dynamic.total_us` in
  `ae/data/tp1/tp2_serving_epoch_astra_comm_only_summary.csv`, following TP1.
  The file name includes `comm_only`, but TP1 reads the total column.
- **Full** and **communication** borrow `total_us` and `communication_us` from
  `full_tp2` in `ae/expected-results/tp3/tp3_metrics.csv`. Override this with
  `--tp3 ae/work/tp3/final/tp3_metrics.csv` after regenerating TP3. Both input
  tables use topology `16w_4x4_rail_500`. Matching is by batch per die.
  The same duration applies to both contexts and both array sizes.
- **Zero** starts demand and speculative reads together. Prefetch remains
  enabled. S is the control that disables it while keeping O's mapping.

Each replay uses the canonical accesses and prefetch transfers from
`--source ae/work/tp1/source` for layers 0, 30 and 60 at decode steps 0 and 1.
Archived summary tables alone lack these traces. The runner checks profile
digests under `--data ae/data/tp1`, held-out token order, mapping and hardware
fingerprints, memory traffic and mesh traffic. It issues prefetch requests at
time zero and demand reads after the chosen lead. Ramulator2 HBM completions
feed the TP1 ASTRA-Sim mesh. Mean exposed time is the sequence wall time less
six lead intervals, divided by six.

The communication window collapses dispatch and combine into a single
contiguous interval. These borrowed durations inject no competing MoE traffic
into HBM or the mesh. They test sensitivity to available time and cannot
establish that all of this time is usable or that MoE latency stays unchanged.

## Reading the results

`summary.csv` gives per-cell means in µs. B disables persistent caching, C
uses uniform caching, S uses the offline mapping and O adds prefetch.
The reduction against C is `100 × (1 − O/C)`. Against S it is
`100 × (1 − O/S)`, which isolates the incremental benefit of prefetch.
Negative values indicate slowdowns. `aggregate.csv` weights cells equally
and averages `C/O` separately. The 12 directly simulated cells exclude the
four analytical `128+CP2` points in the paper's 16-cell aggregate.

`inputs.json` records input and executable digests. Per-run logs and results
allow inspection of the individual simulations. `windows.csv` counts
speculative requests finishing HBM service after the lead and reports the
last HBM completion in each O window. These times exclude subsequent mesh
delivery. The summary requires complete results and checks the frozen
replays against their source times within 5%. The same tolerance applies to
source times against the release tables.

### Full grid with fixed controls

The first two columns average per-cell time reductions over the 12 direct
simulations for each lead. The last column includes the four analytical
CP2 points to match the Figure 10 aggregation. The controls in this table
stay at their conference times.

| Lead | O vs C, 12 cells | O vs S, 12 cells | O vs C, 16 cells including CP2 |
| --- | ---: | ---: | ---: |
| Frozen | 55.23% | 44.85% | 53.86% |
| Full | 52.88% | 42.16% | 51.20% |
| Communication | 29.84% | 13.42% | 26.81% |
| Zero | −27.27% | −58.84% | −26.55% |

With only the communication interval, O is slower than S in both 20×20 B64 cells.
With zero lead it is slower in every directly simulated cell.

To reproduce the last column from the completed grid, run

```bash
python -m hacmo.attention.experiments.prefetch_window.report --out ae/work/prefetch_window --cp2
```

The report writes the four projections per lead to `cp2_projection.csv`
and the combined means to `hybrid_aggregate.csv`. Each projection adds
the same analytical 15.0994944 µs cost to each B64 method and retains
its lead. For actual contention during the lead, see the separate
[shared HBM and mesh replay](../prefetch_contention/).

### Paired controls

We also reran B, C, S and O at every lead time for all 12 direct cells
(192 simulations). The 48 O times matched the fixed-control runs. With
CP2 included, the mean reduction against the rerun C was 53.86% for the
frozen lead, 51.20% for full, 26.81% for communication and −26.37% for
zero. With the communication lead, O was slower than the rerun S on
20×20 at B64 by 4.70% at 8K and 2.01% at 16K.

```bash
python -m hacmo.attention.experiments.prefetch_window.run --paired --out ae/work/prefetch_paired
python -m hacmo.attention.experiments.prefetch_window.report --out ae/work/prefetch_paired --cp2
```

Three examples from the paired grid are shown below. The first four
columns report exposed time reductions against C. The last compares
O with S.

| Context, array, batch | Frozen | Full | Communication | Zero | Communication vs S |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K, 68×68, 32 | 59.29% | 59.29% | 35.84% | −27.45% | 13.88% |
| 8K, 20×20, 64 | 63.53% | 63.52% | 27.51% | −25.61% | −4.70% |
| 16K, 68×68, 64 | 49.60% | 42.06% | 13.86% | −26.62% | 4.60% |

At the 8K, 20×20, batch-64 peak, O still improves on C with only the
communication interval, but costs 4.70% more than S. With zero lead, O takes
longer than C in all three cells. Fixed controls and paired controls can give
different percentages because rerunning B, C and S shifts their demand
release times and can change their measured exposed latencies.

### Figure 9(a) estimate at DeepSeek 8K, B32

After the TP1 setup above, run just the 68×68 cell or reuse the paired
grid by pointing the second command at its output directory.

```bash
python -m hacmo.attention.experiments.prefetch_window.run --paired --cell 8k,68,32 --out ae/work/prefetch_b32
python -m hacmo.attention.experiments.prefetch_window.report --out ae/work/prefetch_b32 --figure9a
```

| Lead | O (µs/layer) | HACMO (ms/token) | vs vLLM+DGX | vs vLLM+LS |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 20.990 | 4.818405 | 8.9011× | 2.0256× |
| Full MoE layer | 20.991 | 4.818465 | 8.9010× | 2.0256× |
| Communication | 33.084 | 5.556136 | 7.7192× | 1.7566× |
| Zero | 65.736 | 7.547921 | 5.6822× | 1.2933× |

At this point the last prefetch HBM completion across the six full-lead
windows was at 38.24 µs, within the 58.78 µs MoE layer. Both speedups
match the frozen estimates to two decimal places. The paired grid above
shows how the effect varies with batch, context and array size.

`figure9a_estimate.csv` uses paired `summary.csv` exposures and the archived
TP1 and Overall tables. For vLLM+LS (B) and HACMO (O), it adds
`61 × (replayed − archived exposure in µs) / 1000` to the respective
archived time per token in ms. DGX, MoE and collective costs stay fixed.
This estimates the effect of lead time alone. The [contention experiment](../prefetch_contention/)
reports a separate single-die MoE and attention interval.
