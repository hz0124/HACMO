# Change log

## Unreleased

- Add an optional [TP1 run](../hacmo/attention/experiments/prefetch_window/#full-moe-layer) using the modeled MoE layer duration and summarize its effect on Figures 9(a) and 10.
- Compare [Algorithm 2](../hacmo/interconnect/experiments/online/) with fixed ports and four online policies in ASTRA-Sim, including a traffic-input sweep from Figure 12 windows to per-batch traces.
- Add a [fixed-budget MoE sensitivity experiment](../hacmo/moe/experiments/mapping_budget.md) with one placement per topology.
- Align Figure 9(e) context labels with the 16K profile without changing performance values.
- Remove the Rail latency cap from TP3 calibration. Four random-slice
  diagnostics change. Figure 12 is unchanged.

- Document prefetch sensitivity to lead time and resource contention. Add
  an optional Figure 9(a) estimate for DeepSeek 8K, B32 from the paired sweep.

- Link the Figure 9 baseline assumptions and Figure 10 prefetch timings
  from the reproduction table. Summarize the controls in each module.

- Add optional DeepSeek decode experiments for per-die WaferLLM mapping,
  DGX and NVL72 network domains, and prefetch overlap. The overlap study
  separates a lead-time sweep from a joint replay of expert and KV traffic.
  Keep the conference entry points, simulators and reference tables intact.

- Identify the 16K attention profile in Figure 9(e) and provide an optional
  breakdown from the context sweep. Clarify that the 2.03× throughput gain
  includes both mapping and interconnect changes.
- Clarify how the Figure 12 crossbar policies differ from Algorithm 2 and
  which baselines the reported MoE latency reductions use.
- Align the TP3 metadata and expected results with the Figure 12 policy names.

## Conference source preparation — 2026-10-28

- Establish camera-ready-v1 as the source baseline using Zenodo API file
  checksums and the archived SHA256 manifest.
- Rename the three method directories to attention, moe, and interconnect;
  update imports and path references while preserving numerical code.
- Preserve reference tables and their checksums exactly.
- Replace development-workspace documentation with public installation,
  architecture, data, version correspondence, and reproduction instructions.
- Correct old request counts, environment instructions, and Overall provenance.
- Add editable-install metadata, one simulator build entry, and short CI checks.
- Make full preflight reject a missing ASTRA binary and raise the documented
  file-descriptor limit for quick checks.
- Permit ASTRA trace-generation-only runs without a built executable; actual
  simulation still requires it. The existing dry-run test covers this fix.
- Regenerate C++ Chakra bindings using the installed system Protobuf compiler
  on source builds, avoiding dependence on the packaging host's compiler ABI.
- Expand Ramulator2's yaml-cpp, spdlog, and argparse dependencies from the
  verified conference runtime archive and build them without network fetches.
- Recover four omitted CMake helpers from the original upstream version
  commits, after matching all existing dependency files byte-for-byte.

The Zenodo records and original archives remain unchanged.
