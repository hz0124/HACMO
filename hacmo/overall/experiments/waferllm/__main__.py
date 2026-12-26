"""Compare a tiled control with a two-stage on-die decode schedule."""

import argparse
import csv
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from hacmo.attention.tp1_core.generate_audited_tp1_pack import _sha256 as sha256
from hacmo.moe.tp2_core.route_steps import route_activation_counts
from hacmo.moe.tp2_core.utils_topology import load_topology
from hacmo.overall.scripts import run_overall_rebuttal as overall

from . import ffn
from .attention import CAP, B, D, H, P

ROOT = Path(__file__).resolve().parents[4]
REFERENCE = ROOT / "ae/expected-results"
MANIFEST = ROOT / "hacmo/moe/configs/camera_ready_tp2_manifest.json"
TOPOLOGY = "16w_4x4_rail_500"
MODEL = overall.MODELS["deepseek_v32"]
CONTROL = overall.BASELINES["ls_vllm"]
CONTEXTS = {"8k": 8192, "16k": 16384}
VARIANTS = {"W4": "Tiled control", "W5": "WaferLLM-style mapping"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select(path, **filters):
    with path.open(encoding="utf-8", newline="") as src:
        rows = [
            row
            for row in csv.DictReader(src)
            if all(row[k] == str(v) for k, v in filters.items())
        ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected a single row in {path} for {filters}, got {len(rows)}"
        )
    return rows[0]


def default_steps():
    return (
        ROOT
        / "ae/work/tp2/runs"
        / TOPOLOGY
        / "bpd32"
        / read_json(MANIFEST)["case"]
        / TOPOLOGY
        / "sampled_inputs/seed17/bpd32/step_inputs.json"
    )


def load_steps(path):
    manifest = read_json(MANIFEST)
    expected = manifest["expected_input_hashes"][str(B)]["step_inputs"]
    if sha256(path) != expected:
        raise ValueError("Expected the camera-ready TP2 B32 step_inputs.json")
    steps = read_json(path)["steps"]
    runtime = manifest["runtime"]
    assert (
        len(steps) == runtime["decode_len"]
        and str(runtime["layer"]) == MODEL.representative_layer
    )
    return steps[-runtime["tail_steps"] :]


def route_tail(steps):
    """Apply the TP2 uniform single-copy policy to source-by-expert counts."""
    topology = load_topology(
        ROOT / "hacmo/moe/configs/network/hierarchical_16w_4x4_mesh_rail_500.yaml"
    )
    assert topology.total_dies == MODEL.num_experts == 256
    placement = {e: [e] for e in range(MODEL.num_experts)}
    wafer = [topology.die_to_wafer_local(d)[0] for d in range(topology.total_dies)]
    cache, loads, summary = {}, [], []
    for step in steps:
        routed = route_activation_counts(
            src_expert_counts=step["src_expert_counts"],
            mapping=placement,
            topo=topology,
            dispatch_bytes_per_token=MODEL.hidden,
            routing_policy="nearest",
            path_cache=cache,
        )
        counts = {str(d): n for d, n in routed["die_load"].items() if n}
        assert counts == {e: n for e, n in step["expert_counts"].items() if n}
        remote = cross = 0
        for (source, actual, expert, dest), n in routed["assignments"].items():
            assert source == actual and dest == expert
            remote += n * (source != dest)
            cross += n * (wafer[source] != wafer[dest])
        step_id = step["step_id"]
        loads.append({"step_id": step_id, "expert_counts": counts})
        summary.append(
            {
                "step_id": step_id,
                "activations": routed["input_activations"],
                "remote": remote,
                "cross_wafer": cross,
                "dispatch_bytes": remote * MODEL.hidden,
                "combine_bytes": remote * MODEL.hidden * 2,
            }
        )
    return loads, summary


def attention_results(path, context):
    """Audit the identity control against the public TP1 table before reporting."""
    source = read_json(path / "inputs.json")
    ref = select(
        REFERENCE / "tp1/source/tp1_audited_metrics.csv",
        context_group=context,
        array_rows=P,
        array_cols=P,
        method="B",
        batch_size=B,
    )
    lengths = list(map(sum, source["lengths"]))
    assert (
        source["context"] == context
        and len(lengths) == int(ref["sampled_windows"]) == 6
    )
    assert sum(lengths) == int(ref["logical_accesses"])
    pre = source["preceding_us"]
    ffn.close(pre, float(ref["preceding_phase_us_per_window"]))
    rows = {}
    for kind in ("B", *VARIANTS):
        folder = path / kind
        result = read_json(folder / "result.json")
        assert len(result["per_core"]) == P**2
        wall = max(row["astra_finish_us"] for row in result["per_core"])
        ffn.close(result["wall_us"], wall)
        ffn.close(result["exposed_us"], wall - len(lengths) * pre)
        mean_us = result["exposed_us"] / len(lengths)
        if kind == "B":
            for name in ("communication_bytes", "flow_count"):
                assert result[name] == int(ref[f"astra_{name}"])
            if not math.isclose(mean_us, float(ref["mean_exposed_us"]), abs_tol=1e-5):
                raise ValueError(
                    f"{context} TP1 B identity check failed ({mean_us} us)"
                )
        else:
            reports = read_json(folder / "mapping.json")
            assert [w["window"] for w in reports] == source["windows"]
            assert [w["n"] for w in reports] == lengths
            assert all(
                w["work"]["qk"] == w["work"]["sv"] == 2 * D * H * w["n"]
                and w["sram_upper_B"] <= CAP
                for w in reports
            )
            assert (
                sum(sum(w["flows"].values()) for w in reports) == result["flow_count"]
            )
            assert (
                sum(sum(w["bytes"].values()) for w in reports)
                == result["communication_bytes"]
            )
        rows[kind] = {
            "context": context,
            "variant": kind,
            "attention_us": mean_us,
            "flows": result["flow_count"],
            "bytes": result["communication_bytes"],
            "trace_sha256": result["trace_sha256"],
        }
    return rows


@dataclass
class MappedRunner(overall.OverallRebuttalRunner):
    """Feed the original Overall stacker complete mapped component times."""

    attention_us: float
    routed_us: float
    rail: dict
    tp16_us: float = 0.0

    def attention_components(
        self, model, baseline, batch_per_worker, context_len, phase
    ):
        # All selected-KV compute, memory and on-die messages are in one graph.
        return {
            "matrix_us": 0.0,
            "kv_mem_us": self.attention_us,
            "collective_us": self.tp16_us,
            "source": "TP1 mapped six-window replay",
        }

    def moe_components(self, model, baseline, topology_key, batch_per_worker):
        return {
            "compute_us": self.routed_us,
            "communication_us": float(self.rail["communication_us"]),
            "method": "vllm",
            "cross_wafer_ratio": self.rail["cross_wafer_ratio"],
            "source": "Mapped FFN + TP2 vLLM Rail",
        }

    def decode(self, kind, context):
        spec = replace(
            CONTROL,
            key=kind,
            label=VARIANTS[kind],
            note="Single-die mapping experiment",
        )
        row = self.simulate(
            "single_die", MODEL, spec, CONTROL.network, B, CONTEXTS[context], "decode"
        )
        expected = MODEL.layers * (
            self.attention_us + self.tp16_us
        ) + MODEL.moe_layers * (self.routed_us + float(self.rail["communication_us"]))
        ffn.close(row["tpot_ms"], round(expected / 1000, 6))
        ffn.close(row["throughput_tps"], round(8192e6 / expected, 6))
        return row


def historic(context):
    # The paper used two different paths for WaferLLM at 8k. Keep both.
    for scenario in (
        ("model_compare", "context_tps") if context == "8k" else ("context_tps",)
    ):
        for key in ("ls_vllm", "waferllm"):
            yield select(
                REFERENCE / "overall/simulated_layers.csv",
                scenario=scenario,
                model_key=MODEL.key,
                baseline_key=key,
                topology=CONTROL.network,
                batch_per_die=B,
                context_len=CONTEXTS[context],
                phase="decode",
            )


def comparison(attention, evidence, rail, context):
    """Change only the FFN schedule or the common TP16 sensitivity term."""
    cases = {
        (row["case"], row["variant"]): row["ffn_die_us"]
        for row in evidence["sensitivity"]
    }
    for case in ("tail_no_noc_us", "ideal_overlap_us", "fully_fenced_us"):
        for kind in VARIANTS:
            cases[case, kind] = evidence[kind][case]
    tp16 = overall.OverallRebuttalRunner.attention_allreduce_us(MODEL, CONTROL, B)
    for kind in VARIANTS:
        cases["restore_tp16", kind] = cases["base", kind]
    for case in dict.fromkeys(name for name, _ in cases):
        extra = tp16 if case == "restore_tp16" else 0.0
        pair = {
            kind: MappedRunner(
                attention[kind]["attention_us"], cases[case, kind], rail, extra
            ).decode(kind, context)
            for kind in VARIANTS
        }
        change = 100 * (pair["W5"]["throughput_tps"] / pair["W4"]["throughput_tps"] - 1)
        yield (
            {
                "context": context,
                "case": case,
                "extra_attention_us": extra,
                "W4_ms": pair["W4"]["tpot_ms"],
                "W5_ms": pair["W5"]["tpot_ms"],
                "W5_throughput_change_pct": change,
            },
            pair,
        )


def run(args):
    if not __debug__:
        raise ValueError("Assertions must be enabled")
    rail = select(
        args.tp2_summary,
        topology=TOPOLOGY,
        method="vllm",
        batch_per_die=B,
        global_batch=8192,
    )
    steps, routing = route_tail(load_steps(args.step_inputs))
    cross = sum(s["cross_wafer"] for s in routing)
    rail = dict(rail, cross_wafer_ratio=cross / sum(s["activations"] for s in routing))
    attention = {
        ctx: attention_results(args.attention / ctx, ctx) for ctx in args.contexts
    }
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    evidence = ffn.run(steps, out)
    for kind in VARIANTS:
        assert math.isclose(
            evidence[kind]["original_roofline_us"],
            float(rail["compute_us"]),
            abs_tol=1e-6,
        )
    rows, sweep, archive = [], [], []
    for ctx, data in attention.items():
        archive.extend(historic(ctx))
        for sample, pair in comparison(data, evidence, rail, ctx):
            sweep.append(sample)
            if sample["case"] == "base":
                print(sample)
                rows.extend(pair.values())
    ffn.write_csv(
        out / "attention.csv", [r for a in attention.values() for r in a.values()]
    )
    ffn.write_csv(out / "routing.csv", routing)
    ffn.write_csv(out / "archive.csv", archive)
    ffn.write_csv(out / "mapped.csv", rows)
    ffn.write_csv(out / "sensitivity.csv", sweep)
    provenance = {
        "step_inputs": sha256(args.step_inputs),
        "tp2_summary": sha256(args.tp2_summary),
        "tp2_row": rail,
        "inputs": {c: sha256(args.attention / c / "inputs.json") for c in attention},
    }
    (out / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attention",
        type=Path,
        required=True,
        help="Output directory of the replay module",
    )
    parser.add_argument("--step-inputs", type=Path, default=default_steps())
    parser.add_argument(
        "--tp2-summary", type=Path, default=REFERENCE / "tp2/paper_figure_summary.csv"
    )
    parser.add_argument(
        "--contexts", nargs="+", choices=list(CONTEXTS), default=list(CONTEXTS)
    )
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
