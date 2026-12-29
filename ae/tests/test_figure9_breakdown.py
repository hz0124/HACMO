from pathlib import Path

import pytest

from ae.build_paper_results import BASELINE_ORDER, breakdown_rows, read_csv
from ae.compare_csv import read_rows
from hacmo.overall.breakdown import attention_profile


REFERENCE = Path(__file__).resolve().parents[1] / "expected-results" / "overall" / "simulated_layers.csv"


def test_conference_breakdown_uses_profile_provenance() -> None:
    rows = breakdown_rows(read_csv(REFERENCE))
    assert [r["baseline_key"] for r in rows] == BASELINE_ORDER
    assert {r["context_len"] for r in rows} == {"32768"}
    assert attention_profile(rows) == "16K"
    rows[0]["attn_source"] = rows[0]["attn_source"].replace("context=16k", "context=8k")
    assert attention_profile(rows) is None
    rows[0]["attn_source"] = ""
    assert attention_profile(rows) is None


def test_breakdown_uses_direct_tp1_sources(tmp_path, monkeypatch) -> None:
    from hacmo.overall.scripts import run_overall_rebuttal as overall

    source = REFERENCE.parents[1] / "tp1/source"
    monkeypatch.setattr(overall, "TP1_CSV", source / "tp1_audited_metrics.csv")
    monkeypatch.setattr(overall, "TP1_GPU_BASELINE", source / "tp1_gpu_measured_baseline.csv")
    runner = overall.OverallRebuttalRunner(tmp_path, run_gpu_astra=False)
    runner.moe_components = lambda *args: dict(compute_us=1, communication_us=1, source="test", method="test")
    simulate = runner.simulate
    runner.simulate = lambda scenario, *args: simulate(scenario, *args) if scenario == "breakdown" else None
    rows = [r for r in runner.run_all() if r is not None]
    assert len(rows) == 6 and {r["context_len"] for r in rows} == {16384}
    assert attention_profile(rows) == "16K"
    assert all("retained_from_overall_v11" not in r["attn_source"] for r in rows)


def test_figure9_context_key_is_scoped_to_the_archived_panel(tmp_path) -> None:
    from hacmo.overall.scripts.run_overall_rebuttal import write_csv

    keys = "scenario model_key baseline_key topology batch_per_worker context_len".split()
    archived = read_rows(REFERENCE, keys)
    matched = read_rows(REFERENCE, keys, archived_figure9=True)
    assert len(archived) == len(matched)
    for key, row in archived.items():
        if key[0] == "breakdown":
            key = (*key[:-1], "16384")
        assert matched[key] == row
    rows = list(archived.values())
    breakdown_rows(rows)[0]["attn_source"] = ""
    damaged = tmp_path / "bad_reference.csv"
    write_csv(damaged, rows)
    with pytest.raises(ValueError, match="provenance"):
        read_rows(damaged, keys, archived_figure9=True)


@pytest.mark.parametrize("context", [8192, 16384, 32768, 65536])
def test_optional_breakdown_reuses_the_context_sweep(context: int) -> None:
    rows = read_csv(REFERENCE)
    original = breakdown_rows(rows)
    sweep = breakdown_rows(rows, context)
    assert [r["baseline_key"] for r in sweep] == BASELINE_ORDER
    assert all(r["scenario"] == "context_tps" and int(r["context_len"]) == context for r in sweep)
    assert breakdown_rows(rows) == original
    if context == 16384:
        differences = [a["baseline_key"] for a, b in zip(original, sweep) if a["tpot_ms"] != b["tpot_ms"]]
        assert differences == ["waferllm"]


def test_optional_breakdown_rejects_missing_or_inconsistent_rows() -> None:
    rows = read_csv(REFERENCE)
    with pytest.raises(ValueError, match="one context sweep row"):
        breakdown_rows(rows, 4096)
    breakdown_rows(rows, 16384)[0]["moe_comm_stack_ms"] = "0"
    with pytest.raises(ValueError, match="sum to TPOT"):
        breakdown_rows(rows, 16384)
