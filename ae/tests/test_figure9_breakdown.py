from pathlib import Path

import pytest

from ae.build_paper_results import BASELINE_ORDER, breakdown_rows, read_csv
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
