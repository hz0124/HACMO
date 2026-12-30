"""Check the standalone TP1 window selection without running the simulators."""
from pathlib import Path

import pytest

from hacmo.attention.experiments.prefetch_window import full_moe, report, run
from hacmo.attention.tp1_core import generate_audited_tp1_pack as tp1

TP3 = Path(__file__).resolve().parents[3] / "ae/expected-results/tp3/tp3_metrics.csv"


def test_window_sources(tmp_path):
    native = tp1._parser().parse_args([])
    assert native.preceding_phase_method == "ours_dynamic"
    frozen = tmp_path / "tp2.csv"
    report.write(frozen, [dict(topology=run.TOPOLOGY, method="ours_dynamic", batch_per_die=32,
                               total_us=227.073091)])
    load = tp1._load_preceding_phase_us
    assert load(frozen, topology=run.TOPOLOGY, method=native.preceding_phase_method,
                batches=[32]) == {32: 227.073091}
    assert load(TP3, topology=run.TOPOLOGY, method="full_tp2", batches=[16, 32, 64]) == {
        16: 40.116919, 32: 58.783592, 64: 108.976208}


def test_tp3_checks():
    row = next(r for r in run.read(TP3) if r["bar_key"] == "full_tp2" and
               r["topology"] == run.TOPOLOGY and float(r["batch_per_die"]) == 32)
    for rows in ([], [row, row], [dict(row, total_us="nan")], [dict(row, total_us=100)],
                 [dict(row, batch_scope="global")], [dict(row, batch_size=16)]):
        with pytest.raises(ValueError):
            tp1.tp3_layer_times(rows, topology=run.TOPOLOGY, batch=32)


def test_standalone_cell(tmp_path, monkeypatch):
    # A custom TP3 table must set the shared lead even without a prior TP1 pack.
    path = tmp_path / "custom.csv"
    report.write(path, [dict(topology=run.TOPOLOGY, batch_scope="per_die", batch_per_die=32,
                             batch_size=32, bar_key="full_tp2", total_us=60, compute_us=40,
                             communication_us=20, dispatch_us=9, combine_us=11)])
    out = tmp_path / "run"
    options = ["--out", str(out), "--tp3", str(path), "--cell", "8k,68,32"]
    full_moe.main(options + ["--plan"])
    assert not out.exists()

    def generate(args):
        assert (args.context_groups, args.array_sides, args.batch_sizes) == (["8k"], [68], [32])
        assert Path(args.preceding_phase_csv) == path and args.preceding_phase_method == "full_tp2"
        rows = run.extract(run.read(run.REFERENCE / "tp1_audited_metrics.csv"), ("8k", 68, 32))
        csv_dir = Path(args.output_root) / "csv"
        csv_dir.mkdir(parents=True)
        report.write(csv_dir / "tp1_audited_metrics.csv",
                     [dict(r, preceding_phase_us_per_window=60) for r in rows.values()])

    monkeypatch.setattr(tp1, "generate_pack", generate)
    full_moe.main(options)
    assert float(run.read(out / "summary.csv")[0]["lead_us"]) == 60
    assert float(run.read(out / "figure9a_estimate.csv")[0]["hacmo_ms"]) == 4.818405
    with pytest.raises(ValueError, match="new output"):
        full_moe.main(options)
    with pytest.raises(ValueError, match="separate output"):
        full_moe.main(["--out", "ae/work/tp1"])
    with pytest.raises(ValueError, match="lead time"):
        full_moe.summarize(out, [("8k", 68, 32)], {32: 59})
