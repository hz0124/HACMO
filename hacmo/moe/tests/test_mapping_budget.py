"""The optional fixed-budget run must remain separate from the conference run."""
import csv
import json
import shutil

from hacmo.moe.experiments import mapping_budget as experiment


def test_plan_keeps_conference_inputs_and_uses_one_solve_per_topology(tmp_path, monkeypatch, capsys):
    source = experiment.tp2.MANIFEST_PATH
    build_plan = experiment.tp2.build_plan
    original = source.read_bytes()
    monkeypatch.setattr(experiment, "WORK", tmp_path)
    experiment.placements(dry_run=True)
    plan = json.loads(capsys.readouterr().out)
    assert plan["version"] == "mapping-budget-96"
    assert experiment.tp2.build_plan is build_plan
    assert experiment.tp2.MANIFEST_PATH == source and source.read_bytes() == original
    assert plan["protocol"]["expected_input_hashes"] == json.loads(original)["expected_input_hashes"]
    assert plan["mapping_input_basis_bpd"] == {"tp3": 64, "overall": 32}
    assert set(plan["generated_static_mappings"]) == {"4w_cap96", "16w_cap96"}
    for topo, cells in plan["protocol"]["cell_mapping_provenance"].items():
        assert cells == {str(b): topo.split("_")[0] + "_cap96" for b in (16, 32, 64, 128)}
    for cmd in plan["commands"]:
        assert cmd[cmd.index("--output-root") + 1].startswith(str(tmp_path.resolve()) + "/")


def test_summary_reads_simulation_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "WORK", tmp_path)
    for dest, src in [
        ("tp2/camera_ready_pack/paper_figures", "tp2/paper_figure_summary.csv"),
        ("tp3/final", "tp3/tp3_metrics.csv"),
        ("overall/data", "overall/simulated_layers.csv"),
        ("control/data", "overall/simulated_layers.csv"),
    ]:
        (tmp_path / dest).mkdir(parents=True)
        shutil.copy(experiment.REF / src, tmp_path / dest)
    experiment.summary()
    with (tmp_path / "cells.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    assert all(r["mapped_us"] == r["conference_mapped_us"] for r in rows)
    assert all(r["full_us"] == r["conference_full_us"] for r in rows)
    assert all(r["control_tpot_ms"] == r["overall_tpot_ms"] for r in rows)
    assert sum(bool(r["overall_tpot_ms"]) for r in rows) == 6
