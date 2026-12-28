"""Small checks for the schedule, trace round trip and aggregation, without simulators."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from hacmo.attention.experiments.prefetch_window import replay, report, run

ROOT = Path(__file__).resolve().parents[3]


class WindowTest(unittest.TestCase):
    def test_schedule(self):
        tp3 = run.read(ROOT / "ae/expected-results/tp3/tp3_metrics.csv")
        times = run.durations(32, {32: 227.073091}, tp3)
        self.assertEqual(times, dict(frozen=227.073091, full=58.783592, communication=23.886914, zero=0))
        with self.assertRaises(ValueError):
            run.durations(32, {32: 1}, tp3 * 2)
        with self.assertRaises(ValueError):
            run.durations(32, {32: 1}, [dict(r, dispatch_us=0) for r in tp3])

    def test_grid(self):
        source = run.read(ROOT / run.REFERENCE / "tp1_audited_metrics.csv")
        hybrid = run.read(ROOT / "ae/expected-results/tp1/hybrid/tp1_hybrid_cp2_summary.csv")
        direct = {(r["context"], int(r["array"].split("x")[0]), int(r["batch_label"]))
                  for r in hybrid if r["result_class"] == "simulator_only"}
        self.assertEqual(set(run.GRID), direct)
        for cell in direct:
            controls = run.extract(source, cell)
            lead = float(controls["O"]["preceding_phase_us_per_window"])
            run.verify(cell, controls, controls, lead)
            with self.assertRaises(ValueError):
                run.verify(cell, controls, controls, lead + 1)

    def test_cp2_matches_hybrid_table(self):
        hybrid = run.read(ROOT / "ae/expected-results/tp1/hybrid/tp1_hybrid_cp2_summary.csv")
        expected = {(r["context"], r["array"]): r for r in hybrid if r["batch_label"] == "128+CP2"}
        direct = [dict(context=r["context"], side=int(r["array"].split("x")[0]), batch=64,
                       variant="frozen", lead_us=452.735345, controls="fixed",
                       **{k + "_us": float(r[k + "_us"]) for k in "BCSO"})
                  for r in hybrid if r["batch_label"] == "64"]
        projected = list(report.project_cp2(direct))
        self.assertEqual(len(projected), 4)
        for row in projected:
            side = row["side"]
            reference = expected[row["context"], f"{side}x{side}"]
            self.assertEqual(row["result_class"], reference["result_class"])
            for method in "BCSO":
                self.assertAlmostEqual(row[method + "_us"], float(reference[method + "_us"]))

    def test_figure9a_replaces_only_exposed_attention(self):
        tp1 = run.extract(run.read(ROOT / run.REFERENCE / "tp1_audited_metrics.csv"), ("8k", 68, 32))
        leads = run.durations(32, {32: float(tp1["O"]["preceding_phase_us_per_window"])},
                              run.read(ROOT / "ae/expected-results/tp3/tp3_metrics.csv"))
        rows = [dict(context="8k", side="68", batch="32", variant=name, controls="paired",
                     lead_us=lead, B_us=tp1["B"]["mean_exposed_us"], O_us=tp1["O"]["mean_exposed_us"])
                for name, lead in leads.items()]
        # A different lead alone must not change TPOT. Inject independent B and O deltas.
        comm = next(r for r in rows if r["variant"] == "communication")
        comm.update(B_us=float(comm["B_us"]) + 1, O_us=float(comm["O_us"]) + 2)
        frozen, full, limited, zero = report.project_figure9a(rows + [dict(rows[0], side="20")])
        self.assertEqual(frozen["hacmo_ms"], 4.818405)
        self.assertEqual(full["hacmo_ms"], frozen["hacmo_ms"])
        self.assertEqual(zero["ls_vllm_ms"], frozen["ls_vllm_ms"])
        self.assertAlmostEqual(limited["hacmo_ms"], 4.818405 + 0.122)
        self.assertAlmostEqual(limited["ls_vllm_ms"], 9.76004 + 0.061)
        self.assertAlmostEqual(limited["hacmo_vs_dgx"], 42.889048 / (4.818405 + 0.122))
        self.assertAlmostEqual(limited["hacmo_vs_ls_vllm"], (9.76004 + 0.061) / (4.818405 + 0.122))
        for bad in (rows[:-1], rows + rows[:1], [dict(r, controls="fixed") for r in rows],
                    [dict(rows[0], O_us="nan"), *rows[1:]]):
            with self.assertRaises(ValueError):
                list(report.project_figure9a(bad))

    def test_trace_round_trip_and_release_times(self):
        tp1 = replay.tp1
        layers = {i: SimpleNamespace(decode_indices=[[1, 2], [1, 2]]) for i in (0, 30, 60)}
        lane = tp1.RequestLane(0, "request", SimpleNamespace(layers=layers, prompt_len=3))
        hardware = tp1.HardwareConfig()
        saved = []
        for step in (0, 1):
            for layer in layers:
                name = f"L{layer}-D{step}"
                a, b = [tp1.KVBlock("request", layer, t) for t in (1, 2)]
                p = tp1.PrefetchTransfer(name, a, 0, 0, 0, 0, 656)
                accesses = [tp1.RoutedAccess(name + str(i), block, 0, step, 0, "hbm", None,
                                             0, 0, i * 656, i * 656, 656) for i, block in enumerate((a, b))]
                saved.append(tp1.WindowReplay(name, layer, step, accesses, [p],
                                              {name + "0": "prefetch", name + "1": "hbm"}, {a: p}, None))
        with tempfile.TemporaryDirectory() as tmp:
            tp1._write_canonical_trace(Path(tmp), saved)
            windows, _ = replay.read_trace(Path(tmp), (lane,), hardware, 20)
            layers[0].decode_indices[0] = [2, 1]
            with self.assertRaises(ValueError):
                replay.read_trace(Path(tmp), (lane,), hardware, 20)
        for lead in (0, 30):
            _, events, _ = tp1._build_hbm_events(windows=windows, preceding_phase_us=lead,
                                                 window_gap_ns=1e6, hardware=hardware)
            self.assertEqual(len(events), 12)
            for event in events.values():
                self.assertEqual(event.release_local_ns, 0 if event.kind == "prefetch" else lead * 1000)

    def test_paired_and_fixed(self):
        controls = dict(B=120, C=100, S=80, O=40)
        cell = ("8k", 20, 64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, lead in dict(frozen=100, full=75, communication=40, zero=0).items():
                for method in "OCSB":
                    key = name if method == "O" else name + "-" + method
                    dest = root / key
                    dest.mkdir()
                    base = dict(cell=cell, variant=name, lead_us=lead, mapping=method, hardware="hw")
                    task = dict(**base, controls=controls, reference=dict(method=method, prefetch_transfers=6))
                    (root / (key + ".json")).write_text(json.dumps(task))
                    val = controls[method]
                    if name == "zero":
                        val = dict(B=120, C=90, S=70, O=110)[method]
                    result = dict(**base, trace_sha256=method, prefetch=[
                        dict(window=i, requests=1, late=int(lead < 2), last_hbm_us=2) for i in range(6)])
                    result[method + "_us"] = val
                    (dest / "result.json").write_text(json.dumps(result))
            for paired in (True, False):
                rows, timing = report.collect(root, cell, paired)
                self.assertEqual((len(rows), len(timing)), (4, 24))
                self.assertEqual(rows[-1]["C_us"], 90 if paired else 100)
                self.assertLess(rows[-1]["O_vs_C_reduction_pct"], 0)
                self.assertEqual(list(report.aggregate(rows))[-1]["slower_than_S"], 1)
            bad = root / "frozen" / "result.json"
            bad.write_text(json.dumps(dict(json.loads(bad.read_text()), O_us=43)))
            with self.assertRaises(ValueError):
                report.collect(root, cell, True)


if __name__ == "__main__":
    unittest.main()
