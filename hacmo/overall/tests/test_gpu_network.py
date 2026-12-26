"""Small tests independent of the restricted routes and the C++ build."""

import tempfile
import unittest
from pathlib import Path

from hacmo.overall.experiments.gpu_network.model import (
    DOMAIN, HIDDEN, RANKS, REFERENCE, STEPS, compare, rows, tp16, traffic, windows, workload,
)
from hacmo.overall.experiments.gpu_network.run import rank_cycles


class NetworkTests(unittest.TestCase):
    def test_dispatch_and_reverse_combine(self):
        # Expert 0 is local to rank 0, 7 is in the same DGX, 8 crosses
        # a DGX node and 64 crosses both types of domain.
        tail = [{"src_expert_counts": {"0": {"0": 2, "7": 3, "8": 4, "64": 5}}}]
        for batch in (16, 32, 64):
            disp, comb, _ = workload(tail, batch)
            unit = HIDDEN * batch // 32
            self.assertEqual(disp, [{0: {7: 3 * unit, 8: 4 * unit, 64: 5 * unit}}])
            self.assertEqual(comb, [{7: {0: 6 * unit}, 8: {0: 8 * unit}, 64: {0: 10 * unit}}])
            self.assertEqual(traffic(disp, 8), (12 * unit, 9 * unit))
            self.assertEqual(traffic(comb, 64), (24 * unit, 10 * unit))

    def test_local_assignments_still_compute(self):
        n = 8192
        local = {"src_expert_counts": {"0": {"0": n}}}
        dispatch, combine, compute = workload([local, local], 32)
        self.assertEqual(dispatch, [{}, {}])
        self.assertEqual(combine, [{}, {}])
        self.assertAlmostEqual(compute, 2 * 6 * HIDDEN * 2048 * n / 1.979e9 / STEPS)

    def test_tp16_rounds(self):
        for p, old, new, cross in (("dgx", 31.2032, 17.1309155556, 57344),
                                   ("nvl72", 5.2778666667, 11.5114666667, 0)):
            flat, layered, rounds = tp16(p, 32)
            self.assertAlmostEqual(flat, old)
            self.assertAlmostEqual(layered, new)
            self.assertEqual([r["xor"] for r in rounds], [1, 2, 4, 8, 8, 4, 2, 1])
            self.assertEqual(sum(r["bytes_per_rank"] for r in rounds), 860160)
            self.assertEqual(sum(r["bytes_per_rank"] for r in rounds if r["remote"]), cross)

    def test_missing_or_duplicate_rank_fails(self):
        logs = [f"sys[{r}], Comm time: {2*r}\n" for r in reversed(range(RANKS))]
        self.assertEqual(rank_cycles("".join(logs)), list(range(0, 2 * RANKS, 2)))
        for malformed in (logs[1:], logs + logs[:1], logs[:1] + logs[:-1]):
            with self.assertRaises(ValueError):
                rank_cycles("".join(malformed))

    def test_reject_wrong_pack(self):
        with tempfile.TemporaryDirectory() as path:
            (Path(path) / "window_stats.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "pinned B32"):
                windows(Path(path))

    def test_network_terms_replaced_once_across_all_panels(self):
        # A synthetic 1 us MoE increment must add 58 us, including at long
        # contexts where we first remove the TP16 term from the KV column.
        network = {}
        for row in rows(REFERENCE / "overall/simulated_layers.csv"):
            p, batch = row["baseline_key"], int(row["batch_per_worker"])
            if row["scenario"] != "throughput_batch" or p not in DOMAIN:
                continue
            for fabric in ("paper", "flat", "lite"):
                network[p, batch, fabric] = dict(
                    compute_us=float(row["moe_compute_us"]),
                    comm_us=float(row["moe_communication_us"]) + int(fabric == "lite"),
                )
        comparisons = compare(network, [16, 32, 64])
        self.assertEqual(len(comparisons), 80)
        for row in comparisons:
            if row["variant"] != "domains_both":
                continue
            old, new, _ = tp16(row["platform"], row["batch"])
            delta_ms = row["tpot_ms"] - float(row["reference_ms"])
            self.assertAlmostEqual(delta_ms, (58 + 61 * (new - old)) / 1000, delta=2e-6)
            self.assertAlmostEqual(row["tps"] * row["tpot_ms"], row["batch"] * RANKS * 1000)
