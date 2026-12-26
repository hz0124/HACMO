"""Checks that need neither a licensed trace nor simulator executables."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hacmo.overall.experiments.waferllm import attention, ffn, mesh
from hacmo.overall.experiments.waferllm.__main__ import (
    MappedRunner,
    historic,
    load_steps,
    route_tail,
)


class MappingTest(unittest.TestCase):
    def test_coverage(self):
        lengths = [2048 - i % 3 for i in range(32)]
        placements, tiles = attention.tile_layout(lengths)
        self.assertEqual(len(placements), sum(lengths))
        self.assertEqual(set(placements), set(range(68**2)))
        for length, (lines, seq, width) in zip(lengths, tiles):
            self.assertEqual(sum(seq), length)
            self.assertEqual(len(lines), 17)
            self.assertIn(width, (8, 9))
            self.assertTrue(all(len(line) == width for line in lines))

    def test_global_softmax(self):
        # One synthetic head panel with distinct row maxima and uneven tails.
        rng = np.random.default_rng(8)
        q = rng.normal(size=(32, 576)) / np.sqrt(576)
        kv = rng.normal(size=(2037, 576))
        logits = q @ kv.T
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        expected = (exp / exp.sum(axis=1, keepdims=True)) @ kv[:, :512]
        seq = list(mesh.slices(len(kv), 17))
        for variant in ("W4", "W5"):
            gy = attention.groups(17, variant)
            mesh.verify_tree(17, gy)
            for width in (8, 9):
                gx = attention.groups(width, variant)
                mesh.verify_tree(width, gx)
                latent = list(mesh.slices(512, width))
                rope = list(mesh.slices(64, width))
                cols = [
                    np.r_[np.arange(512)[l], 512 + np.arange(64)[r]]
                    for l, r in zip(latent, rope)
                ]
                parts = [
                    mesh.combine([q[:, c] @ kv[s][:, c].T for c in cols], gx)[1]
                    for s in seq
                ]
                _, shift = mesh.combine(
                    [p.max(axis=1, keepdims=True) for p in parts], gy, np.maximum
                )
                numer = [np.exp(p - shift) for p in parts]
                _, denom = mesh.combine(
                    [p.sum(axis=1, keepdims=True) for p in numer], gy
                )
                result = [
                    mesh.combine(
                        [(p / denom) @ kv[s, c] for p, s in zip(numer, seq)], gy
                    )[1]
                    for c in latent
                ]
                np.testing.assert_allclose(np.hstack(result), expected, atol=1e-12)

    def test_critical_rank_and_memory(self):
        counts = dict.fromkeys(map(str, range(256)), 256)
        counts.update({"0": 0, "1": 512})
        steps = [{"step_id": i, "expert_counts": counts} for i in range(112, 128)]
        rows, _ = ffn.historical(steps)
        self.assertEqual(rows[0][0]["tp2_weight_B"], 0)
        for g, alt, kind in [(1, False, "W4"), (8, True, "W5")]:
            data, maxima, _, _ = ffn.evaluate(rows, mesh.HW(), g, alt, kind)
            self.assertTrue(all(m["critical_die"] == 1 for m in maxima))
            self.assertGreaterEqual(data["ffn_die_us"], data["original_roofline_us"])
            self.assertLessEqual(data["sram_peak_B"], data["sram_capacity_B"])

    def test_chain_clocks_and_dense_ffn(self):
        checks = ffn.self_test(mesh.HW(bw=ffn.BINARY))
        self.assertEqual(checks["random_chain_tests"], 256)
        self.assertEqual(set(checks["synthetic_full_shape"]), {"W4", "W5"})

    def test_trace_identity(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "step_inputs.json"
            path.write_text("{}")
            with self.assertRaises(ValueError):
                load_steps(path)

    def test_uniform_routing(self):
        step = {
            "step_id": 112,
            "src_expert_counts": {"0": {"0": 1, "1": 2, "255": 3}},
            "expert_counts": {"0": 1, "1": 2, "255": 3},
        }
        loads, stats = route_tail([step])
        self.assertEqual(loads[0]["expert_counts"], step["expert_counts"])
        self.assertEqual(stats[0]["remote"], 5)
        self.assertEqual(stats[0]["cross_wafer"], 3)
        self.assertEqual(stats[0]["dispatch_bytes"], 5 * 7168)
        self.assertEqual(stats[0]["combine_bytes"], 10 * 7168)

    def test_single_rail_charge(self):
        rail = {"communication_us": "5", "cross_wafer_ratio": 0.25}
        for kind in ("W4", "W5"):
            row = MappedRunner(7, 11, rail).decode(kind, "16k")
            self.assertEqual(row["tpot_ms"], (61 * 7 + 58 * (11 + 5)) / 1000)
            self.assertEqual(row["moe_comm_stack_ms"], 58 * 5 / 1000)
            self.assertEqual(row["attention_matrix_stack_ms"], 0)
            self.assertEqual(row["global_batch"], 8192)

    def test_both_archived_branches(self):
        rows = list(historic("8k"))
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            len({r["tpot_ms"] for r in rows if r["baseline_key"] == "waferllm"}), 2
        )


if __name__ == "__main__":
    unittest.main()
