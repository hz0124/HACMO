"""Small regression tests with synthetic requests and no simulator build."""
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from hacmo.attention.experiments.prefetch_contention.inputs import WINDOWS, convert
from hacmo.attention.experiments.prefetch_contention.run import POLICIES, check, summarize


class ContentionTest(unittest.TestCase):
    def test_trace(self):
        def row(i):
            return dict(block=dict(request_id=2, layer_id=30, token_id=i), transfer_id=str(i),
                        runtime_source="prefetch", size_bytes=656, consumer_core=7, target_core=3,
                        hbm_port=4, hbm_address=128 * i + 16)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            occupied = set()
            counts = convert(path, [row(2)], [row(2), row(10)], occupied)
            self.assertEqual((counts["P"], counts["used"]), (2, 1))
            self.assertEqual(path.read_text().splitlines(), ["P 4 1280 3 -1", "P 4 256 3 7"])
            self.assertEqual(occupied, {0})
            with self.assertRaisesRegex(ValueError, "duplicate demand"):
                convert(path, [dict(row(2), runtime_source="hbm")], [row(2)], set())

    def test_phase_bounds(self):
        trace = dict(access=1, P=1, used=1, dem=0)
        route = dict(step=112, calls=10, dispatch=11, floor_us=35, combine=12)
        sample = dict(**trace, step=112, calls=10, window="L0-D0", policy="O_comm",
                      P_ready=1, used_ready=1, P_expert_issue=0, weight_HBM_B=2 * 44040192,
                      pref_HBM_B=768, demand_HBM_B=0, dispatch_us=11, compute_us=36,
                      combine_us=12, moe_us=59, attention_us=15, total_us=74, drain_us=75)
        params = trace, route, "L0-D0", "O_comm"
        check(sample, *params)
        for invalid in (dict(total_us=133), dict(compute_us=30), dict(P_expert_issue=32),
                        dict(drain_us=73), dict(used_ready=2)):
            with self.assertRaises(ValueError):
                check(dict(sample, **invalid), *params)

    def test_pairs_and_aggregation(self):
        records = []
        for step, w, policy in product(range(112, 128), WINDOWS, POLICIES):
            on = policy != "S"
            records.append(dict(step=step, window=w, policy=policy, nominal_us=58, moe_us=60,
                                attention_us=20 if on else 40, total_us=80 if on else 100,
                                drain_us=101, used=4 if on else 0, used_ready=3 if on else 0))
        control, comm, opportunistic = summarize(records)
        self.assertIsNone(control["useful_ready_pct"])
        self.assertEqual(comm["faster_than_S"], 96)
        self.assertEqual(opportunistic["useful_ready_pct"], 75)
        self.assertAlmostEqual(comm["reduction_vs_S_pct"], 20)
        for invalid in (records[1:], records[1:] + [records[-1]]):
            with self.assertRaises(ValueError):
                summarize(invalid)
