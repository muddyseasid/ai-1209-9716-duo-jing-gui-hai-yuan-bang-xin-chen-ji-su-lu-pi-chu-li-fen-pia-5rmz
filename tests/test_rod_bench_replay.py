import contextlib
import io
import json
import unittest

from poly_cvd_deposit.cli import main as cli_main
from poly_cvd_deposit.rod_bench_replay import RodBenchReplaySuite
from poly_cvd_deposit.rod_bench_replay.service import generate_synthetic_readings


class TestRodBenchReplay(unittest.TestCase):
    def test_five_way_parity_all_modes_match(self) -> None:
        suite = RodBenchReplaySuite()
        readings, win = generate_synthetic_readings(75, seed=19, include_faults=False)
        report = suite.verify_five_way_parity("LOT-PAR-1", readings, win, micro_batch_size=9)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_weight_diff, 1e-11)
        self.assertLessEqual(report.max_bias_diff, 1e-11)
        self.assertLessEqual(report.max_rate_diff, 1e-11)

    def test_five_way_parity_with_popcorn_and_long_tail_shards(self) -> None:
        suite = RodBenchReplaySuite()
        readings, win = generate_synthetic_readings(85, seed=31, include_faults=True)
        report = suite.verify_five_way_parity("LOT-PAR-FAULT", readings, win, micro_batch_size=7)
        self.assertTrue(report.passed)
        self.assertEqual(report.modes[0].quarantined_shards, ("BJ-05",))
        self.assertEqual(report.modes[0].downweighted_shards, ("BJ-04",))

    def test_fault_replay_isolates_anomalies_and_preserves_parity(self) -> None:
        suite = RodBenchReplaySuite()
        summary = suite.run_fault_replay(seed=42)
        self.assertTrue(summary.parity_passed)
        self.assertTrue(summary.all_padding_zero_delta)
        self.assertGreaterEqual(summary.sentinel_isolated, 1)
        self.assertGreaterEqual(summary.non_finite_isolated, 1)
        self.assertGreaterEqual(summary.future_rejected, 1)
        self.assertGreaterEqual(summary.expired_rejected, 1)
        self.assertIn("BJ-05", summary.quarantined_shards)

    def test_bench_reports_linear_scaling_and_tracemalloc_memory(self) -> None:
        suite = RodBenchReplaySuite()
        metrics = suite.run_bench(items=400, batch_size=25)
        self.assertEqual(metrics.items, 400)
        self.assertEqual(metrics.valid_samples, 400)
        self.assertGreater(metrics.items_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)
        self.assertGreater(metrics.linear_scaling_ratio, 0.0)

    def test_cli_demo_bench_and_fault_replay_commands(self) -> None:
        for argv in (["demo"], ["bench", "--items", "200", "--batch-size", "25"], ["fault-replay"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main(argv)
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertIsInstance(payload, dict)

    def test_cli_fuzz_alias_succeeds(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["fuzz", "--seed", "7"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["parity_passed"])


if __name__ == "__main__":
    unittest.main()
