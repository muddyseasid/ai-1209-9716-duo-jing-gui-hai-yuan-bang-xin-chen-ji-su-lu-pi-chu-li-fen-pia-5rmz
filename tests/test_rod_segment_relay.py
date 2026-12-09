import contextlib
import io
import json
import unittest

from poly_cvd_deposit.cli import main as cli_main
from poly_cvd_deposit.coordinator import PolyCvdCoordinator, _craft_inflection_segments
from poly_cvd_deposit.cvd_version_wal import OptimisticLockError
from poly_cvd_deposit.http_api import dispatch_request
from poly_cvd_deposit.rod_bench_replay import RodBenchReplaySuite
from poly_cvd_deposit.rod_bench_replay.service import generate_synthetic_readings
from poly_cvd_deposit.rod_segment_relay import SegmentConflictError, SegmentStateError
from poly_cvd_deposit.belljar_lot_in import RodSensorReading, WindowSpec


def _rate_readings(prefix: str, count: int, rate: float, base_ts: int) -> list[RodSensorReading]:
    rows: list[RodSensorReading] = []
    for i in range(count):
        rows.append(
            RodSensorReading(
                reading_id=f"{prefix}-R{i:03d}",
                furnace_id=f"BJ-0{(i % 3) + 1}",
                rod_slot=f"ROD-{(i % 4) + 1:02d}",
                timestamp_ms=base_ts + i * 100,
                tcs_h2_ratio=0.18 + 0.004 * (i % 5),
                rod_temp_c=1080.0 + (i % 7),
                current_density=1.45 + 0.01 * (i % 3),
                chamber_kpa=450.0 + (i % 4),
                deposit_rate_um_hr=rate,
                sample_weight=1.0,
                is_padding=False,
            )
        )
    return rows


def _rate_segments(rates: tuple[float, ...], per_segment: int = 4, base_ts: int = 1_720_000_000_000):
    segments = [
        _rate_readings(f"S{idx:02d}", per_segment, rate, base_ts + idx * 10_000)
        for idx, rate in enumerate(rates)
    ]
    window = WindowSpec(base_ts - 1_000, base_ts + len(rates) * 10_000 + 5_000, late_grace_ms=2_000)
    return segments, window


def _submit_rates(coord: PolyCvdCoordinator, lot_id: str, segments, window, indices):
    last = None
    for sidx in indices:
        last = coord.process_segment(
            lot_id,
            f"{lot_id}-SEG-{sidx}",
            sidx,
            len(segments),
            segments[sidx],
            window,
            idempotency_key=f"{lot_id}-key-{sidx}",
        )
    return last


class TestSegmentParityAndIdempotency(unittest.TestCase):
    def setUp(self) -> None:
        self.readings, self.window = generate_synthetic_readings(120, seed=5, include_faults=False)
        self.chunks = [self.readings[i * 20 : (i + 1) * 20] for i in range(6)]

    def test_out_of_order_completion_matches_whole_furnace_bit_exact(self) -> None:
        coord_a = PolyCvdCoordinator(":memory:")
        try:
            whole = coord_a.process_lot("LOT-WHOLE", self.readings, self.window, idempotency_key="whole-1")
        finally:
            coord_a.close()

        coord_b = PolyCvdCoordinator(":memory:")
        try:
            last = None
            for sidx in [2, 0, 5, 1, 4, 3]:  # out-of-order arrival
                last = coord_b.process_segment(
                    "LOT-SEG", f"SEG-{sidx}", sidx, 6, self.chunks[sidx], self.window,
                    idempotency_key=f"sk-{sidx}",
                )
            self.assertTrue(last["committed"])
            self.assertEqual(tuple(last["curve"]["weights"]), tuple(whole["weights"]))
            self.assertEqual(last["curve"]["bias"], whole["bias"])
            self.assertEqual(last["curve"]["valid_samples"], 120)
            self.assertEqual(last["commit"]["revision"], whole["revision"])
            self.assertEqual(last["curve"]["status"], "CLOSED")
            self.assertEqual(last["curve"]["committed_revision"], whole["revision"])
        finally:
            coord_b.close()

    def test_duplicate_retransmission_applied_once(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            first = coord.process_segment(
                "LOT-D", "SEG-0", 0, 6, self.chunks[0], self.window, idempotency_key="dk-0"
            )
            self.assertEqual(first["segment_status"], "APPLIED")
            curve_version = first["curve"]["curve_version"]

            again = coord.process_segment(
                "LOT-D", "SEG-0", 0, 6, self.chunks[0], self.window, idempotency_key="dk-0"
            )
            self.assertEqual(again["segment_status"], "DUPLICATE")
            self.assertTrue(again["deduplicated"])
            self.assertEqual(again["curve"]["curve_version"], curve_version)
            self.assertEqual(again["curve"]["applied_segments"], 1)

            # same segment content under a fresh idempotency key is still the same segment
            third = coord.process_segment(
                "LOT-D", "SEG-0", 0, 6, self.chunks[0], self.window, idempotency_key="dk-0-retry"
            )
            self.assertEqual(third["segment_status"], "DUPLICATE")
            self.assertEqual(third["curve"]["applied_segments"], 1)
        finally:
            coord.close()

    def test_conflicting_retransmission_rejected(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            coord.process_segment("LOT-C", "SEG-0", 0, 6, self.chunks[0], self.window, idempotency_key="ck-0")
            with self.assertRaises(SegmentConflictError):
                coord.process_segment(  # same idempotency key, different payload
                    "LOT-C", "SEG-0B", 1, 6, self.chunks[1], self.window, idempotency_key="ck-0"
                )
            with self.assertRaises(SegmentConflictError):
                coord.process_segment(  # same segment id, different payload
                    "LOT-C", "SEG-0", 0, 6, self.chunks[1], self.window, idempotency_key="ck-other"
                )
            with self.assertRaises(SegmentConflictError):
                coord.process_segment(  # segment index already filled
                    "LOT-C", "SEG-0C", 0, 6, self.chunks[2], self.window, idempotency_key="ck-0c"
                )
            state = coord.get_segment_state("LOT-C")
            self.assertEqual(state["curve"]["applied_segments"], 1)
        finally:
            coord.close()

    def test_partial_stream_is_provisional_and_does_not_commit(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            for sidx in (0, 1, 2):
                res = coord.process_segment(
                    "LOT-P", f"SEG-{sidx}", sidx, 6, self.chunks[sidx], self.window,
                    idempotency_key=f"pk-{sidx}",
                )
            self.assertFalse(res["committed"])
            self.assertIsNone(res["commit"])
            self.assertEqual(res["curve"]["status"], "OPEN")
            self.assertIsNone(res["curve"]["committed_revision"])
            self.assertAlmostEqual(res["curve"]["completeness"], 0.5)
            self.assertEqual(coord.wal.get_active_snapshot().revision, 1)
            self.assertEqual(coord.wal.list_commits(), [])
        finally:
            coord.close()

    def test_completed_segment_lot_dedups_against_whole_lot_commit(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            whole = coord.process_lot("LOT-X", self.readings, self.window)  # derived idem key
            last = None
            for sidx in range(6):
                last = coord.process_segment(
                    "LOT-X", f"SEG-{sidx}", sidx, 6, self.chunks[sidx], self.window,
                    idempotency_key=f"x-seg-{sidx}",
                )
            self.assertTrue(last["committed"])
            self.assertTrue(last["commit"]["deduplicated"])
            self.assertEqual(last["commit"]["revision"], whole["revision"])
            self.assertEqual(coord.wal.get_active_snapshot().revision, 2)
        finally:
            coord.close()

    def test_stale_stream_rejected_after_policy_publish(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            coord.process_segment("LOT-S", "SEG-0", 0, 6, self.chunks[0], self.window, idempotency_key="sk-0")
            coord.publish_policy("cvd-v2.0", expected_revision=1, updates={"learning_rate": 0.05})
            with self.assertRaises(SegmentStateError):
                coord.process_segment("LOT-S", "SEG-1", 1, 6, self.chunks[1], self.window, idempotency_key="sk-1")
            with self.assertRaises(OptimisticLockError):
                coord.process_segment(
                    "LOT-NEW", "SEG-0", 0, 6, self.chunks[0], self.window,
                    idempotency_key="sk-n0", expected_revision=1,
                )
        finally:
            coord.close()


class TestInflectionWarnings(unittest.TestCase):
    def test_warning_escalates_early_confirmed_final(self) -> None:
        segments, window = _rate_segments((10.0, 11.0, 12.0, 13.0, 12.0, 11.0, 10.0))
        coord = PolyCvdCoordinator(":memory:")
        try:
            res = _submit_rates(coord, "LOT-IW", segments, window, [0, 1, 2, 3])
            self.assertIsNone(res["warning"])  # rising edge only, no inflection yet

            res = _submit_rates(coord, "LOT-IW", segments, window, [4])
            self.assertIsNotNone(res["warning"])
            self.assertEqual(res["warning"]["mode"], "EARLY")
            self.assertEqual(res["warning"]["inflection_index"], 3)
            self.assertEqual(res["warning"]["status"], "ACTIVE")

            res = _submit_rates(coord, "LOT-IW", segments, window, [5])
            self.assertEqual(res["warning"]["mode"], "CONFIRMED")

            res = _submit_rates(coord, "LOT-IW", segments, window, [6])
            self.assertEqual(res["warning"]["mode"], "FINAL")
            self.assertTrue(res["committed"])

            ledger = coord.get_segment_warnings("LOT-IW")
            self.assertEqual([w["mode"] for w in ledger], ["EARLY", "CONFIRMED", "FINAL"])
            self.assertEqual([w["status"] for w in ledger], ["UPDATED", "UPDATED", "ACTIVE"])
            self.assertTrue(all(w["inflection_index"] == 3 for w in ledger))
            self.assertEqual(ledger[-1]["peak_rate"], 13.0)
        finally:
            coord.close()

    def test_warning_held_below_completeness_floor(self) -> None:
        # strong peak visible but stream far too incomplete to trust
        segments, window = _rate_segments((10.0, 11.0, 12.0, 11.0, 10.0) + (10.0,) * 7)
        coord = PolyCvdCoordinator(":memory:")
        try:
            res = _submit_rates(coord, "LOT-EARLY", segments, window, [0, 1, 2, 3, 4])
            self.assertLess(res["curve"]["completeness"], 0.5)
            self.assertIsNone(res["warning"])
            self.assertEqual(coord.get_segment_warnings("LOT-EARLY"), [])
        finally:
            coord.close()

    def test_warning_held_when_signal_below_early_threshold(self) -> None:
        # noisy sub-threshold wiggle: completeness is fine, signal is not decisive
        segments, window = _rate_segments((10.0, 10.3, 10.1, 10.25, 10.05, 10.2, 10.0, 10.1))
        coord = PolyCvdCoordinator(":memory:")
        try:
            res = _submit_rates(coord, "LOT-WEAK", segments, window, [0, 1, 2, 3, 4])
            self.assertGreaterEqual(res["curve"]["completeness"], 0.5)
            self.assertIsNone(res["warning"])
        finally:
            coord.close()

    def test_warning_retracts_when_curve_update_erases_signal(self) -> None:
        segments, window = _rate_segments((10.0, 11.0, 12.0, 11.0, 10.0, 13.5, 10.5, 13.5))
        coord = PolyCvdCoordinator(":memory:")
        try:
            res = _submit_rates(coord, "LOT-RET", segments, window, [0, 1, 2, 3, 4])
            self.assertEqual(res["warning"]["mode"], "EARLY")

            res = _submit_rates(coord, "LOT-RET", segments, window, [5])
            self.assertIsNone(res["warning"])  # retracted by fresher, noisier curve
            ledger = coord.get_segment_warnings("LOT-RET")
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[0]["status"], "RETRACTED")

            res = _submit_rates(coord, "LOT-RET", segments, window, [6, 7])
            self.assertTrue(res["committed"])
            self.assertIsNone(res["warning"])  # final curve does not confirm the inflection
            ledger = coord.get_segment_warnings("LOT-RET")
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[0]["status"], "RETRACTED")
        finally:
            coord.close()

    def test_missing_middle_segment_blocks_premature_warning(self) -> None:
        segments, window = _rate_segments((10.0, 12.0, 14.0, 12.0, 10.0))
        coord = PolyCvdCoordinator(":memory:")
        try:
            res = _submit_rates(coord, "LOT-GAP", segments, window, [0, 1, 3, 4])
            self.assertIsNone(res["warning"])  # gap at index 2 breaks curvature contiguity
            self.assertGreaterEqual(res["curve"]["completeness"], 0.75)

            res = _submit_rates(coord, "LOT-GAP", segments, window, [2])
            self.assertTrue(res["committed"])
            self.assertIsNotNone(res["warning"])
            self.assertEqual(res["warning"]["mode"], "FINAL")
            self.assertEqual(res["warning"]["inflection_index"], 2)
        finally:
            coord.close()


class TestRollbackVoiding(unittest.TestCase):
    def test_rollback_voids_unclosed_streams_and_retracts_warnings(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            readings, window = generate_synthetic_readings(30, seed=21, include_faults=False)
            coord.process_lot("LOT-COMMITTED", readings, window, idempotency_key="committed-1")

            warn_segments, warn_window = _craft_inflection_segments()
            _submit_rates(coord, "LOT-WARN", warn_segments, warn_window, [0, 1, 2, 3, 4])
            self.assertIsNotNone(coord.get_segment_state("LOT-WARN")["warnings"][-1])
            self.assertEqual(coord.get_segment_state("LOT-WARN")["warnings"][-1]["status"], "ACTIVE")

            coord.process_segment(
                "LOT-OPEN", "SEG-0", 0, 2, readings[:15], window, idempotency_key="open-0"
            )

            result = coord.rollback_policy(target_revision=1, reason="strategy_revert")
            self.assertEqual(set(result["voided_segment_lots"]), {"LOT-WARN", "LOT-OPEN"})
            self.assertIn("LOT-COMMITTED", result["receipt"].frozen_lots)

            self.assertEqual(coord.get_segment_state("LOT-OPEN")["curve"]["status"], "VOIDED")
            warn_ledger = coord.get_segment_warnings("LOT-WARN")
            self.assertEqual(warn_ledger[-1]["status"], "RETRACTED")
            self.assertIn("stream_voided", warn_ledger[-1]["reason"])

            with self.assertRaises(SegmentStateError):
                coord.process_segment(
                    "LOT-OPEN", "SEG-1", 1, 2, readings[15:], window, idempotency_key="open-1"
                )

            # new streams under the restored policy keep working
            res = coord.process_segment(
                "LOT-NEW", "SEG-0", 0, 1, readings, window, idempotency_key="new-0"
            )
            self.assertTrue(res["committed"])
        finally:
            coord.close()


class TestSegmentHttp(unittest.TestCase):
    def _segment_payload(self, lot_id: str, sidx: int, total: int, readings, key: str) -> bytes:
        body = {
            "lot_id": lot_id,
            "segment_id": f"{lot_id}-SEG-{sidx}",
            "segment_index": sidx,
            "total_segments": total,
            "idempotency_key": key,
            "window": {"window_start_ms": 1000, "window_end_ms": 5000, "late_grace_ms": 200},
            "readings": [
                {
                    "reading_id": f"{lot_id}-R{sidx}-{i}",
                    "furnace_id": f"BJ-0{(i % 3) + 1}",
                    "rod_slot": f"ROD-0{(i % 4) + 1}",
                    "timestamp_ms": 1200 + sidx * 500 + i * 50,
                    "tcs_h2_ratio": 0.16 + 0.01 * i,
                    "rod_temp_c": 1075.0 + i,
                    "current_density": 1.4 + 0.02 * i,
                    "chamber_kpa": 448.0 + i,
                    "deposit_rate_um_hr": 11.0 + 0.25 * i + 0.1 * sidx,
                }
                for i in range(5)
            ],
        }
        _ = readings  # unused; payload is self-contained
        return json.dumps(body).encode("utf-8")

    def test_http_segment_flow_state_and_conflicts(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            lot = "LOT-HTTP-SEG"
            for sidx in (1, 0, 2):  # out of order
                code, res = dispatch_request(
                    coord, "POST", "/api/v1/cvd/segments", self._segment_payload(lot, sidx, 3, None, f"hk-{sidx}")
                )
                self.assertEqual(code, 200)
            self.assertTrue(res["committed"])
            self.assertEqual(res["commit"]["revision"], 2)

            code_s, state = dispatch_request(coord, "GET", f"/api/v1/cvd/segments/state?lot_id={lot}")
            self.assertEqual(code_s, 200)
            self.assertEqual(state["curve"]["status"], "CLOSED")
            self.assertEqual(state["curve"]["applied_segments"], 3)

            code_d, dup = dispatch_request(
                coord, "POST", "/api/v1/cvd/segments", self._segment_payload(lot, 0, 3, None, "hk-0")
            )
            self.assertEqual(code_d, 200)
            self.assertTrue(dup["deduplicated"])

            conflict_body = json.loads(self._segment_payload(lot, 9, 3, None, "hk-0"))
            code_c, err = dispatch_request(coord, "POST", "/api/v1/cvd/segments", json.dumps(conflict_body).encode("utf-8"))
            self.assertEqual(code_c, 409)

            code_m, miss = dispatch_request(coord, "GET", "/api/v1/cvd/segments/state?lot_id=NOPE")
            self.assertEqual(code_m, 404)

            code_l, listing = dispatch_request(coord, "GET", "/api/v1/cvd/segments/state")
            self.assertEqual(code_l, 200)
            self.assertTrue(any(s["lot_id"] == lot for s in listing["streams"]))

            code_r, routes = dispatch_request(coord, "GET", "/routes")
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/cvd/segments", paths)
            self.assertIn("/api/v1/cvd/segments/state", paths)
        finally:
            coord.close()

    def test_http_rollback_reports_voided_segment_lots(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            dispatch_request(coord, "POST", "/api/v1/cvd/segments", self._segment_payload("LOT-V", 0, 2, None, "vk-0"))
            code, res = dispatch_request(
                coord,
                "POST",
                "/api/v1/cvd/policies/rollback",
                json.dumps({"target_revision": 1, "reason": "http_void"}).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertIn("LOT-V", res["voided_segment_lots"])
        finally:
            coord.close()


class TestSegmentBenchAndCli(unittest.TestCase):
    def test_segment_bench_parity_time_and_memory(self) -> None:
        suite = RodBenchReplaySuite()
        metrics = suite.run_segment_bench(items=1000, num_segments=20, seed=11)
        self.assertTrue(metrics.curve_match)
        self.assertLessEqual(metrics.parity_max_diff, 1e-11)
        self.assertEqual(metrics.committed_valid_samples, 1000)
        self.assertGreater(metrics.duplicate_submissions, 0)
        self.assertGreater(metrics.items_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)
        self.assertLess(metrics.linear_scaling_ratio, 6.0)

    def test_cli_segment_replay_and_bench(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["segment-replay", "--items", "120", "--segments", "6", "--seed", "3"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["parity_passed"])
        self.assertEqual(payload["parity_max_diff"], 0.0)
        self.assertTrue(payload["warning_ledger"])
        self.assertEqual(payload["warning_ledger"][-1]["mode"], "FINAL")
        self.assertIn("LOT-SEG-OPEN", payload["rollback_voided_lots"])
        self.assertEqual(payload["voided_stream_status"], "VOIDED")

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            code2 = cli_main(["segment-bench", "--items", "400", "--segments", "8"])
        self.assertEqual(code2, 0)
        bench = json.loads(buf2.getvalue())
        self.assertTrue(bench["curve_match"])


if __name__ == "__main__":
    unittest.main()
