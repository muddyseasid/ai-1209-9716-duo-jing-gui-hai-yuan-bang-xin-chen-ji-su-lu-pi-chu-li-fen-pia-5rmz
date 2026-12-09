import unittest

from poly_cvd_deposit.belljar_lot_in import (
    BelljarLotIngestor,
    InvalidReadingError,
    RodSensorReading,
    WindowSpec,
)


def _reading(
    rid: str,
    ts: int,
    furnace: str = "BJ-01",
    slot: str = "ROD-01",
    weight: float = 1.0,
    is_padding: bool = False,
) -> RodSensorReading:
    return RodSensorReading(
        reading_id=rid,
        furnace_id=furnace,
        rod_slot=slot,
        timestamp_ms=ts,
        tcs_h2_ratio=0.18,
        rod_temp_c=1080.0,
        current_density=1.45,
        chamber_kpa=450.0,
        deposit_rate_um_hr=11.4,
        sample_weight=weight,
        is_padding=is_padding,
    )


class TestBelljarLotIn(unittest.TestCase):
    def test_future_window_leakage_is_blocked(self) -> None:
        ing = BelljarLotIngestor(default_batch_size=4)
        win = WindowSpec(window_start_ms=1000, window_end_ms=2000, late_grace_ms=200)
        readings = [
            _reading("R1", 1500),
            _reading("R_FUTURE", 2001),
            _reading("R_EDGE", 2000),
        ]
        res = ing.ingest_and_slice("LOT-1", readings, win, batch_size=4, pad_to_batch=False)
        self.assertEqual(res.reject_stats.future_rejected, 1)
        self.assertEqual(res.reject_stats.accepted_valid, 2)
        kept_ids = [r.reading_id for sl in res.slices for r in sl.readings]
        self.assertEqual(kept_ids, ["R1", "R_EDGE"])

    def test_expired_late_sample_rejected(self) -> None:
        ing = BelljarLotIngestor(default_batch_size=4)
        win = WindowSpec(window_start_ms=1000, window_end_ms=2000, late_grace_ms=150)
        readings = [
            _reading("R_TOO_OLD", 849),
            _reading("R_IN_GRACE", 850),
            _reading("R_NOW", 1200),
        ]
        accepted, stats = ing.gate_window(readings, win)
        self.assertEqual(stats.expired_rejected, 1)
        self.assertEqual(stats.accepted_valid, 2)
        self.assertEqual([r.reading_id for r in accepted], ["R_IN_GRACE", "R_NOW"])

    def test_late_grace_window_accepts_bounded_arrivals(self) -> None:
        ing = BelljarLotIngestor()
        win = WindowSpec(window_start_ms=5000, window_end_ms=6000, late_grace_ms=500)
        readings = [_reading("R1", 4500), _reading("R2", 5000), _reading("R3", 6000)]
        accepted, stats = ing.gate_window(readings, win)
        self.assertEqual(len(accepted), 3)
        self.assertEqual(stats.expired_rejected, 0)
        self.assertEqual(stats.future_rejected, 0)

    def test_micro_batch_slicing_pads_tail_with_zero_weight(self) -> None:
        ing = BelljarLotIngestor(default_batch_size=4)
        win = WindowSpec(window_start_ms=1000, window_end_ms=2000)
        readings = [_reading(f"R{i}", 1000 + i * 10) for i in range(5)]
        res = ing.ingest_and_slice("LOT-PAD", readings, win, batch_size=4, pad_to_batch=True)
        self.assertEqual(len(res.slices), 2)
        self.assertEqual(res.slices[0].valid_count, 4)
        self.assertEqual(res.slices[0].padding_count, 0)
        self.assertEqual(res.slices[1].valid_count, 1)
        self.assertEqual(res.slices[1].padding_count, 3)
        for pad in res.slices[1].readings[1:]:
            self.assertTrue(pad.is_padding)
            self.assertEqual(pad.sample_weight, 0.0)

    def test_partition_by_furnace_excludes_padding_slots(self) -> None:
        ing = BelljarLotIngestor()
        win = WindowSpec(window_start_ms=1000, window_end_ms=2000)
        readings = [
            _reading("R1", 1100, furnace="BJ-01"),
            _reading("R2", 1200, furnace="BJ-02"),
            _reading("PAD", 1300, furnace="BJ-01", weight=0.0, is_padding=True),
        ]
        shards, stats = ing.partition_by_furnace(readings, win)
        self.assertEqual(stats.accepted_padding, 1)
        self.assertEqual(sorted(shards.keys()), ["BJ-01", "BJ-02"])
        self.assertEqual(len(shards["BJ-01"]), 1)

    def test_invalid_window_or_negative_weight_raises(self) -> None:
        with self.assertRaises(InvalidReadingError):
            WindowSpec(window_start_ms=2000, window_end_ms=1000)
        ing = BelljarLotIngestor()
        win = WindowSpec(window_start_ms=1000, window_end_ms=2000)
        with self.assertRaises(InvalidReadingError):
            ing.gate_window(
                [
                    {
                        "reading_id": "BAD",
                        "furnace_id": "BJ-01",
                        "rod_slot": "ROD-01",
                        "timestamp_ms": 1200,
                        "tcs_h2_ratio": 0.2,
                        "rod_temp_c": 1080.0,
                        "current_density": 1.4,
                        "chamber_kpa": 450.0,
                        "deposit_rate_um_hr": 11.0,
                        "sample_weight": -1.0,
                    }
                ],
                win,
            )


if __name__ == "__main__":
    unittest.main()
