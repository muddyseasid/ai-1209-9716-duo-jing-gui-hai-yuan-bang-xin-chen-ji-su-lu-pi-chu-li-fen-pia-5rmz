import math
import unittest

from poly_cvd_deposit.belljar_lot_in import MicroBatchSlice, RodSensorReading
from poly_cvd_deposit.cvd_version_wal import PolicySnapshot
from poly_cvd_deposit.trichloro_norm import NormVersionError, TrichloroNormalizer


def _policy(status: str = "ACTIVE", revision: int = 1) -> PolicySnapshot:
    return PolicySnapshot(
        policy_version="cvd-v1.0",
        revision=revision,
        status=status,
        weights=(0.4, 0.3, -0.2, 0.1),
        bias=0.25,
        step_count=0,
        learning_rate=0.08,
        lr_decay_gamma=0.96,
        l2_regularization=0.002,
        gradient_clip_norm=2.5,
        popcorn_z_quarantine=4.5,
        popcorn_z_attenuate=2.4,
        long_tail_floor_weight=0.35,
        min_scale_floor=1e-6,
    )


def _sample(
    rid: str,
    furnace: str = "BJ-01",
    tcs: float = 0.2,
    temp: float = 1080.0,
    curr: float = 1.5,
    kpa: float = 450.0,
    rate: float = 11.0,
    weight: float = 1.0,
    is_padding: bool = False,
) -> RodSensorReading:
    return RodSensorReading(
        reading_id=rid,
        furnace_id=furnace,
        rod_slot="ROD-01",
        timestamp_ms=1000,
        tcs_h2_ratio=tcs,
        rod_temp_c=temp,
        current_density=curr,
        chamber_kpa=kpa,
        deposit_rate_um_hr=rate,
        sample_weight=weight,
        is_padding=is_padding,
    )


class TestTrichloroNorm(unittest.TestCase):
    def test_shifted_stats_resist_large_offset_cancellation(self) -> None:
        norm = TrichloroNormalizer()
        pol = _policy()
        offset = 1e9
        readings = [
            _sample("R1", temp=offset + 1.0),
            _sample("R2", temp=offset + 2.0),
            _sample("R3", temp=offset + 3.0),
        ]
        moments, _, _ = norm.compute_moments(readings, pol)
        self.assertAlmostEqual(moments.means[1], offset + 2.0, places=4)
        self.assertAlmostEqual(moments.variances[1], 2.0 / 3.0, places=9)

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        norm = TrichloroNormalizer()
        pol = _policy()
        readings = [
            _sample("R1", tcs=0.18, temp=1080.0, curr=1.5, kpa=450.0),
            _sample("R2", tcs=0.22, temp=1080.0, curr=1.5, kpa=450.0),
        ]
        sl = MicroBatchSlice(slice_index=0, lot_id="LOT-ZV", readings=tuple(readings), valid_count=2, padding_count=0)
        batch = norm.normalize_slices("LOT-ZV", [sl], pol)
        self.assertIn(1, batch.moments.zero_variance_dims)
        self.assertEqual(batch.moments.scales[1], pol.min_scale_floor)
        for s in batch.samples:
            self.assertTrue(all(math.isfinite(x) for x in s.features))
            self.assertEqual(s.features[1], 0.0)

    def test_missing_sentinel_and_non_finite_isolated(self) -> None:
        norm = TrichloroNormalizer()
        pol = _policy()
        readings = [
            _sample("R1", tcs=0.16, temp=1075.0),
            _sample("R2", tcs=0.24, temp=1085.0),
            _sample("SENT", tcs=-9999.0, temp=1080.0),
            _sample("NAN", tcs=0.20, temp=float("nan")),
            _sample("INF", tcs=0.20, temp=float("inf")),
        ]
        sl = MicroBatchSlice(slice_index=0, lot_id="LOT-ISO", readings=tuple(readings), valid_count=5, padding_count=0)
        batch = norm.normalize_slices("LOT-ISO", [sl], pol)
        self.assertEqual(batch.isolation.valid_count, 2)
        self.assertEqual(batch.isolation.sentinel_isolated, 1)
        self.assertEqual(batch.isolation.non_finite_isolated, 2)
        self.assertAlmostEqual(batch.moments.means[0], 0.20, places=12)

    def test_padding_slots_have_zero_contribution(self) -> None:
        norm = TrichloroNormalizer()
        pol = _policy()
        base = [_sample("R1", tcs=0.16, temp=1070.0), _sample("R2", tcs=0.24, temp=1090.0)]
        padded = base + [
            _sample("PAD1", tcs=500.0, temp=9000.0, weight=0.0, is_padding=True),
            _sample("PAD2", tcs=-500.0, temp=-900.0, weight=0.0, is_padding=True),
        ]
        m_base, _, _ = norm.compute_moments(base, pol)
        m_pad, _, iso = norm.compute_moments(padded, pol)
        self.assertEqual(iso.padding_masked, 2)
        self.assertEqual(m_base.means, m_pad.means)
        self.assertEqual(m_base.variances, m_pad.variances)

    def test_merge_shard_moments_matches_global_moments(self) -> None:
        norm = TrichloroNormalizer()
        pol = _policy()
        s1 = [_sample("A1", furnace="BJ-01", tcs=0.15, temp=1072.0, weight=1.0), _sample("A2", furnace="BJ-01", tcs=0.21, temp=1084.0, weight=1.5)]
        s2 = [_sample("B1", furnace="BJ-02", tcs=0.19, temp=1078.0, weight=2.0), _sample("B2", furnace="BJ-02", tcs=0.25, temp=1091.0, weight=1.0)]
        global_m, _, _ = norm.compute_moments(s1 + s2, pol)
        m1, _, _ = norm.compute_moments(s1, pol)
        m2, _, _ = norm.compute_moments(s2, pol)
        merged_m = norm.merge_shard_moments([m1, m2], pol)
        for a, b in zip(global_m.means, merged_m.means):
            self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(global_m.variances, merged_m.variances):
            self.assertAlmostEqual(a, b, places=12)

    def test_inactive_policy_rejected_during_normalization(self) -> None:
        norm = TrichloroNormalizer()
        pol = _policy(status="ROLLED_BACK", revision=2)
        with self.assertRaises(NormVersionError):
            norm.compute_moments([_sample("R1")], pol)


if __name__ == "__main__":
    unittest.main()
