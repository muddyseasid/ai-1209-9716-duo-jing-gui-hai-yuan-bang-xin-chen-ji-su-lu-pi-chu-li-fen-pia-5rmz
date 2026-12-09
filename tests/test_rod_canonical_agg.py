import random
import unittest

from poly_cvd_deposit.cvd_version_wal import PolicySnapshot
from poly_cvd_deposit.rod_canonical_agg import AggVersionMismatchError, RodCanonicalAggregator
from poly_cvd_deposit.trichloro_norm import NormalizedRodSample


def _policy(version: str = "cvd-v1.0", revision: int = 1, status: str = "ACTIVE") -> PolicySnapshot:
    return PolicySnapshot(
        policy_version=version,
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


def _nsample(
    rid: str,
    furnace: str,
    rate: float,
    weight: float = 1.0,
    ts: int = 1000,
    is_padding: bool = False,
    version: str = "cvd-v1.0",
    revision: int = 1,
) -> NormalizedRodSample:
    return NormalizedRodSample(
        reading_id=rid,
        furnace_id=furnace,
        rod_slot="ROD-01",
        timestamp_ms=ts,
        features=(0.1, -0.2, 0.3, -0.1),
        deposit_rate_um_hr=rate,
        sample_weight=weight,
        is_padding=is_padding,
        policy_version=version,
        revision=revision,
    )


class TestRodCanonicalAgg(unittest.TestCase):
    def test_compensated_accumulator_avoids_large_offset_loss(self) -> None:
        agg = RodCanonicalAggregator()
        pol = _policy()
        samples = [
            _nsample("R0", "BJ-01", 1e16, weight=1.0, ts=1000),
            _nsample("R1", "BJ-01", 1.0, weight=1.0, ts=1001),
            _nsample("R2", "BJ-01", 2.0, weight=1.0, ts=1002),
            _nsample("R3", "BJ-01", -1e16, weight=1.0, ts=1003),
        ]
        res = agg.aggregate_batch("LOT-COMP", samples, pol)
        self.assertAlmostEqual(res.global_weighted_rate_sum, 3.0, places=9)
        self.assertAlmostEqual(res.global_mean_rate, 0.75, places=9)

    def test_permutation_and_shard_merge_invariance(self) -> None:
        agg = RodCanonicalAggregator()
        pol = _policy()
        samples = [
            _nsample(f"R{i}", f"BJ-0{(i % 3) + 1}", 10.0 + i * 0.37, weight=1.0 + (i % 2) * 0.5, ts=1000 + i)
            for i in range(18)
        ]
        shuffled = list(samples)
        random.Random(7).shuffle(shuffled)

        res_orig = agg.aggregate_batch("LOT-PERM", samples, pol)
        res_shuf = agg.aggregate_batch("LOT-PERM", shuffled, pol)
        partials = [
            agg.aggregate_shard_partial(fid, shuffled, pol)
            for fid in ("BJ-03", "BJ-01", "BJ-02")
        ]
        res_merged = agg.merge_partials("LOT-PERM", [p for p in partials if p is not None], pol)

        self.assertAlmostEqual(res_orig.global_mean_rate, res_shuf.global_mean_rate, places=13)
        self.assertAlmostEqual(res_orig.global_mean_rate, res_merged.global_mean_rate, places=13)
        self.assertEqual(res_orig.ordered_digest, res_shuf.ordered_digest)

    def test_multi_belljar_shard_weight_normalization_avoids_unweighted_mean(self) -> None:
        agg = RodCanonicalAggregator()
        pol = _policy()
        samples = [
            _nsample("A1", "BJ-01", 10.0, weight=1.0, ts=1000),
            _nsample("B1", "BJ-02", 20.0, weight=1.0, ts=1001),
            _nsample("B2", "BJ-02", 20.0, weight=1.0, ts=1002),
            _nsample("B3", "BJ-02", 20.0, weight=1.0, ts=1003),
        ]
        res = agg.aggregate_batch("LOT-W", samples, pol)
        self.assertAlmostEqual(res.global_mean_rate, 17.5, places=12)

    def test_padding_ignored_in_canonical_aggregation(self) -> None:
        agg = RodCanonicalAggregator()
        pol = _policy()
        samples = [
            _nsample("A1", "BJ-01", 12.0, weight=1.0),
            _nsample("PAD", "BJ-99", 9999.0, weight=0.0, is_padding=True),
        ]
        res = agg.aggregate_batch("LOT-PAD", samples, pol)
        self.assertEqual(res.total_samples, 1)
        self.assertEqual(len(res.furnace_shards), 1)
        self.assertAlmostEqual(res.global_mean_rate, 12.0, places=12)

    def test_mismatched_sample_policy_version_rejected(self) -> None:
        agg = RodCanonicalAggregator()
        pol = _policy(version="cvd-v2.0", revision=3)
        stale = _nsample("A1", "BJ-01", 11.0, version="cvd-v1.0", revision=1)
        with self.assertRaises(AggVersionMismatchError):
            agg.aggregate_batch("LOT-STALE", [stale], pol)

    def test_canonical_digest_stable_under_shuffled_input(self) -> None:
        agg = RodCanonicalAggregator()
        pol = _policy()
        s = [_nsample(f"K{i}", "BJ-01", 11.0 + i * 0.1, ts=2000 - i) for i in range(6)]
        r1 = agg.aggregate_batch("LOT-DIG", s, pol)
        r2 = agg.aggregate_batch("LOT-DIG", list(reversed(s)), pol)
        self.assertEqual(r1.ordered_digest, r2.ordered_digest)


if __name__ == "__main__":
    unittest.main()
