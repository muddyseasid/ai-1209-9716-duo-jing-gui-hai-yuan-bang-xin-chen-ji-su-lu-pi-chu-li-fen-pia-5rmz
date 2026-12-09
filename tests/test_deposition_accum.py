import math
import unittest

from poly_cvd_deposit.cvd_version_wal import PolicySnapshot
from poly_cvd_deposit.deposition_accum import AccumVersionError, DepositionGradientAccumulator
from poly_cvd_deposit.trichloro_norm import NormalizedRodSample


def _policy(
    step_count: int = 0,
    lr: float = 0.1,
    gamma: float = 0.5,
    clip_norm: float = 10.0,
    revision: int = 1,
    status: str = "ACTIVE",
) -> PolicySnapshot:
    return PolicySnapshot(
        policy_version="cvd-v1.0",
        revision=revision,
        status=status,
        weights=(0.4, 0.3, -0.2, 0.1),
        bias=0.25,
        step_count=step_count,
        learning_rate=lr,
        lr_decay_gamma=gamma,
        l2_regularization=0.002,
        gradient_clip_norm=clip_norm,
        popcorn_z_quarantine=4.5,
        popcorn_z_attenuate=2.4,
        long_tail_floor_weight=0.35,
        min_scale_floor=1e-6,
    )


def _nsample(
    rid: str,
    feats: tuple[float, float, float, float],
    rate: float,
    weight: float = 1.0,
    is_padding: bool = False,
    revision: int = 1,
    furnace: str = "BJ-01",
) -> NormalizedRodSample:
    return NormalizedRodSample(
        reading_id=rid,
        furnace_id=furnace,
        rod_slot="ROD-01",
        timestamp_ms=1000,
        features=feats,
        deposit_rate_um_hr=rate,
        sample_weight=weight,
        is_padding=is_padding,
        policy_version="cvd-v1.0",
        revision=revision,
    )


class TestDepositionAccum(unittest.TestCase):
    def test_micro_batch_matches_full_batch_gradient_update(self) -> None:
        acc = DepositionGradientAccumulator()
        pol = _policy(lr=0.08, gamma=0.96, clip_norm=5.0)
        samples = [
            _nsample(f"R{i}", (0.2 * i, -0.1 * i, 0.05 * i, -0.3), 10.0 + 0.4 * i, weight=1.0 + 0.25 * (i % 2))
            for i in range(10)
        ]

        full_state = acc.init_state(pol)
        full_state = acc.accumulate_micro_batch(full_state, samples, pol)
        full_cand = acc.finalize_lot("LOT-FULL", full_state, pol)

        micro_state = acc.init_state(pol)
        for i in range(0, len(samples), 3):
            micro_state = acc.accumulate_micro_batch(micro_state, samples[i : i + 3], pol)
        micro_cand = acc.finalize_lot("LOT-MICRO", micro_state, pol)

        for w1, w2 in zip(full_cand.weights_after, micro_cand.weights_after):
            self.assertAlmostEqual(w1, w2, places=13)
        self.assertAlmostEqual(full_cand.bias_after, micro_cand.bias_after, places=13)

    def test_all_padding_batch_produces_zero_update(self) -> None:
        acc = DepositionGradientAccumulator()
        pol = _policy()
        pads = [
            _nsample("P1", (1.0, 2.0, 3.0, 4.0), 99.0, weight=0.0, is_padding=True),
            _nsample("P2", (-1.0, -2.0, -3.0, -4.0), 88.0, weight=0.0, is_padding=True),
        ]
        st = acc.init_state(pol)
        st = acc.accumulate_micro_batch(st, pads, pol)
        cand = acc.finalize_lot("LOT-PAD", st, pol)
        self.assertEqual(cand.valid_samples, 0)
        self.assertEqual(cand.step_increment, 0)
        self.assertEqual(cand.weights_after, pol.weights)
        self.assertEqual(cand.bias_after, pol.bias)

    def test_gradient_clipping_caps_large_update_norm(self) -> None:
        acc = DepositionGradientAccumulator()
        pol = _policy(clip_norm=0.5)
        samples = [_nsample("R1", (3.0, 4.0, -2.0, 1.5), 120.0)]
        st = acc.accumulate_micro_batch(acc.init_state(pol), samples, pol)
        cand = acc.finalize_lot("LOT-CLIP", st, pol)
        self.assertTrue(cand.clipped)
        self.assertGreater(cand.grad_norm_before_clip, 0.5)
        self.assertAlmostEqual(cand.grad_norm_after_clip, 0.5, places=12)

    def test_learning_rate_decay_schedule_scales_with_step_count(self) -> None:
        acc = DepositionGradientAccumulator()
        p0 = _policy(step_count=0, lr=0.1, gamma=0.5, clip_norm=50.0)
        p2 = _policy(step_count=2, lr=0.1, gamma=0.5, clip_norm=50.0)
        samples = [_nsample("R1", (1.0, 0.5, -0.5, 0.2), 12.0)]

        c0 = acc.finalize_lot("L0", acc.accumulate_micro_batch(acc.init_state(p0), samples, p0), p0)
        c2 = acc.finalize_lot("L2", acc.accumulate_micro_batch(acc.init_state(p2), samples, p2), p2)
        delta0 = abs(c0.bias_after - p0.bias)
        delta2 = abs(c2.bias_after - p2.bias)
        self.assertAlmostEqual(delta2 / delta0, 0.25, places=12)

    def test_merge_shard_states_matches_single_pass_accumulation(self) -> None:
        acc = DepositionGradientAccumulator()
        pol = _policy()
        s1 = [_nsample("A1", (0.2, 0.1, 0.0, -0.1), 11.2, furnace="BJ-01")]
        s2 = [_nsample("B1", (-0.3, 0.4, 0.2, 0.1), 12.6, furnace="BJ-02")]

        st_all = acc.accumulate_micro_batch(acc.init_state(pol), s1 + s2, pol)
        st1 = acc.accumulate_micro_batch(acc.init_state(pol), s1, pol)
        st2 = acc.accumulate_micro_batch(acc.init_state(pol), s2, pol)
        st_merged = acc.merge_states([st1, st2], pol)

        c_all = acc.finalize_lot("LOT-ALL", st_all, pol)
        c_merged = acc.finalize_lot("LOT-MERGED", st_merged, pol)
        self.assertTrue(all(math.isclose(a, b, abs_tol=1e-13) for a, b in zip(c_all.weights_after, c_merged.weights_after)))
        self.assertAlmostEqual(c_all.bias_after, c_merged.bias_after, places=13)

    def test_stale_policy_version_state_rejected(self) -> None:
        acc = DepositionGradientAccumulator()
        p1 = _policy(revision=1)
        p2 = _policy(revision=2)
        st = acc.init_state(p1)
        with self.assertRaises(AccumVersionError):
            acc.accumulate_micro_batch(st, [_nsample("R1", (0.1, 0.1, 0.1, 0.1), 11.0, revision=2)], p2)


if __name__ == "__main__":
    unittest.main()
