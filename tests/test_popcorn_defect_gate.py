import unittest

from poly_cvd_deposit.cvd_version_wal import PolicySnapshot
from poly_cvd_deposit.deposition_accum import GradientCommitCandidate
from poly_cvd_deposit.popcorn_defect_gate import PopcornDefectGate
from poly_cvd_deposit.rod_canonical_agg import CanonicalAggResult, FurnaceShardSummary


def _policy(revision: int = 1, status: str = "ACTIVE") -> PolicySnapshot:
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


def _shard(fid: str, mean_rate: float, std: float = 0.4) -> FurnaceShardSummary:
    return FurnaceShardSummary(
        furnace_id=fid,
        sample_count=5,
        total_weight=5.0,
        weighted_rate_sum=5.0 * mean_rate,
        mean_deposit_rate=mean_rate,
        rate_anchor=mean_rate,
        rate_shifted_m2=5.0 * std * std,
        rate_std=std,
        weighted_feature_sums=(0.0, 0.0, 0.0, 0.0),
        mean_features=(0.0, 0.0, 0.0, 0.0),
    )


def _agg(shards: tuple[FurnaceShardSummary, ...], revision: int = 1) -> CanonicalAggResult:
    return CanonicalAggResult(
        lot_id="LOT-G",
        policy_version="cvd-v1.0",
        revision=revision,
        total_samples=sum(s.sample_count for s in shards),
        total_weight=sum(s.total_weight for s in shards),
        global_weighted_rate_sum=sum(s.weighted_rate_sum for s in shards),
        global_mean_rate=12.0,
        global_rate_std=1.0,
        global_mean_features=(0.0, 0.0, 0.0, 0.0),
        furnace_shards=shards,
        ordered_digest="abc123",
    )


def _cand(revision: int = 1, valid_samples: int = 10, weights: tuple[float, ...] = (0.41, 0.3, -0.2, 0.1)) -> GradientCommitCandidate:
    return GradientCommitCandidate(
        lot_id="LOT-G",
        policy_version="cvd-v1.0",
        revision=revision,
        valid_samples=valid_samples,
        effective_weight_sum=float(valid_samples),
        effective_lr=0.08,
        grad_norm_before_clip=0.4,
        grad_norm_after_clip=0.4,
        clipped=False,
        mean_squared_error=0.1,
        weights_before=(0.4, 0.3, -0.2, 0.1),
        bias_before=0.25,
        weights_after=weights,
        bias_after=0.28,
        step_increment=1 if valid_samples > 0 else 0,
    )


class TestPopcornDefectGate(unittest.TestCase):
    def test_popcorn_nodule_shard_quarantined_while_long_tail_downweighted(self) -> None:
        gate = PopcornDefectGate()
        pol = _policy()
        shards = (
            _shard("BJ-01", 11.0),
            _shard("BJ-02", 11.4),
            _shard("BJ-03", 11.2),
            _shard("BJ-04", 13.6),   # long-tail elevated deposition
            _shard("BJ-05", 85.0),   # popcorn nodule extreme spike
        )
        plan = gate.evaluate_shards(_agg(shards), pol)
        by_id = {a.furnace_id: a for a in plan.assessments}
        self.assertEqual(by_id["BJ-05"].action, "QUARANTINED")
        self.assertEqual(plan.shard_factors["BJ-05"], 0.0)
        self.assertEqual(by_id["BJ-04"].action, "DOWNWEIGHTED")
        self.assertGreater(plan.shard_factors["BJ-04"], 0.0)
        self.assertLess(plan.shard_factors["BJ-04"], 1.0)
        self.assertEqual(by_id["BJ-01"].action, "ACCEPTED")

    def test_stale_version_freezes_commit(self) -> None:
        gate = PopcornDefectGate()
        plan = gate.evaluate_shards(_agg((_shard("BJ-01", 11.0),), revision=1), _policy(revision=1))
        cand = _cand(revision=1)
        active_newer = _policy(revision=3)
        verdict = gate.verify_commit_gate(cand, plan, active_newer)
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.decision, "FROZEN_REJECTED")

    def test_out_of_physical_bounds_rate_quarantined(self) -> None:
        gate = PopcornDefectGate(max_physical_rate_um_hr=500.0)
        pol = _policy()
        plan = gate.evaluate_shards(_agg((_shard("BJ-01", 11.0), _shard("BJ-BAD", 650.0))), pol)
        self.assertEqual(plan.shard_factors["BJ-BAD"], 0.0)
        self.assertEqual(plan.quarantined_count, 1)

    def test_non_finite_parameter_update_blocked(self) -> None:
        gate = PopcornDefectGate()
        pol = _policy()
        plan = gate.evaluate_shards(_agg((_shard("BJ-01", 11.0),)), pol)
        bad_cand = _cand(weights=(float("nan"), 0.3, -0.2, 0.1))
        verdict = gate.verify_commit_gate(bad_cand, plan, pol)
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.decision, "NON_FINITE_BLOCKED")

    def test_no_valid_data_returns_zero_step_hold(self) -> None:
        gate = PopcornDefectGate()
        pol = _policy()
        plan = gate.evaluate_shards(_agg(tuple()), pol)
        empty_cand = _cand(valid_samples=0)
        verdict = gate.verify_commit_gate(empty_cand, plan, pol)
        self.assertTrue(verdict.allowed)
        self.assertEqual(verdict.decision, "NO_VALID_DATA_HOLD")

    def test_nominal_shards_receive_commit_approved(self) -> None:
        gate = PopcornDefectGate()
        pol = _policy()
        shards = (_shard("BJ-01", 11.1), _shard("BJ-02", 11.3), _shard("BJ-03", 11.2))
        plan = gate.evaluate_shards(_agg(shards), pol)
        verdict = gate.verify_commit_gate(_cand(), plan, pol)
        self.assertTrue(verdict.allowed)
        self.assertEqual(verdict.decision, "COMMIT_APPROVED")


if __name__ == "__main__":
    unittest.main()
