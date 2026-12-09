from __future__ import annotations

import math
from statistics import median

from poly_cvd_deposit.cvd_version_wal.contracts import PolicySnapshot
from poly_cvd_deposit.deposition_accum.contracts import GradientCommitCandidate
from poly_cvd_deposit.rod_canonical_agg.contracts import CanonicalAggResult

from .contracts import GateVerdict, ShardAnomalyAssessment, ShardGatePlan


class PopcornDefectGate:
    """Isolates popcorn-nodule outlier shards, attenuates long-tail rods, and enforces commit version parity."""

    def __init__(self, max_physical_rate_um_hr: float = 500.0, min_spread_floor: float = 0.5) -> None:
        self._max_physical_rate = float(max_physical_rate_um_hr)
        self._min_spread_floor = float(min_spread_floor)

    def evaluate_shards(
        self,
        agg: CanonicalAggResult,
        policy: PolicySnapshot,
    ) -> ShardGatePlan:
        shards = agg.furnace_shards
        if not shards:
            return ShardGatePlan(
                lot_id=agg.lot_id,
                policy_version=agg.policy_version,
                revision=agg.revision,
                median_rate=0.0,
                robust_spread=self._min_spread_floor,
                assessments=tuple(),
                shard_factors={},
                quarantined_count=0,
                downweighted_count=0,
            )

        rates = [s.mean_deposit_rate for s in shards]
        med_rate = float(median(rates))
        abs_devs = [abs(r - med_rate) for r in rates]
        mad_scale = float(median(abs_devs)) * 1.4826
        non_extreme_devs = sorted(abs_devs)[: max(1, len(abs_devs) - 1)]
        trimmed_spread = (sum(non_extreme_devs) / len(non_extreme_devs)) if non_extreme_devs else 0.0
        spread = max(mad_scale, trimmed_spread * 1.25, self._min_spread_floor)

        assessments: list[ShardAnomalyAssessment] = []
        shard_factors: dict[str, float] = {}
        quarantined_cnt = 0
        downweighted_cnt = 0

        for shard in shards:
            rate = shard.mean_deposit_rate
            if not math.isfinite(rate) or rate <= 0.0 or rate > self._max_physical_rate:
                z_score = float("inf") if not math.isfinite(rate) else abs(rate - med_rate) / spread
                assessments.append(
                    ShardAnomalyAssessment(
                        furnace_id=shard.furnace_id,
                        mean_deposit_rate=rate,
                        deviation_z=z_score,
                        action="QUARANTINED",
                        weight_factor=0.0,
                        reason="out_of_physical_cvd_rate_bounds",
                    )
                )
                shard_factors[shard.furnace_id] = 0.0
                quarantined_cnt += 1
                continue

            if len(shards) < 3:
                assessments.append(
                    ShardAnomalyAssessment(
                        furnace_id=shard.furnace_id,
                        mean_deposit_rate=rate,
                        deviation_z=0.0,
                        action="ACCEPTED",
                        weight_factor=1.0,
                        reason="accepted_small_furnace_pool",
                    )
                )
                shard_factors[shard.furnace_id] = 1.0
                continue

            z_score = abs(rate - med_rate) / spread
            if z_score >= policy.popcorn_z_quarantine:
                assessments.append(
                    ShardAnomalyAssessment(
                        furnace_id=shard.furnace_id,
                        mean_deposit_rate=rate,
                        deviation_z=z_score,
                        action="QUARANTINED",
                        weight_factor=0.0,
                        reason="popcorn_nodule_spike_quarantined",
                    )
                )
                shard_factors[shard.furnace_id] = 0.0
                quarantined_cnt += 1
            elif z_score >= policy.popcorn_z_attenuate:
                factor = max(policy.long_tail_floor_weight, policy.popcorn_z_attenuate / z_score)
                assessments.append(
                    ShardAnomalyAssessment(
                        furnace_id=shard.furnace_id,
                        mean_deposit_rate=rate,
                        deviation_z=z_score,
                        action="DOWNWEIGHTED",
                        weight_factor=factor,
                        reason="high_growth_long_tail_preserved_attenuated",
                    )
                )
                shard_factors[shard.furnace_id] = factor
                downweighted_cnt += 1
            else:
                assessments.append(
                    ShardAnomalyAssessment(
                        furnace_id=shard.furnace_id,
                        mean_deposit_rate=rate,
                        deviation_z=z_score,
                        action="ACCEPTED",
                        weight_factor=1.0,
                        reason="nominal_growth_profile",
                    )
                )
                shard_factors[shard.furnace_id] = 1.0

        return ShardGatePlan(
            lot_id=agg.lot_id,
            policy_version=agg.policy_version,
            revision=agg.revision,
            median_rate=med_rate,
            robust_spread=spread,
            assessments=tuple(assessments),
            shard_factors=shard_factors,
            quarantined_count=quarantined_cnt,
            downweighted_count=downweighted_cnt,
        )

    def verify_commit_gate(
        self,
        candidate: GradientCommitCandidate,
        shard_plan: ShardGatePlan,
        active_policy: PolicySnapshot,
    ) -> GateVerdict:
        quarantined = tuple(a.furnace_id for a in shard_plan.assessments if a.action == "QUARANTINED")
        downweighted = tuple(a.furnace_id for a in shard_plan.assessments if a.action == "DOWNWEIGHTED")

        if active_policy.status != "ACTIVE":
            return GateVerdict(
                lot_id=candidate.lot_id,
                decision="FROZEN_REJECTED",
                allowed=False,
                policy_version=candidate.policy_version,
                revision=candidate.revision,
                quarantined_shards=quarantined,
                downweighted_shards=downweighted,
                reason=f"active_policy_status_{active_policy.status.lower()}",
            )

        if (
            candidate.policy_version != active_policy.policy_version
            or candidate.revision != active_policy.revision
            or shard_plan.policy_version != active_policy.policy_version
            or shard_plan.revision != active_policy.revision
        ):
            return GateVerdict(
                lot_id=candidate.lot_id,
                decision="FROZEN_REJECTED",
                allowed=False,
                policy_version=candidate.policy_version,
                revision=candidate.revision,
                quarantined_shards=quarantined,
                downweighted_shards=downweighted,
                reason="stale_policy_version_or_revision_freeze",
            )

        if not (
            all(math.isfinite(w) for w in candidate.weights_after)
            and math.isfinite(candidate.bias_after)
        ):
            return GateVerdict(
                lot_id=candidate.lot_id,
                decision="NON_FINITE_BLOCKED",
                allowed=False,
                policy_version=candidate.policy_version,
                revision=candidate.revision,
                quarantined_shards=quarantined,
                downweighted_shards=downweighted,
                reason="non_finite_parameter_update_blocked",
            )

        if candidate.valid_samples == 0 or candidate.effective_weight_sum <= 0.0:
            return GateVerdict(
                lot_id=candidate.lot_id,
                decision="NO_VALID_DATA_HOLD",
                allowed=True,
                policy_version=candidate.policy_version,
                revision=candidate.revision,
                quarantined_shards=quarantined,
                downweighted_shards=downweighted,
                reason="no_effective_samples_zero_step_commit",
            )

        decision = "COMMIT_WITH_QUARANTINE" if quarantined else (
            "COMMIT_WITH_ATTENUATION" if downweighted else "COMMIT_APPROVED"
        )
        return GateVerdict(
            lot_id=candidate.lot_id,
            decision=decision,
            allowed=True,
            policy_version=candidate.policy_version,
            revision=candidate.revision,
            quarantined_shards=quarantined,
            downweighted_shards=downweighted,
            reason="parity_and_policy_checks_passed",
        )
