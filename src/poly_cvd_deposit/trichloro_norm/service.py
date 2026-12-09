from __future__ import annotations

import math
from typing import Iterable, Sequence

from poly_cvd_deposit.belljar_lot_in.contracts import MicroBatchSlice, RodSensorReading
from poly_cvd_deposit.cvd_version_wal.contracts import PolicySnapshot

from .contracts import (
    DEFAULT_SENTINELS,
    FEATURE_NAMES,
    FeatureMomentStats,
    NormalizedRodBatch,
    NormalizedRodSample,
    NormIsolationStats,
    NormVersionError,
)


def _compensated_sum(values: Iterable[float]) -> float:
    total = 0.0
    corr = 0.0
    for val in values:
        nxt = total + val
        corr += ((total - nxt) + val) if abs(total) >= abs(val) else ((val - nxt) + total)
        total = nxt
    return total + corr


def _require_active_policy(policy: PolicySnapshot) -> None:
    if policy.status != "ACTIVE":
        raise NormVersionError(f"Cannot normalize under {policy.policy_version}@{policy.revision} ({policy.status})")


class TrichloroNormalizer:
    """Normalizes TCS/H2 CVD features with sentinel isolation, padding masking, and anchor-shifted moments."""

    def __init__(self, sentinels: Sequence[float] = DEFAULT_SENTINELS, sentinel_tol: float = 1e-9) -> None:
        self._sentinels = tuple(float(v) for v in sentinels)
        self._sentinel_tol = float(sentinel_tol)

    def _is_sentinel(self, value: float) -> bool:
        return any(abs(value - marker) <= self._sentinel_tol for marker in self._sentinels)

    def filter_valid_readings(
        self, readings: Iterable[RodSensorReading]
    ) -> tuple[list[RodSensorReading], int, int, int, int]:
        valid: list[RodSensorReading] = []
        total_seen = padding_masked = sentinel_isolated = non_finite_isolated = 0
        for item in readings:
            total_seen += 1
            if item.is_padding or item.sample_weight <= 0.0:
                padding_masked += 1
                continue
            vals = item.feature_tuple() + (item.deposit_rate_um_hr, item.sample_weight)
            if not all(math.isfinite(v) for v in vals):
                non_finite_isolated += 1
                continue
            if any(self._is_sentinel(v) for v in item.feature_tuple() + (item.deposit_rate_um_hr,)):
                sentinel_isolated += 1
                continue
            valid.append(item)
        valid.sort(key=lambda r: r.canonical_key())
        return valid, total_seen, padding_masked, sentinel_isolated, non_finite_isolated

    def compute_moments(
        self, readings: Iterable[RodSensorReading], policy: PolicySnapshot
    ) -> tuple[FeatureMomentStats, list[RodSensorReading], NormIsolationStats]:
        _require_active_policy(policy)
        valid, total_seen, pad_cnt, sent_cnt, nonfin_cnt = self.filter_valid_readings(readings)
        dim = len(FEATURE_NAMES)
        floor = max(policy.min_scale_floor, 1e-12)
        if not valid:
            zero_vec = (0.0,) * dim
            zero_dims = tuple(range(dim))
            stats = FeatureMomentStats(
                policy.policy_version, policy.revision, 0, 0.0, zero_vec,
                zero_vec, zero_vec, (floor,) * dim, zero_vec, zero_dims,
            )
            return stats, valid, NormIsolationStats(total_seen, 0, pad_cnt, sent_cnt, nonfin_cnt, zero_dims)

        anchors = valid[0].feature_tuple()
        total_weight = _compensated_sum(item.sample_weight for item in valid)
        means, variances, scales, shifted_sq, zero_dims = [], [], [], [], []
        for j in range(dim):
            aj = anchors[j]
            deltas = [item.feature_tuple()[j] - aj for item in valid]
            mean_shift = _compensated_sum(item.sample_weight * d for item, d in zip(valid, deltas)) / total_weight
            m2 = max(0.0, _compensated_sum(item.sample_weight * ((d - mean_shift) ** 2) for item, d in zip(valid, deltas)))
            var_j = m2 / total_weight
            std_j = math.sqrt(var_j)
            if std_j <= floor:
                zero_dims.append(j)
                scales.append(floor)
            else:
                scales.append(std_j)
            means.append(aj + mean_shift)
            variances.append(var_j)
            shifted_sq.append(m2)

        stats = FeatureMomentStats(
            policy.policy_version, policy.revision, len(valid), total_weight, anchors,
            tuple(means), tuple(variances), tuple(scales), tuple(shifted_sq), tuple(zero_dims),
        )
        return stats, valid, NormIsolationStats(total_seen, len(valid), pad_cnt, sent_cnt, nonfin_cnt, tuple(zero_dims))

    def merge_shard_moments(self, shard_moments: Sequence[FeatureMomentStats], policy: PolicySnapshot) -> FeatureMomentStats:
        _require_active_policy(policy)
        non_empty = [m for m in shard_moments if m.sample_count > 0 and m.total_weight > 0.0]
        dim = len(FEATURE_NAMES)
        floor = max(policy.min_scale_floor, 1e-12)
        if not non_empty:
            zero_vec = (0.0,) * dim
            return FeatureMomentStats(
                policy.policy_version, policy.revision, 0, 0.0, zero_vec,
                zero_vec, zero_vec, (floor,) * dim, zero_vec, tuple(range(dim)),
            )
        for m in non_empty:
            if m.policy_version != policy.policy_version or m.revision != policy.revision:
                raise NormVersionError(f"Shard moment {m.policy_version}@{m.revision} mismatches active policy")

        ref_anchors = non_empty[0].anchors
        total_count = sum(m.sample_count for m in non_empty)
        total_weight = _compensated_sum(m.total_weight for m in non_empty)
        means, variances, scales, shifted_sq, zero_dims = [], [], [], [], []
        for j in range(dim):
            aj = ref_anchors[j]
            mean_shift = _compensated_sum(m.total_weight * (m.means[j] - aj) for m in non_empty) / total_weight
            m2 = max(
                0.0,
                _compensated_sum(m.shifted_sum_sq[j] + m.total_weight * (((m.means[j] - aj) - mean_shift) ** 2) for m in non_empty),
            )
            var_j = m2 / total_weight
            std_j = math.sqrt(var_j)
            if std_j <= floor:
                zero_dims.append(j)
                scales.append(floor)
            else:
                scales.append(std_j)
            means.append(aj + mean_shift)
            variances.append(var_j)
            shifted_sq.append(m2)

        return FeatureMomentStats(
            policy.policy_version, policy.revision, total_count, total_weight, ref_anchors,
            tuple(means), tuple(variances), tuple(scales), tuple(shifted_sq), tuple(zero_dims),
        )

    def normalize_slices(
        self, lot_id: str, slices: Sequence[MicroBatchSlice], policy: PolicySnapshot,
        override_moments: FeatureMomentStats | None = None,
    ) -> NormalizedRodBatch:
        _require_active_policy(policy)
        all_readings = [r for sl in slices for r in sl.readings]
        computed_moments, valid_readings, iso = self.compute_moments(all_readings, policy)
        moments = override_moments or computed_moments
        if moments.policy_version != policy.policy_version or moments.revision != policy.revision:
            raise NormVersionError("Override moments do not match active policy version/revision")

        dim = len(FEATURE_NAMES)
        zero_dims_set = set(moments.zero_variance_dims)
        normalized = tuple(
            NormalizedRodSample(
                item.reading_id, item.furnace_id, item.rod_slot, item.timestamp_ms,
                tuple(0.0 if j in zero_dims_set else (item.feature_tuple()[j] - moments.means[j]) / moments.scales[j] for j in range(dim)),
                item.deposit_rate_um_hr, item.sample_weight, False, policy.policy_version, policy.revision,
            )
            for item in valid_readings
        )
        return NormalizedRodBatch(lot_id, policy.policy_version, policy.revision, moments, normalized, iso)
