from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Iterable, Sequence

from poly_cvd_deposit.cvd_version_wal.contracts import PolicySnapshot
from poly_cvd_deposit.trichloro_norm.contracts import NormalizedRodSample

from .contracts import (
    AggVersionMismatchError,
    CanonicalAggResult,
    FurnaceShardPartial,
    FurnaceShardSummary,
)


class _ResidualAccumulator:
    """High-precision floating accumulator tracking lost low-order bits."""

    __slots__ = ("_sum", "_comp")

    def __init__(self) -> None:
        self._sum = 0.0
        self._comp = 0.0

    def add(self, value: float) -> None:
        nxt = self._sum + value
        if abs(self._sum) >= abs(value):
            self._comp += (self._sum - nxt) + value
        else:
            self._comp += (value - nxt) + self._sum
        self._sum = nxt

    @property
    def total(self) -> float:
        return self._sum + self._comp


def _compensated_sum(values: Iterable[float]) -> float:
    acc = _ResidualAccumulator()
    for v in values:
        acc.add(v)
    return acc.total


def _canonical_digest(samples: Sequence[NormalizedRodSample]) -> str:
    h = hashlib.sha256()
    for s in samples:
        h.update(f"{s.furnace_id}|{s.rod_slot}|{s.timestamp_ms}|{s.reading_id}|{s.deposit_rate_um_hr:.12g}|".encode("utf-8"))
    return h.hexdigest()[:16]


class RodCanonicalAggregator:
    """Aggregates normalized rod vectors in canonical key order across multi-belljar shards."""

    def _validate_samples(self, samples: Iterable[NormalizedRodSample], policy: PolicySnapshot) -> list[NormalizedRodSample]:
        if policy.status != "ACTIVE":
            raise AggVersionMismatchError(f"Cannot aggregate under inactive policy {policy.policy_version}@{policy.revision}")
        valid: list[NormalizedRodSample] = []
        for s in samples:
            if s.is_padding or s.sample_weight <= 0.0:
                continue
            if s.policy_version != policy.policy_version or s.revision != policy.revision:
                raise AggVersionMismatchError(
                    f"Sample {s.reading_id} policy {s.policy_version}@{s.revision} != {policy.policy_version}@{policy.revision}"
                )
            valid.append(s)
        valid.sort(key=lambda item: item.canonical_key())
        return valid

    def _summarize_shard(self, furnace_id: str, items: Sequence[NormalizedRodSample]) -> FurnaceShardSummary:
        ordered = sorted(items, key=lambda item: item.canonical_key())
        dim = len(ordered[0].features)
        weight_acc = _ResidualAccumulator()
        rate_acc = _ResidualAccumulator()
        feat_accs = [_ResidualAccumulator() for _ in range(dim)]

        for item in ordered:
            w = item.sample_weight
            weight_acc.add(w)
            rate_acc.add(w * item.deposit_rate_um_hr)
            for j in range(dim):
                feat_accs[j].add(w * item.features[j])

        total_w = weight_acc.total
        w_rate_sum = rate_acc.total
        mean_rate = w_rate_sum / total_w

        m2_acc = _ResidualAccumulator()
        for item in ordered:
            diff = item.deposit_rate_um_hr - mean_rate
            m2_acc.add(item.sample_weight * (diff * diff))
        m2 = max(0.0, m2_acc.total)
        rate_std = math.sqrt(m2 / total_w)

        w_feat_sums = tuple(acc.total for acc in feat_accs)
        mean_feats = tuple(val / total_w for val in w_feat_sums)
        return FurnaceShardSummary(
            furnace_id=furnace_id, sample_count=len(ordered), total_weight=total_w,
            weighted_rate_sum=w_rate_sum, mean_deposit_rate=mean_rate, rate_anchor=mean_rate,
            rate_shifted_m2=m2, rate_std=rate_std, weighted_feature_sums=w_feat_sums, mean_features=mean_feats,
        )

    def aggregate_shard_partial(
        self, furnace_id: str, samples: Iterable[NormalizedRodSample], policy: PolicySnapshot
    ) -> FurnaceShardPartial | None:
        valid = self._validate_samples(samples, policy)
        shard_items = [s for s in valid if s.furnace_id == furnace_id]
        if not shard_items:
            return None
        return FurnaceShardPartial(furnace_id, policy.policy_version, policy.revision, self._summarize_shard(furnace_id, shard_items))

    def merge_partials(
        self, lot_id: str, partials: Sequence[FurnaceShardPartial], policy: PolicySnapshot, ordered_digest: str = ""
    ) -> CanonicalAggResult:
        if policy.status != "ACTIVE":
            raise AggVersionMismatchError("Cannot merge partials under inactive policy")
        active_partials = [p for p in partials if p.summary.sample_count > 0 and p.summary.total_weight > 0.0]
        if not active_partials:
            return CanonicalAggResult(
                lot_id, policy.policy_version, policy.revision, 0, 0.0, 0.0, 0.0, 0.0,
                (0.0, 0.0, 0.0, 0.0), tuple(), ordered_digest or "empty",
            )
        for p in active_partials:
            if p.policy_version != policy.policy_version or p.revision != policy.revision:
                raise AggVersionMismatchError(f"Partial {p.furnace_id} version mismatch")

        sorted_shards = tuple(sorted((p.summary for p in active_partials), key=lambda s: s.furnace_id))
        dim = len(sorted_shards[0].mean_features)
        total_samples = sum(s.sample_count for s in sorted_shards)
        total_weight = _compensated_sum(s.total_weight for s in sorted_shards)
        global_rate_sum = _compensated_sum(s.weighted_rate_sum for s in sorted_shards)
        global_mean_rate = global_rate_sum / total_weight

        global_m2 = max(
            0.0,
            _compensated_sum(
                s.rate_shifted_m2 + s.total_weight * ((s.mean_deposit_rate - global_mean_rate) ** 2)
                for s in sorted_shards
            ),
        )
        global_rate_std = math.sqrt(global_m2 / total_weight)
        global_mean_feats = tuple(
            _compensated_sum(s.weighted_feature_sums[j] for s in sorted_shards) / total_weight
            for j in range(dim)
        )
        digest = ordered_digest or hashlib.sha256(
            "|".join(f"{s.furnace_id}:{s.sample_count}:{s.weighted_rate_sum:.12g}" for s in sorted_shards).encode("utf-8")
        ).hexdigest()[:16]
        return CanonicalAggResult(
            lot_id, policy.policy_version, policy.revision, total_samples, total_weight,
            global_rate_sum, global_mean_rate, global_rate_std, global_mean_feats, sorted_shards, digest,
        )

    def aggregate_batch(self, lot_id: str, samples: Iterable[NormalizedRodSample], policy: PolicySnapshot) -> CanonicalAggResult:
        valid = self._validate_samples(samples, policy)
        by_furnace: dict[str, list[NormalizedRodSample]] = defaultdict(list)
        for item in valid:
            by_furnace[item.furnace_id].append(item)
        partials = [
            FurnaceShardPartial(fid, policy.policy_version, policy.revision, self._summarize_shard(fid, items))
            for fid, items in sorted(by_furnace.items())
        ]
        return self.merge_partials(lot_id, partials, policy, ordered_digest=_canonical_digest(valid))
