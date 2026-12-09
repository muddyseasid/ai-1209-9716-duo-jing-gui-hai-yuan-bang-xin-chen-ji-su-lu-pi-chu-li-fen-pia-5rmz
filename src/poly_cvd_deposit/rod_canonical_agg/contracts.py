from __future__ import annotations

from dataclasses import dataclass


class AggVersionMismatchError(ValueError):
    """Raised when samples carry inconsistent or inactive policy versions during aggregation."""


@dataclass(frozen=True)
class FurnaceShardSummary:
    furnace_id: str
    sample_count: int
    total_weight: float
    weighted_rate_sum: float
    mean_deposit_rate: float
    rate_anchor: float
    rate_shifted_m2: float
    rate_std: float
    weighted_feature_sums: tuple[float, ...]
    mean_features: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "furnace_id": self.furnace_id,
            "sample_count": self.sample_count,
            "total_weight": self.total_weight,
            "mean_deposit_rate": self.mean_deposit_rate,
            "rate_std": self.rate_std,
            "mean_features": list(self.mean_features),
        }


@dataclass(frozen=True)
class FurnaceShardPartial:
    furnace_id: str
    policy_version: str
    revision: int
    summary: FurnaceShardSummary


@dataclass(frozen=True)
class CanonicalAggResult:
    lot_id: str
    policy_version: str
    revision: int
    total_samples: int
    total_weight: float
    global_weighted_rate_sum: float
    global_mean_rate: float
    global_rate_std: float
    global_mean_features: tuple[float, ...]
    furnace_shards: tuple[FurnaceShardSummary, ...]
    ordered_digest: str
