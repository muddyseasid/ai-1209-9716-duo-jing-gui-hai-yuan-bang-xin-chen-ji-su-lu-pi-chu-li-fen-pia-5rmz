from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShardAnomalyAssessment:
    furnace_id: str
    mean_deposit_rate: float
    deviation_z: float
    action: str
    weight_factor: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "furnace_id": self.furnace_id,
            "mean_deposit_rate": self.mean_deposit_rate,
            "deviation_z": self.deviation_z,
            "action": self.action,
            "weight_factor": self.weight_factor,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ShardGatePlan:
    lot_id: str
    policy_version: str
    revision: int
    median_rate: float
    robust_spread: float
    assessments: tuple[ShardAnomalyAssessment, ...]
    shard_factors: dict[str, float]
    quarantined_count: int
    downweighted_count: int


@dataclass(frozen=True)
class GateVerdict:
    lot_id: str
    decision: str
    allowed: bool
    policy_version: str
    revision: int
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "decision": self.decision,
            "allowed": self.allowed,
            "policy_version": self.policy_version,
            "revision": self.revision,
            "quarantined_shards": list(self.quarantined_shards),
            "downweighted_shards": list(self.downweighted_shards),
            "reason": self.reason,
        }
