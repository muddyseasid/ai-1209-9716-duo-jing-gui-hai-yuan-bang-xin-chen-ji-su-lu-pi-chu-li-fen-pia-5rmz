from __future__ import annotations

from dataclasses import dataclass

from poly_cvd_deposit.belljar_lot_in.contracts import RodSensorReading, WindowSpec
from poly_cvd_deposit.cvd_version_wal.contracts import PolicySnapshot
from poly_cvd_deposit.deposition_accum.contracts import GradientCommitCandidate
from poly_cvd_deposit.popcorn_defect_gate.contracts import GateVerdict, ShardGatePlan


class SegmentRelayError(ValueError):
    """Base error for segmented lot relay operations."""


class SegmentConflictError(SegmentRelayError):
    """Raised when a retransmitted segment clashes with an already applied segment."""


class SegmentStateError(SegmentRelayError):
    """Raised when a segment targets a voided, closed, or policy-stale stream."""


@dataclass(frozen=True)
class InflectionWarning:
    """One growth-curve inflection warning generation; the ledger tail is the live state."""

    warning_id: str
    lot_id: str
    generation: int
    status: str  # ACTIVE / UPDATED / RETRACTED
    mode: str  # EARLY / CONFIRMED / FINAL
    inflection_index: int
    peak_rate: float
    signal_z: float
    completeness: float
    curve_version: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "warning_id": self.warning_id,
            "lot_id": self.lot_id,
            "generation": self.generation,
            "status": self.status,
            "mode": self.mode,
            "inflection_index": self.inflection_index,
            "peak_rate": self.peak_rate,
            "signal_z": self.signal_z,
            "completeness": self.completeness,
            "curve_version": self.curve_version,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SegmentCurveState:
    """Provisional growth-curve state of one segmented lot stream."""

    lot_id: str
    status: str  # OPEN / CLOSED / VOIDED
    policy_version: str
    revision: int
    curve_version: int
    applied_segments: int
    total_segments: int
    completeness: float
    valid_samples: int
    weights: tuple[float, ...]
    bias: float
    global_mean_rate: float
    growth_profile: tuple[tuple[int, float], ...]
    committed_revision: int | None

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "status": self.status,
            "policy_version": self.policy_version,
            "revision": self.revision,
            "curve_version": self.curve_version,
            "applied_segments": self.applied_segments,
            "total_segments": self.total_segments,
            "completeness": self.completeness,
            "valid_samples": self.valid_samples,
            "weights": list(self.weights),
            "bias": self.bias,
            "global_mean_rate": self.global_mean_rate,
            "growth_profile": [
                {"segment_index": idx, "mean_rate": rate} for idx, rate in self.growth_profile
            ],
            "committed_revision": self.committed_revision,
        }


@dataclass(frozen=True)
class SegmentAcceptance:
    """Result of submitting one segment; duplicates never mutate the curve."""

    lot_id: str
    segment_id: str
    segment_index: int
    status: str  # APPLIED / DUPLICATE
    deduplicated: bool
    curve: SegmentCurveState
    active_warning: InflectionWarning | None

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "segment_id": self.segment_id,
            "segment_index": self.segment_index,
            "status": self.status,
            "deduplicated": self.deduplicated,
            "curve": self.curve.to_dict(),
            "active_warning": self.active_warning.to_dict() if self.active_warning is not None else None,
        }


@dataclass(frozen=True)
class SegmentCommitPackage:
    """Materialized final state used by the coordinator to commit a completed stream."""

    lot_id: str
    window: WindowSpec
    policy: PolicySnapshot
    readings: tuple[RodSensorReading, ...]
    candidate: GradientCommitCandidate
    shard_plan: ShardGatePlan
    verdict: GateVerdict
