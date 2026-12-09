from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeOutcome:
    mode: str
    valid_samples: int
    effective_weight_sum: float
    global_mean_rate: float
    weights_after: tuple[float, ...]
    bias_after: float
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "valid_samples": self.valid_samples,
            "effective_weight_sum": self.effective_weight_sum,
            "global_mean_rate": self.global_mean_rate,
            "weights_after": list(self.weights_after),
            "bias_after": self.bias_after,
            "quarantined_shards": list(self.quarantined_shards),
            "downweighted_shards": list(self.downweighted_shards),
        }


@dataclass(frozen=True)
class FiveWayParityReport:
    lot_id: str
    tolerance: float
    passed: bool
    max_weight_diff: float
    max_bias_diff: float
    max_rate_diff: float
    modes: tuple[ModeOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_rate_diff": self.max_rate_diff,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class BenchMetrics:
    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    peak_memory_kb: float
    linear_scaling_ratio: float
    valid_samples: int

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "linear_scaling_ratio": round(self.linear_scaling_ratio, 3),
            "valid_samples": self.valid_samples,
        }


@dataclass(frozen=True)
class SegmentBenchMetrics:
    items: int
    num_segments: int
    duplicate_submissions: int
    elapsed_ms: float
    items_per_sec: float
    peak_memory_kb: float
    linear_scaling_ratio: float
    parity_max_diff: float
    curve_match: bool
    committed_valid_samples: int

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "num_segments": self.num_segments,
            "duplicate_submissions": self.duplicate_submissions,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "linear_scaling_ratio": round(self.linear_scaling_ratio, 3),
            "parity_max_diff": self.parity_max_diff,
            "curve_match": self.curve_match,
            "committed_valid_samples": self.committed_valid_samples,
        }


@dataclass(frozen=True)
class FaultReplaySummary:
    seed: int
    parity_passed: bool
    max_parity_diff: float
    sentinel_isolated: int
    non_finite_isolated: int
    padding_masked: int
    future_rejected: int
    expired_rejected: int
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]
    all_padding_zero_delta: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "parity_passed": self.parity_passed,
            "max_parity_diff": self.max_parity_diff,
            "sentinel_isolated": self.sentinel_isolated,
            "non_finite_isolated": self.non_finite_isolated,
            "padding_masked": self.padding_masked,
            "future_rejected": self.future_rejected,
            "expired_rejected": self.expired_rejected,
            "quarantined_shards": list(self.quarantined_shards),
            "downweighted_shards": list(self.downweighted_shards),
            "all_padding_zero_delta": self.all_padding_zero_delta,
        }
