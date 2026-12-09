from __future__ import annotations

from dataclasses import dataclass


FEATURE_NAMES: tuple[str, ...] = (
    "tcs_h2_ratio",
    "rod_temp_c",
    "current_density",
    "chamber_kpa",
)
DEFAULT_SENTINELS: tuple[float, ...] = (-9999.0, -999.0, 99999.0)


class NormVersionError(ValueError):
    """Raised when feature normalization receives mismatched or inactive policy metadata."""


@dataclass(frozen=True)
class NormIsolationStats:
    total_seen: int
    valid_count: int
    padding_masked: int
    sentinel_isolated: int
    non_finite_isolated: int
    zero_variance_dims: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_seen": self.total_seen,
            "valid_count": self.valid_count,
            "padding_masked": self.padding_masked,
            "sentinel_isolated": self.sentinel_isolated,
            "non_finite_isolated": self.non_finite_isolated,
            "zero_variance_dims": list(self.zero_variance_dims),
        }


@dataclass(frozen=True)
class FeatureMomentStats:
    policy_version: str
    revision: int
    sample_count: int
    total_weight: float
    anchors: tuple[float, ...]
    means: tuple[float, ...]
    variances: tuple[float, ...]
    scales: tuple[float, ...]
    shifted_sum_sq: tuple[float, ...]
    zero_variance_dims: tuple[int, ...]


@dataclass(frozen=True)
class NormalizedRodSample:
    reading_id: str
    furnace_id: str
    rod_slot: str
    timestamp_ms: int
    features: tuple[float, ...]
    deposit_rate_um_hr: float
    sample_weight: float
    is_padding: bool
    policy_version: str
    revision: int

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.furnace_id, self.rod_slot, self.timestamp_ms, self.reading_id)


@dataclass(frozen=True)
class NormalizedRodBatch:
    lot_id: str
    policy_version: str
    revision: int
    moments: FeatureMomentStats
    samples: tuple[NormalizedRodSample, ...]
    isolation: NormIsolationStats
