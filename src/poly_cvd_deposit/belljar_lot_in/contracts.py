from __future__ import annotations

from dataclasses import dataclass


class InvalidReadingError(ValueError):
    """Raised when an incoming bell-jar lot reading or window specification is invalid."""


@dataclass(frozen=True)
class WindowSpec:
    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 0

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise InvalidReadingError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise InvalidReadingError("late_grace_ms must be >= 0")

    @property
    def earliest_allowed_ms(self) -> int:
        return self.window_start_ms - self.late_grace_ms


@dataclass(frozen=True)
class RodSensorReading:
    reading_id: str
    furnace_id: str
    rod_slot: str
    timestamp_ms: int
    tcs_h2_ratio: float
    rod_temp_c: float
    current_density: float
    chamber_kpa: float
    deposit_rate_um_hr: float
    sample_weight: float = 1.0
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.furnace_id, self.rod_slot, self.timestamp_ms, self.reading_id)

    def feature_tuple(self) -> tuple[float, float, float, float]:
        return (
            self.tcs_h2_ratio,
            self.rod_temp_c,
            self.current_density,
            self.chamber_kpa,
        )


@dataclass(frozen=True)
class WindowRejectStats:
    total_input: int
    accepted_valid: int
    accepted_padding: int
    future_rejected: int
    expired_rejected: int

    def to_dict(self) -> dict[str, int]:
        return {
            "total_input": self.total_input,
            "accepted_valid": self.accepted_valid,
            "accepted_padding": self.accepted_padding,
            "future_rejected": self.future_rejected,
            "expired_rejected": self.expired_rejected,
        }


@dataclass(frozen=True)
class MicroBatchSlice:
    slice_index: int
    lot_id: str
    readings: tuple[RodSensorReading, ...]
    valid_count: int
    padding_count: int


@dataclass(frozen=True)
class IngestBatchResult:
    lot_id: str
    window: WindowSpec
    slices: tuple[MicroBatchSlice, ...]
    reject_stats: WindowRejectStats
