from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

from .contracts import (
    IngestBatchResult,
    InvalidReadingError,
    MicroBatchSlice,
    RodSensorReading,
    WindowRejectStats,
    WindowSpec,
)


def parse_reading(raw: RodSensorReading | Mapping[str, object]) -> RodSensorReading:
    if isinstance(raw, RodSensorReading):
        return raw
    if not isinstance(raw, Mapping):
        raise InvalidReadingError("Reading entry must be a RodSensorReading or mapping")
    required = (
        "reading_id",
        "furnace_id",
        "rod_slot",
        "timestamp_ms",
        "tcs_h2_ratio",
        "rod_temp_c",
        "current_density",
        "chamber_kpa",
        "deposit_rate_um_hr",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise InvalidReadingError(f"Reading missing required fields: {', '.join(missing)}")
    is_padding = bool(raw.get("is_padding", False))
    weight_val = float(raw.get("sample_weight", 0.0 if is_padding else 1.0))
    if weight_val < 0.0:
        raise InvalidReadingError("sample_weight cannot be negative")
    return RodSensorReading(
        reading_id=str(raw["reading_id"]),
        furnace_id=str(raw["furnace_id"]),
        rod_slot=str(raw["rod_slot"]),
        timestamp_ms=int(raw["timestamp_ms"]),
        tcs_h2_ratio=float(raw["tcs_h2_ratio"]),
        rod_temp_c=float(raw["rod_temp_c"]),
        current_density=float(raw["current_density"]),
        chamber_kpa=float(raw["chamber_kpa"]),
        deposit_rate_um_hr=float(raw["deposit_rate_um_hr"]),
        sample_weight=0.0 if is_padding else weight_val,
        is_padding=is_padding or weight_val == 0.0,
    )


def make_padding_reading(lot_id: str, slice_index: int, slot_offset: int, timestamp_ms: int) -> RodSensorReading:
    return RodSensorReading(
        reading_id=f"__PAD__:{lot_id}:{slice_index}:{slot_offset}",
        furnace_id="__PAD__",
        rod_slot="__PAD__",
        timestamp_ms=timestamp_ms,
        tcs_h2_ratio=0.0,
        rod_temp_c=0.0,
        current_density=0.0,
        chamber_kpa=0.0,
        deposit_rate_um_hr=0.0,
        sample_weight=0.0,
        is_padding=True,
    )


class BelljarLotIngestor:
    """Ingests CVD bell-jar rod readings, enforces window bounds, and builds padded micro-batches."""

    def __init__(self, default_batch_size: int = 16) -> None:
        if default_batch_size <= 0:
            raise InvalidReadingError("default_batch_size must be positive")
        self._default_batch_size = default_batch_size

    def gate_window(
        self,
        readings: Iterable[RodSensorReading | Mapping[str, object]],
        window: WindowSpec,
    ) -> tuple[list[RodSensorReading], WindowRejectStats]:
        accepted: list[RodSensorReading] = []
        total = 0
        accepted_valid = 0
        accepted_padding = 0
        future_rejected = 0
        expired_rejected = 0

        earliest = window.earliest_allowed_ms
        latest = window.window_end_ms

        for raw in readings:
            total += 1
            item = parse_reading(raw)
            if item.is_padding or item.sample_weight <= 0.0:
                accepted.append(
                    RodSensorReading(
                        reading_id=item.reading_id,
                        furnace_id=item.furnace_id,
                        rod_slot=item.rod_slot,
                        timestamp_ms=item.timestamp_ms,
                        tcs_h2_ratio=item.tcs_h2_ratio,
                        rod_temp_c=item.rod_temp_c,
                        current_density=item.current_density,
                        chamber_kpa=item.chamber_kpa,
                        deposit_rate_um_hr=item.deposit_rate_um_hr,
                        sample_weight=0.0,
                        is_padding=True,
                    )
                )
                accepted_padding += 1
                continue
            if item.timestamp_ms > latest:
                future_rejected += 1
                continue
            if item.timestamp_ms < earliest:
                expired_rejected += 1
                continue
            accepted.append(item)
            accepted_valid += 1

        stats = WindowRejectStats(
            total_input=total,
            accepted_valid=accepted_valid,
            accepted_padding=accepted_padding,
            future_rejected=future_rejected,
            expired_rejected=expired_rejected,
        )
        return accepted, stats

    def ingest_and_slice(
        self,
        lot_id: str,
        readings: Iterable[RodSensorReading | Mapping[str, object]],
        window: WindowSpec,
        batch_size: int | None = None,
        pad_to_batch: bool = True,
        sort_canonical: bool = False,
    ) -> IngestBatchResult:
        size = self._default_batch_size if batch_size is None else int(batch_size)
        if size <= 0:
            raise InvalidReadingError("batch_size must be positive")
        accepted, stats = self.gate_window(readings, window)
        if sort_canonical:
            accepted.sort(key=lambda r: (1 if r.is_padding else 0, r.canonical_key()))

        slices: list[MicroBatchSlice] = []
        if not accepted:
            return IngestBatchResult(
                lot_id=lot_id,
                window=window,
                slices=tuple(),
                reject_stats=stats,
            )

        for idx in range(0, len(accepted), size):
            chunk = list(accepted[idx : idx + size])
            slice_index = len(slices)
            if pad_to_batch and len(chunk) < size:
                pad_needed = size - len(chunk)
                for offset in range(pad_needed):
                    chunk.append(make_padding_reading(lot_id, slice_index, offset, window.window_end_ms))
            valid_cnt = sum(1 for item in chunk if not item.is_padding and item.sample_weight > 0.0)
            pad_cnt = len(chunk) - valid_cnt
            slices.append(
                MicroBatchSlice(
                    slice_index=slice_index,
                    lot_id=lot_id,
                    readings=tuple(chunk),
                    valid_count=valid_cnt,
                    padding_count=pad_cnt,
                )
            )

        return IngestBatchResult(
            lot_id=lot_id,
            window=window,
            slices=tuple(slices),
            reject_stats=stats,
        )

    def partition_by_furnace(
        self,
        readings: Iterable[RodSensorReading | Mapping[str, object]],
        window: WindowSpec,
    ) -> tuple[dict[str, list[RodSensorReading]], WindowRejectStats]:
        accepted, stats = self.gate_window(readings, window)
        shards: dict[str, list[RodSensorReading]] = defaultdict(list)
        for item in accepted:
            if item.is_padding or item.sample_weight <= 0.0:
                continue
            shards[item.furnace_id].append(item)
        return dict(sorted(shards.items())), stats
