from __future__ import annotations

from dataclasses import replace
from statistics import median
from typing import Iterable, Sequence

from poly_cvd_deposit.belljar_lot_in import BelljarLotIngestor, RodSensorReading, WindowSpec
from poly_cvd_deposit.cvd_version_wal import PolicySnapshot
from poly_cvd_deposit.deposition_accum import DepositionGradientAccumulator
from poly_cvd_deposit.popcorn_defect_gate import PopcornDefectGate
from poly_cvd_deposit.rod_canonical_agg import RodCanonicalAggregator
from poly_cvd_deposit.trichloro_norm import TrichloroNormalizer

from .contracts import (
    InflectionWarning,
    SegmentAcceptance,
    SegmentCommitPackage,
    SegmentConflictError,
    SegmentCurveState,
    SegmentStateError,
)


class _SegmentRecord:
    __slots__ = (
        "segment_id",
        "segment_index",
        "idempotency_key",
        "payload_digest",
        "readings",
        "valid_samples",
        "mean_rate",
        "total_weight",
    )

    def __init__(
        self,
        segment_id: str,
        segment_index: int,
        idempotency_key: str,
        payload_digest: str,
        readings: tuple[RodSensorReading, ...],
        valid_samples: int,
        mean_rate: float,
        total_weight: float,
    ) -> None:
        self.segment_id = segment_id
        self.segment_index = segment_index
        self.idempotency_key = idempotency_key
        self.payload_digest = payload_digest
        self.readings = readings
        self.valid_samples = valid_samples
        self.mean_rate = mean_rate
        self.total_weight = total_weight


class _LotStream:
    """Mutable in-flight assembly for one segmented lot; durable artifact is the WAL commit."""

    def __init__(
        self,
        lot_id: str,
        window: WindowSpec,
        policy: PolicySnapshot,
        total_segments: int,
        batch_size: int,
    ) -> None:
        self.lot_id = lot_id
        self.window = window
        self.policy = policy
        self.total_segments = total_segments
        self.batch_size = batch_size
        self.status = "OPEN"
        self.curve_version = 0
        self.last_compute_applied = 0
        self.segments: dict[int, _SegmentRecord] = {}
        self.segment_ids: dict[str, int] = {}
        self.idem_digests: dict[str, str] = {}
        self.warnings: list[InflectionWarning] = []
        self.last_candidate = None
        self.last_plan = None
        self.last_verdict = None
        self.last_agg = None
        self.committed_revision: int | None = None


def _compensated_total(values: Iterable[float]) -> float:
    total = 0.0
    comp = 0.0
    for val in values:
        nxt = total + val
        comp += ((total - nxt) + val) if abs(total) >= abs(val) else ((val - nxt) + total)
        total = nxt
    return total + comp


class RodSegmentRelay:
    """Assembles out-of-order segmented rod reports into the lot growth curve.

    Each segment is applied at most once (idempotent retransmission). The provisional
    curve is recomputed through the same ingest -> normalize -> aggregate -> gate ->
    accumulate pipeline used for whole-furnace lots, so once all segments arrive the
    curve matches the whole-furnace report bit for bit. Inflection warnings are
    issued by the system's own completeness-vs-signal policy, updated as the curve
    updates, and unclosed streams are voided when the policy rolls back.
    """

    def __init__(
        self,
        ingestor: BelljarLotIngestor,
        normalizer: TrichloroNormalizer,
        aggregator: RodCanonicalAggregator,
        accumulator: DepositionGradientAccumulator,
        gate: PopcornDefectGate,
        *,
        batch_size: int = 16,
        min_completeness_floor: float = 0.5,
        high_water_completeness: float = 0.75,
        early_z: float = 4.0,
        normal_z: float = 2.5,
        retract_z: float = 1.5,
        inflection_abs_floor: float = 0.05,
        min_curvature_points: int = 3,
        max_curve_recomputes: int = 32,
    ) -> None:
        if batch_size <= 0:
            raise SegmentStateError("batch_size must be positive")
        if not (0.0 < min_completeness_floor <= high_water_completeness < 1.0):
            raise SegmentStateError("completeness thresholds must satisfy 0 < floor <= high_water < 1")
        if not (0.0 < retract_z <= normal_z <= early_z):
            raise SegmentStateError("z thresholds must satisfy 0 < retract <= normal <= early")
        if max_curve_recomputes < 1:
            raise SegmentStateError("max_curve_recomputes must be >= 1")
        self._ingestor = ingestor
        self._normalizer = normalizer
        self._aggregator = aggregator
        self._accumulator = accumulator
        self._gate = gate
        self._batch_size = int(batch_size)
        self._floor = float(min_completeness_floor)
        self._high_water = float(high_water_completeness)
        self._early_z = float(early_z)
        self._normal_z = float(normal_z)
        self._retract_z = float(retract_z)
        self._abs_floor = float(inflection_abs_floor)
        self._min_curvature_points = int(min_curvature_points)
        self._max_recomputes = int(max_curve_recomputes)
        self._lots: dict[str, _LotStream] = {}

    # ------------------------------------------------------------------ dedup

    def _dedup_check(
        self,
        stream: _LotStream,
        segment_id: str,
        segment_index: int,
        idempotency_key: str,
        payload_digest: str,
    ) -> bool:
        """Return True for an idempotent replay; raise on conflicting retransmission."""
        prior_digest = stream.idem_digests.get(idempotency_key)
        if prior_digest is not None:
            if prior_digest != payload_digest:
                raise SegmentConflictError(
                    f"Idempotency key {idempotency_key} reused with a different segment payload"
                )
            return True
        prior_index = stream.segment_ids.get(segment_id)
        if prior_index is not None:
            if stream.segments[prior_index].payload_digest != payload_digest:
                raise SegmentConflictError(
                    f"Segment {segment_id} retransmitted with different content"
                )
            return True
        if segment_index in stream.segments:
            raise SegmentConflictError(
                f"Segment index {segment_index} of lot {stream.lot_id} already filled by "
                f"{stream.segments[segment_index].segment_id}"
            )
        return False

    # ------------------------------------------------------------------ curve

    def _union_readings(self, stream: _LotStream) -> tuple[RodSensorReading, ...]:
        return tuple(
            reading
            for index in sorted(stream.segments)
            for reading in stream.segments[index].readings
        )

    def _compute_curve(self, stream: _LotStream) -> None:
        readings = self._union_readings(stream)
        policy = stream.policy
        ingested = self._ingestor.ingest_and_slice(
            stream.lot_id, readings, stream.window, batch_size=stream.batch_size, pad_to_batch=True
        )
        norm_batch = self._normalizer.normalize_slices(stream.lot_id, ingested.slices, policy)
        agg = self._aggregator.aggregate_batch(stream.lot_id, norm_batch.samples, policy)
        shard_plan = self._gate.evaluate_shards(agg, policy)
        state = self._accumulator.init_state(policy)
        for idx in range(0, len(norm_batch.samples), stream.batch_size):
            state = self._accumulator.accumulate_micro_batch(
                state,
                norm_batch.samples[idx : idx + stream.batch_size],
                policy,
                shard_factors=shard_plan.shard_factors,
            )
        candidate = self._accumulator.finalize_lot(stream.lot_id, state, policy)
        verdict = self._gate.verify_commit_gate(candidate, shard_plan, policy)
        stream.last_candidate = candidate
        stream.last_plan = shard_plan
        stream.last_verdict = verdict
        stream.last_agg = agg

    # ------------------------------------------------------------------ warnings

    def _detect_inflection(self, profile: dict[int, float]) -> tuple[int | None, float, float]:
        """Strongest interior peak over contiguous segment triples, robust-z scored."""
        curvatures: dict[int, float] = {}
        for i in sorted(profile):
            if (i - 1) in profile and (i + 1) in profile:
                curvatures[i] = profile[i - 1] - 2.0 * profile[i] + profile[i + 1]
        if len(curvatures) < self._min_curvature_points:
            return None, 0.0, 0.0
        vals = list(curvatures.values())
        med = median(vals)
        mad = median([abs(v - med) for v in vals]) * 1.4826
        spread = max(mad, self._abs_floor)
        peaks = [(i, c) for i, c in curvatures.items() if c < 0.0]
        if not peaks:
            return None, 0.0, 0.0
        best_i, best_c = min(peaks, key=lambda kv: (kv[1], kv[0]))
        return best_i, abs(best_c) / spread, profile[best_i]

    def _append_warning(
        self,
        stream: _LotStream,
        status: str,
        mode: str,
        inflection_index: int,
        peak_rate: float,
        signal_z: float,
        completeness: float,
        reason: str,
    ) -> None:
        generation = len(stream.warnings) + 1
        stream.warnings.append(
            InflectionWarning(
                warning_id=f"{stream.lot_id}:IW-{generation:03d}",
                lot_id=stream.lot_id,
                generation=generation,
                status=status,
                mode=mode,
                inflection_index=inflection_index,
                peak_rate=peak_rate,
                signal_z=signal_z,
                completeness=completeness,
                curve_version=stream.curve_version,
                reason=reason,
            )
        )

    def _retract_active(self, stream: _LotStream, active: InflectionWarning, completeness: float, reason: str) -> None:
        stream.warnings[-1] = replace(
            active,
            status="RETRACTED",
            completeness=completeness,
            curve_version=stream.curve_version,
            reason=reason,
        )

    def _refresh_warning(self, stream: _LotStream) -> None:
        profile = {
            index: rec.mean_rate
            for index, rec in stream.segments.items()
            if rec.valid_samples > 0
        }
        peak_idx, signal_z, peak_rate = self._detect_inflection(profile)
        applied = len(stream.segments)
        completeness = applied / stream.total_segments
        is_final = applied >= stream.total_segments
        current = stream.warnings[-1] if stream.warnings else None
        active = current if current is not None and current.status == "ACTIVE" else None

        if peak_idx is None or signal_z < self._retract_z:
            if active is not None:
                reason = "no_significant_inflection" if peak_idx is None else "inflection_below_retract_band"
                self._retract_active(stream, active, completeness, reason)
            return

        if is_final:
            if signal_z < self._normal_z:
                if active is not None:
                    self._retract_active(stream, active, completeness, "inflection_not_confirmed_on_final_curve")
                return
            desired_mode = "FINAL"
        elif completeness >= self._high_water:
            if signal_z < self._normal_z:
                return
            desired_mode = "CONFIRMED"
        elif completeness >= self._floor:
            if signal_z < self._early_z:
                return
            desired_mode = "EARLY"
        else:
            return  # too incomplete to trust; the system waits rather than false-alarm

        if active is not None and active.inflection_index == peak_idx and active.mode == desired_mode:
            return
        if active is not None:
            stream.warnings[-1] = replace(active, status="UPDATED")
        self._append_warning(
            stream, "ACTIVE", desired_mode, peak_idx, peak_rate, signal_z,
            completeness, "inflection_confidence_threshold_met",
        )

    # ------------------------------------------------------------------ state

    def _state(self, stream: _LotStream) -> SegmentCurveState:
        candidate = stream.last_candidate
        agg = stream.last_agg
        profile = tuple(
            sorted(
                (index, rec.mean_rate)
                for index, rec in stream.segments.items()
                if rec.valid_samples > 0
            )
        )
        return SegmentCurveState(
            lot_id=stream.lot_id,
            status=stream.status,
            policy_version=stream.policy.policy_version,
            revision=stream.policy.revision,
            curve_version=stream.curve_version,
            applied_segments=len(stream.segments),
            total_segments=stream.total_segments,
            completeness=len(stream.segments) / stream.total_segments,
            valid_samples=candidate.valid_samples if candidate is not None else 0,
            weights=candidate.weights_after if candidate is not None else stream.policy.weights,
            bias=candidate.bias_after if candidate is not None else stream.policy.bias,
            global_mean_rate=agg.global_mean_rate if agg is not None else 0.0,
            growth_profile=profile,
            committed_revision=stream.committed_revision,
        )

    def _acceptance(
        self, stream: _LotStream, segment_id: str, segment_index: int, status: str, deduplicated: bool
    ) -> SegmentAcceptance:
        current = stream.warnings[-1] if stream.warnings else None
        active = current if current is not None and current.status == "ACTIVE" else None
        return SegmentAcceptance(
            lot_id=stream.lot_id,
            segment_id=segment_id,
            segment_index=segment_index,
            status=status,
            deduplicated=deduplicated,
            curve=self._state(stream),
            active_warning=active,
        )

    # ------------------------------------------------------------------ API

    def submit_segment(
        self,
        *,
        lot_id: str,
        segment_id: str,
        segment_index: int,
        total_segments: int,
        idempotency_key: str,
        payload_digest: str,
        readings: Sequence[RodSensorReading],
        window: WindowSpec,
        policy: PolicySnapshot,
        batch_size: int | None = None,
    ) -> SegmentAcceptance:
        if total_segments < 1:
            raise SegmentStateError("total_segments must be >= 1")
        if not 0 <= segment_index < total_segments:
            raise SegmentStateError(
                f"segment_index {segment_index} out of range for {total_segments} segments"
            )
        stream = self._lots.get(lot_id)
        if stream is not None and stream.status == "VOIDED":
            raise SegmentStateError(
                f"Segment stream {lot_id} was voided after policy rollback; unclosed old-policy segments are discarded"
            )
        if stream is not None:
            if self._dedup_check(stream, segment_id, segment_index, idempotency_key, payload_digest):
                return self._acceptance(stream, segment_id, segment_index, "DUPLICATE", True)
            if stream.status == "CLOSED":
                raise SegmentStateError(f"Lot {lot_id} segment stream is already closed")
            if window != stream.window:
                raise SegmentStateError(f"Lot {lot_id} segment window mismatch with stream window")
            if total_segments != stream.total_segments:
                raise SegmentStateError(
                    f"Lot {lot_id} total_segments {total_segments} != stream {stream.total_segments}"
                )
            if (
                policy.revision != stream.policy.revision
                or policy.policy_version != stream.policy.policy_version
            ):
                raise SegmentStateError(
                    f"Lot {lot_id} stream policy {stream.policy.policy_version}@{stream.policy.revision} "
                    f"is no longer active ({policy.policy_version}@{policy.revision})"
                )
        else:
            stream = _LotStream(
                lot_id, window, policy, total_segments, batch_size or self._batch_size
            )
            self._lots[lot_id] = stream

        accepted, _stats = self._ingestor.gate_window(readings, window)
        valid, _seen, _pad, _sent, _nonfin = self._normalizer.filter_valid_readings(accepted)
        if valid:
            total_weight = _compensated_total(item.sample_weight for item in valid)
            mean_rate = _compensated_total(item.sample_weight * item.deposit_rate_um_hr for item in valid) / total_weight
        else:
            total_weight = 0.0
            mean_rate = 0.0
        stream.segments[segment_index] = _SegmentRecord(
            segment_id,
            segment_index,
            idempotency_key,
            payload_digest,
            tuple(readings),
            len(valid),
            mean_rate,
            total_weight,
        )
        stream.segment_ids[segment_id] = segment_index
        stream.idem_digests[idempotency_key] = payload_digest
        stream.curve_version += 1

        applied = len(stream.segments)
        is_final = applied >= stream.total_segments
        # Checkpoint schedule bounds full curve recomputes to ~max_curve_recomputes per
        # stream (linear total cost for thousands of rod positions); completion always
        # forces an exact recompute so the committed curve matches the whole-furnace lot.
        interval = max(1, -(-stream.total_segments // self._max_recomputes))
        if is_final or (applied - stream.last_compute_applied) >= interval:
            self._compute_curve(stream)
            stream.last_compute_applied = applied
        self._refresh_warning(stream)
        return self._acceptance(stream, segment_id, segment_index, "APPLIED", False)

    def build_commit_package(self, lot_id: str) -> SegmentCommitPackage:
        stream = self._lots.get(lot_id)
        if stream is None:
            raise SegmentStateError(f"Unknown segment stream {lot_id}")
        if stream.status != "OPEN":
            raise SegmentStateError(f"Lot {lot_id} stream is {stream.status}, cannot commit")
        if len(stream.segments) < stream.total_segments:
            raise SegmentStateError(
                f"Lot {lot_id} incomplete: {len(stream.segments)}/{stream.total_segments} segments"
            )
        return SegmentCommitPackage(
            lot_id=stream.lot_id,
            window=stream.window,
            policy=stream.policy,
            readings=self._union_readings(stream),
            candidate=stream.last_candidate,
            shard_plan=stream.last_plan,
            verdict=stream.last_verdict,
        )

    def mark_closed(self, lot_id: str, committed_revision: int) -> None:
        stream = self._lots.get(lot_id)
        if stream is None:
            raise SegmentStateError(f"Unknown segment stream {lot_id}")
        if stream.status != "OPEN":
            raise SegmentStateError(f"Lot {lot_id} stream is {stream.status}, cannot close")
        stream.status = "CLOSED"
        stream.committed_revision = int(committed_revision)

    def void_open_lots(self, reason: str = "policy_rollback") -> tuple[str, ...]:
        """Void every unclosed stream; committed (CLOSED) lots are untouched."""
        voided: list[str] = []
        for lot_id in sorted(self._lots):
            stream = self._lots[lot_id]
            if stream.status != "OPEN":
                continue
            stream.status = "VOIDED"
            current = stream.warnings[-1] if stream.warnings else None
            if current is not None and current.status == "ACTIVE":
                completeness = len(stream.segments) / stream.total_segments
                self._retract_active(stream, current, completeness, f"stream_voided:{reason}")
            voided.append(lot_id)
        return tuple(voided)

    def get_state(self, lot_id: str) -> SegmentCurveState | None:
        stream = self._lots.get(lot_id)
        return self._state(stream) if stream is not None else None

    def list_states(self) -> list[SegmentCurveState]:
        return [self._state(self._lots[lot_id]) for lot_id in sorted(self._lots)]

    def list_warnings(self, lot_id: str | None = None) -> list[InflectionWarning]:
        if lot_id is not None:
            stream = self._lots.get(lot_id)
            return list(stream.warnings) if stream is not None else []
        warnings: list[InflectionWarning] = []
        for key in sorted(self._lots):
            warnings.extend(self._lots[key].warnings)
        return warnings
