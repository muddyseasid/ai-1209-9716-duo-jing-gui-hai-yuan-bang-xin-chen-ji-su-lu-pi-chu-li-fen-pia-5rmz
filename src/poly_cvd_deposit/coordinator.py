from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Iterable, Mapping

from poly_cvd_deposit.belljar_lot_in import BelljarLotIngestor, RodSensorReading, WindowSpec, parse_reading
from poly_cvd_deposit.cvd_version_wal import (
    CvdVersionWalStore,
    OptimisticLockError,
    PolicySnapshot,
    PolicyVersionMismatchError,
    RetractReceipt,
)
from poly_cvd_deposit.deposition_accum import DepositionGradientAccumulator
from poly_cvd_deposit.popcorn_defect_gate import PopcornDefectGate
from poly_cvd_deposit.rod_bench_replay import RodBenchReplaySuite
from poly_cvd_deposit.rod_bench_replay.service import generate_synthetic_readings
from poly_cvd_deposit.rod_canonical_agg import RodCanonicalAggregator
from poly_cvd_deposit.rod_segment_relay import RodSegmentRelay
from poly_cvd_deposit.trichloro_norm import TrichloroNormalizer


def _load_defaults(config_path: str | Path | None = None) -> dict[str, object]:
    if config_path is not None:
        target = Path(config_path)
    else:
        target = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if target.is_file():
        return json.loads(target.read_text(encoding="utf-8"))
    return {}


def _build_initial_policy(cfg: dict[str, object]) -> PolicySnapshot:
    weights_raw = cfg.get("default_weights", [0.42, 0.31, -0.18, 0.14])
    return PolicySnapshot(
        policy_version=str(cfg.get("policy_version", "cvd-v1.0")),
        revision=1,
        status="ACTIVE",
        weights=tuple(float(v) for v in weights_raw),
        bias=float(cfg.get("default_bias", 0.25)),
        step_count=0,
        learning_rate=float(cfg.get("learning_rate", 0.08)),
        lr_decay_gamma=float(cfg.get("lr_decay_gamma", 0.96)),
        l2_regularization=float(cfg.get("l2_regularization", 0.002)),
        gradient_clip_norm=float(cfg.get("gradient_clip_norm", 2.5)),
        popcorn_z_quarantine=float(cfg.get("popcorn_z_quarantine", 4.5)),
        popcorn_z_attenuate=float(cfg.get("popcorn_z_attenuate", 2.4)),
        long_tail_floor_weight=float(cfg.get("long_tail_floor_weight", 0.35)),
        min_scale_floor=float(cfg.get("min_scale_floor", 1e-6)),
    )


def _reading_digest_row(reading: RodSensorReading) -> list[object]:
    return [
        reading.reading_id,
        reading.furnace_id,
        reading.rod_slot,
        reading.timestamp_ms,
        reading.tcs_h2_ratio,
        reading.rod_temp_c,
        reading.current_density,
        reading.chamber_kpa,
        reading.deposit_rate_um_hr,
        reading.sample_weight,
        reading.is_padding,
    ]


def _canonical_readings(readings: list[RodSensorReading]) -> list[RodSensorReading]:
    return sorted(readings, key=lambda r: (1 if r.is_padding else 0, r.canonical_key()))


def _compute_payload_digest(
    lot_id: str,
    window: WindowSpec,
    readings: list[RodSensorReading],
) -> str:
    canonical = _canonical_readings(readings)
    payload = {
        "lot_id": lot_id,
        "window": [window.window_start_ms, window.window_end_ms, window.late_grace_ms],
        "readings": [_reading_digest_row(r) for r in canonical],
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _compute_segment_digest(
    lot_id: str,
    segment_id: str,
    segment_index: int,
    total_segments: int,
    window: WindowSpec,
    readings: list[RodSensorReading],
) -> str:
    canonical = _canonical_readings(readings)
    payload = {
        "lot_id": lot_id,
        "segment_id": segment_id,
        "segment_index": segment_index,
        "total_segments": total_segments,
        "window": [window.window_start_ms, window.window_end_ms, window.late_grace_ms],
        "readings": [_reading_digest_row(r) for r in canonical],
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _craft_inflection_segments(
    rates: tuple[float, ...] = (10.0, 11.0, 12.5, 11.5, 10.5, 10.0),
    per_segment: int = 4,
    base_ts_ms: int = 1_720_000_000_000,
) -> tuple[list[list[RodSensorReading]], WindowSpec]:
    """Deterministic per-segment constant-rate readings with a clear mid-run growth peak."""
    segments: list[list[RodSensorReading]] = []
    for seg_idx, rate in enumerate(rates):
        rows: list[RodSensorReading] = []
        for j in range(per_segment):
            rows.append(
                RodSensorReading(
                    reading_id=f"IW-{seg_idx:02d}-{j:02d}",
                    furnace_id=f"BJ-0{(j % 3) + 1}",
                    rod_slot=f"ROD-{(j % 4) + 1:02d}",
                    timestamp_ms=base_ts_ms + seg_idx * 10_000 + j * 100,
                    tcs_h2_ratio=0.18 + 0.004 * (j % 5),
                    rod_temp_c=1080.0 + (j % 7),
                    current_density=1.45 + 0.01 * (j % 3),
                    chamber_kpa=450.0 + (j % 4),
                    deposit_rate_um_hr=rate,
                    sample_weight=1.0,
                    is_padding=False,
                )
            )
        segments.append(rows)
    window = WindowSpec(base_ts_ms - 1_000, base_ts_ms + len(rates) * 10_000 + 5_000, late_grace_ms=2_000)
    return segments, window


class PolyCvdCoordinator:
    """End-to-end orchestrator wiring ingestion, normalization, aggregation, accumulation, gate, and WAL."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        cfg = _load_defaults(config_path)
        resolved_db = str(db_path if db_path is not None else os.environ.get("CVD_DB_PATH", ":memory:"))
        self._micro_batch_size = int(cfg.get("micro_batch_size", 16))
        self._sentinels = tuple(float(v) for v in cfg.get("sentinel_values", [-9999.0, -999.0, 99999.0]))
        self._wal = CvdVersionWalStore(resolved_db, initial_policy=_build_initial_policy(cfg))
        self._ingestor = BelljarLotIngestor(default_batch_size=self._micro_batch_size)
        self._normalizer = TrichloroNormalizer(sentinels=self._sentinels)
        self._aggregator = RodCanonicalAggregator()
        self._accumulator = DepositionGradientAccumulator()
        self._gate = PopcornDefectGate()
        self._bench_suite = RodBenchReplaySuite()
        self._segment_relay = RodSegmentRelay(
            self._ingestor,
            self._normalizer,
            self._aggregator,
            self._accumulator,
            self._gate,
            batch_size=self._micro_batch_size,
            min_completeness_floor=float(cfg.get("segment_min_completeness_floor", 0.5)),
            high_water_completeness=float(cfg.get("segment_high_water_completeness", 0.75)),
            early_z=float(cfg.get("segment_early_z", 4.0)),
            normal_z=float(cfg.get("segment_normal_z", 2.5)),
            retract_z=float(cfg.get("segment_retract_z", 1.5)),
            inflection_abs_floor=float(cfg.get("segment_inflection_abs_floor", 0.05)),
            min_curvature_points=int(cfg.get("segment_min_curvature_points", 3)),
            max_curve_recomputes=int(cfg.get("segment_max_curve_recomputes", 32)),
        )

    @property
    def wal(self) -> CvdVersionWalStore:
        return self._wal

    @property
    def bench_suite(self) -> RodBenchReplaySuite:
        return self._bench_suite

    @property
    def segment_relay(self) -> RodSegmentRelay:
        return self._segment_relay

    def close(self) -> None:
        self._wal.close()

    def get_state(self) -> dict[str, object]:
        snap = self._wal.get_active_snapshot()
        commits = self._wal.list_commits(limit=10)
        return {
            "active_policy": snap.to_dict(),
            "recent_commit_count": len(commits),
            "latest_commit": commits[0].to_dict() if commits else None,
        }

    def get_audit(self, limit: int = 50) -> dict[str, object]:
        commits = self._wal.list_commits(limit=limit)
        entries = self._wal.list_audit_entries(limit=limit)
        return {
            "commits": [c.to_dict() for c in commits],
            "audit_entries": [e.to_dict() for e in entries],
        }

    def publish_policy(
        self,
        new_policy_version: str,
        expected_revision: int,
        updates: dict[str, float] | None = None,
    ) -> PolicySnapshot:
        return self._wal.publish_policy_version(new_policy_version, expected_revision, updates)

    def rollback_policy(self, target_revision: int, reason: str = "operator_rollback") -> dict[str, object]:
        receipt = self._wal.rollback_to_revision(target_revision, reason=reason)
        voided = self._segment_relay.void_open_lots(reason=f"policy_rollback:{reason}")
        return {"receipt": receipt, "voided_segment_lots": voided}

    def get_segment_state(self, lot_id: str) -> dict[str, object] | None:
        state = self._segment_relay.get_state(lot_id)
        if state is None:
            return None
        return {
            "curve": state.to_dict(),
            "warnings": [w.to_dict() for w in self._segment_relay.list_warnings(lot_id)],
        }

    def list_segment_states(self) -> list[dict[str, object]]:
        return [state.to_dict() for state in self._segment_relay.list_states()]

    def get_segment_warnings(self, lot_id: str | None = None) -> list[dict[str, object]]:
        return [w.to_dict() for w in self._segment_relay.list_warnings(lot_id)]

    def process_segment(
        self,
        lot_id: str,
        segment_id: str,
        segment_index: int,
        total_segments: int,
        readings: Iterable[RodSensorReading | Mapping[str, object]],
        window: WindowSpec | Mapping[str, int],
        *,
        idempotency_key: str | None = None,
        expected_revision: int | None = None,
        batch_size: int | None = None,
        lot_idempotency_key: str | None = None,
    ) -> dict[str, object]:
        win = (
            window
            if isinstance(window, WindowSpec)
            else WindowSpec(
                window_start_ms=int(window["window_start_ms"]),
                window_end_ms=int(window["window_end_ms"]),
                late_grace_ms=int(window.get("late_grace_ms", 0)),
            )
        )
        parsed = [parse_reading(r) for r in readings]
        digest = _compute_segment_digest(lot_id, segment_id, segment_index, total_segments, win, parsed)
        idem_key = idempotency_key or f"{lot_id}:{segment_id}:{digest[:16]}"
        policy = self._wal.get_active_snapshot()
        exp_rev = policy.revision if expected_revision is None else int(expected_revision)
        if exp_rev != policy.revision:
            raise OptimisticLockError(f"Expected revision {exp_rev}, active is {policy.revision}")

        acceptance = self._segment_relay.submit_segment(
            lot_id=lot_id,
            segment_id=segment_id,
            segment_index=segment_index,
            total_segments=total_segments,
            idempotency_key=idem_key,
            payload_digest=digest,
            readings=parsed,
            window=win,
            policy=policy,
            batch_size=batch_size,
        )

        commit_dict: dict[str, object] | None = None
        curve = acceptance.curve
        if curve.completeness >= 1.0 and curve.status == "OPEN":
            package = self._segment_relay.build_commit_package(lot_id)
            if not package.verdict.allowed:
                raise PolicyVersionMismatchError(f"Commit gate rejected lot {lot_id}: {package.verdict.reason}")
            union_digest = _compute_payload_digest(lot_id, win, list(package.readings))
            lot_key = lot_idempotency_key or f"{lot_id}:{union_digest[:16]}"
            receipt = self._wal.commit_lot(
                lot_id=lot_id,
                idempotency_key=lot_key,
                payload_digest=union_digest,
                policy_version=package.policy.policy_version,
                expected_revision=package.policy.revision,
                valid_samples=package.candidate.valid_samples,
                quarantined_shards=package.shard_plan.quarantined_count,
                downweighted_shards=package.shard_plan.downweighted_count,
                gate_decision=package.verdict.decision,
                weights_after=package.candidate.weights_after,
                bias_after=package.candidate.bias_after,
                step_increment=package.candidate.step_increment,
            )
            self._segment_relay.mark_closed(lot_id, receipt.revision)
            curve = self._segment_relay.get_state(lot_id)
            commit_dict = {
                "status": receipt.status,
                "deduplicated": receipt.deduplicated,
                "revision": receipt.revision,
                "policy_version": receipt.policy_version,
                "weights": list(receipt.weights),
                "bias": receipt.bias,
                "step_count": receipt.step_count,
                "gate": package.verdict.to_dict(),
            }

        return {
            "lot_id": lot_id,
            "segment_id": acceptance.segment_id,
            "segment_index": acceptance.segment_index,
            "segment_status": acceptance.status,
            "deduplicated": acceptance.deduplicated,
            "curve": curve.to_dict(),
            "warning": acceptance.active_warning.to_dict() if acceptance.active_warning is not None else None,
            "warnings": [w.to_dict() for w in self._segment_relay.list_warnings(lot_id)],
            "committed": commit_dict is not None,
            "commit": commit_dict,
        }

    def retract_lot(self, lot_id: str, reason: str = "late_lot_retraction") -> RetractReceipt:
        return self._wal.retract_lot(lot_id, reason=reason)

    def process_lot(
        self,
        lot_id: str,
        readings: Iterable[RodSensorReading | Mapping[str, object]],
        window: WindowSpec | Mapping[str, int],
        *,
        idempotency_key: str | None = None,
        expected_revision: int | None = None,
        batch_size: int | None = None,
    ) -> dict[str, object]:
        win = (
            window
            if isinstance(window, WindowSpec)
            else WindowSpec(
                window_start_ms=int(window["window_start_ms"]),
                window_end_ms=int(window["window_end_ms"]),
                late_grace_ms=int(window.get("late_grace_ms", 0)),
            )
        )
        parsed = [parse_reading(r) for r in readings]
        digest = _compute_payload_digest(lot_id, win, parsed)
        idem_key = idempotency_key or f"{lot_id}:{digest[:16]}"
        policy = self._wal.get_active_snapshot()
        exp_rev = policy.revision if expected_revision is None else int(expected_revision)

        chunk_size = batch_size or self._micro_batch_size
        ingested = self._ingestor.ingest_and_slice(
            lot_id,
            parsed,
            win,
            batch_size=chunk_size,
            pad_to_batch=True,
        )
        norm_batch = self._normalizer.normalize_slices(lot_id, ingested.slices, policy)
        agg = self._aggregator.aggregate_batch(lot_id, norm_batch.samples, policy)
        shard_plan = self._gate.evaluate_shards(agg, policy)

        state = self._accumulator.init_state(policy)
        for idx in range(0, len(norm_batch.samples), chunk_size):
            chunk = norm_batch.samples[idx : idx + chunk_size]
            state = self._accumulator.accumulate_micro_batch(
                state,
                chunk,
                policy,
                shard_factors=shard_plan.shard_factors,
            )
        candidate = self._accumulator.finalize_lot(lot_id, state, policy)
        verdict = self._gate.verify_commit_gate(candidate, shard_plan, self._wal.get_active_snapshot())
        if not verdict.allowed:
            raise PolicyVersionMismatchError(f"Commit gate rejected lot {lot_id}: {verdict.reason}")

        receipt = self._wal.commit_lot(
            lot_id=lot_id,
            idempotency_key=idem_key,
            payload_digest=digest,
            policy_version=policy.policy_version,
            expected_revision=exp_rev,
            valid_samples=candidate.valid_samples,
            quarantined_shards=shard_plan.quarantined_count,
            downweighted_shards=shard_plan.downweighted_count,
            gate_decision=verdict.decision,
            weights_after=candidate.weights_after,
            bias_after=candidate.bias_after,
            step_increment=candidate.step_increment,
        )
        return {
            "lot_id": receipt.lot_id,
            "status": receipt.status,
            "deduplicated": receipt.deduplicated,
            "revision": receipt.revision,
            "policy_version": receipt.policy_version,
            "weights": list(receipt.weights),
            "bias": receipt.bias,
            "step_count": receipt.step_count,
            "gate": verdict.to_dict(),
            "reject_stats": ingested.reject_stats.to_dict(),
            "isolation": norm_batch.isolation.to_dict(),
            "global_mean_rate": agg.global_mean_rate,
            "shard_assessments": [a.to_dict() for a in shard_plan.assessments],
        }

    def run_demo(self) -> dict[str, object]:
        readings_a, win_a = generate_synthetic_readings(40, seed=11, include_faults=True)
        res_a = self.process_lot("LOT-DEMO-A", readings_a, win_a, idempotency_key="demo-a-1")
        replay_a = self.process_lot(
            "LOT-DEMO-A",
            readings_a,
            win_a,
            idempotency_key="demo-a-1",
            expected_revision=1,
        )
        readings_b, win_b = generate_synthetic_readings(30, seed=22, include_faults=False)
        res_b = self.process_lot("LOT-DEMO-B", readings_b, win_b, idempotency_key="demo-b-1")
        rollback = self.rollback_policy(target_revision=res_a["revision"], reason="demo_rollback_check")
        parity = self._bench_suite.verify_five_way_parity("LOT-DEMO-PARITY", readings_a, win_a)
        return {
            "demo_lot_a": res_a,
            "idempotent_replay_deduplicated": replay_a["deduplicated"],
            "demo_lot_b": res_b,
            "rollback_frozen_lots": list(rollback["receipt"].frozen_lots),
            "voided_segment_lots": list(rollback["voided_segment_lots"]),
            "active_after_rollback": rollback["receipt"].snapshot.to_dict(),
            "five_way_parity": parity.to_dict(),
        }

    def run_segment_replay(self, items: int = 240, num_segments: int = 6, seed: int = 7) -> dict[str, object]:
        """Segmented-reporting replay: shuffled + duplicated segments, whole-furnace parity,
        inflection warning ledger, and rollback voiding of an unclosed stream."""
        readings, window = generate_synthetic_readings(items, seed=seed, include_faults=False)

        ref_coord = PolyCvdCoordinator(db_path=":memory:")
        try:
            whole = ref_coord.process_lot("LOT-SEG-REF", readings, window, idempotency_key="seg-ref-whole")
        finally:
            ref_coord.close()

        seg_size = max(1, (items + num_segments - 1) // num_segments)
        chunks = [readings[i : i + seg_size] for i in range(0, items, seg_size)]
        total_segments = len(chunks)
        order = list(range(total_segments))
        random.Random(seed).shuffle(order)
        submissions: list[int] = []
        for idx in order:
            submissions.append(idx)
            if idx % 2 == 0:
                submissions.append(idx)  # retransmitted duplicate
        submissions.append(order[0])  # late retransmission after close

        last: dict[str, object] | None = None
        duplicates = 0
        for sidx in submissions:
            last = self.process_segment(
                "LOT-SEG",
                f"SEG-{sidx:03d}",
                sidx,
                total_segments,
                chunks[sidx],
                window,
                idempotency_key=f"seg-replay-{sidx}",
            )
            if last["deduplicated"]:
                duplicates += 1

        final_curve = last["curve"]
        weight_diffs = [abs(a - b) for a, b in zip(final_curve["weights"], whole["weights"])]
        parity_max = max(weight_diffs + [abs(final_curve["bias"] - whole["bias"])])
        parity_passed = parity_max <= 1e-11

        warn_readings, warn_window = _craft_inflection_segments()
        warn_lot = "LOT-SEG-WARN"
        warn_total = len(warn_readings)
        for sidx, seg_readings in enumerate(warn_readings):
            self.process_segment(
                warn_lot,
                f"WARN-SEG-{sidx}",
                sidx,
                warn_total,
                seg_readings,
                warn_window,
                idempotency_key=f"warn-seg-{sidx}",
            )
        warning_ledger = self.get_segment_warnings(warn_lot)

        open_readings, open_window = generate_synthetic_readings(24, seed=seed + 100, include_faults=False)
        self.process_segment(
            "LOT-SEG-OPEN",
            "OPEN-SEG-0",
            0,
            2,
            open_readings[:12],
            open_window,
            idempotency_key="open-seg-0",
        )
        active_rev = self._wal.get_active_snapshot().revision
        rollback = self.rollback_policy(target_revision=active_rev, reason="segment_replay_rollback")
        voided_state = self.get_segment_state("LOT-SEG-OPEN")

        return {
            "items": items,
            "total_segments": total_segments,
            "duplicate_submissions": duplicates,
            "parity_passed": parity_passed,
            "parity_max_diff": parity_max,
            "segment_final_weights": list(final_curve["weights"]),
            "whole_furnace_weights": list(whole["weights"]),
            "segment_committed_revision": final_curve["committed_revision"],
            "warning_lot": warn_lot,
            "warning_ledger": warning_ledger,
            "rollback_voided_lots": list(rollback["voided_segment_lots"]),
            "voided_stream_status": voided_state["curve"]["status"] if voided_state else None,
        }
