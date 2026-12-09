from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Mapping

from poly_cvd_deposit.belljar_lot_in import BelljarLotIngestor, RodSensorReading, WindowSpec, parse_reading
from poly_cvd_deposit.cvd_version_wal import (
    CvdVersionWalStore,
    PolicySnapshot,
    PolicyVersionMismatchError,
    RetractReceipt,
    RollbackReceipt,
)
from poly_cvd_deposit.deposition_accum import DepositionGradientAccumulator
from poly_cvd_deposit.popcorn_defect_gate import PopcornDefectGate
from poly_cvd_deposit.rod_bench_replay import RodBenchReplaySuite
from poly_cvd_deposit.rod_bench_replay.service import generate_synthetic_readings
from poly_cvd_deposit.rod_canonical_agg import RodCanonicalAggregator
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


def _compute_payload_digest(
    lot_id: str,
    window: WindowSpec,
    readings: list[RodSensorReading],
) -> str:
    canonical = sorted(readings, key=lambda r: (1 if r.is_padding else 0, r.canonical_key()))
    payload = {
        "lot_id": lot_id,
        "window": [window.window_start_ms, window.window_end_ms, window.late_grace_ms],
        "readings": [
            [
                r.reading_id,
                r.furnace_id,
                r.rod_slot,
                r.timestamp_ms,
                r.tcs_h2_ratio,
                r.rod_temp_c,
                r.current_density,
                r.chamber_kpa,
                r.deposit_rate_um_hr,
                r.sample_weight,
                r.is_padding,
            ]
            for r in canonical
        ],
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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

    @property
    def wal(self) -> CvdVersionWalStore:
        return self._wal

    @property
    def bench_suite(self) -> RodBenchReplaySuite:
        return self._bench_suite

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

    def rollback_policy(self, target_revision: int, reason: str = "operator_rollback") -> RollbackReceipt:
        return self._wal.rollback_to_revision(target_revision, reason=reason)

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
            "rollback_frozen_lots": list(rollback.frozen_lots),
            "active_after_rollback": rollback.snapshot.to_dict(),
            "five_way_parity": parity.to_dict(),
        }
