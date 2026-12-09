from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .contracts import (
    CommitReceipt,
    IdempotencyConflictError,
    LotCommitRecord,
    OptimisticLockError,
    PolicyAuditEntry,
    PolicyNotFoundError,
    PolicySnapshot,
    PolicyVersionMismatchError,
    RetractReceipt,
    RollbackReceipt,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS policy_revisions ("
    "revision INTEGER PRIMARY KEY, policy_version TEXT NOT NULL, status TEXT NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, "
    "params_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, restored_from_revision INTEGER);"
    "CREATE TABLE IF NOT EXISTS lot_commits ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, lot_id TEXT NOT NULL UNIQUE, "
    "idempotency_key TEXT NOT NULL UNIQUE, payload_digest TEXT NOT NULL, "
    "policy_version TEXT NOT NULL, base_revision INTEGER NOT NULL, "
    "committed_revision INTEGER NOT NULL, status TEXT NOT NULL, "
    "valid_samples INTEGER NOT NULL, quarantined_shards INTEGER NOT NULL, "
    "downweighted_shards INTEGER NOT NULL, gate_decision TEXT NOT NULL, "
    "weights_after_json TEXT NOT NULL, bias_after REAL NOT NULL, created_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS policy_audit_log ("
    "audit_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, "
    "policy_version TEXT NOT NULL, revision INTEGER NOT NULL, lot_id TEXT NOT NULL, "
    "detail TEXT NOT NULL, metadata_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
)


def _now_ms() -> int:
    return int(time.time() * 1000)


class CvdVersionWalStore:
    """SQLite WAL policy version ledger, checkpoint store, and idempotent commit log."""

    def __init__(self, db_path: str | Path = ":memory:", initial_policy: PolicySnapshot | None = None) -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._ensure_seed_policy(initial_policy)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def _init_schema(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def _ensure_seed_policy(self, initial_policy: PolicySnapshot | None) -> None:
        with self._lock:
            if self._conn.execute("SELECT 1 FROM policy_revisions LIMIT 1").fetchone() is not None:
                return
            snap = initial_policy or PolicySnapshot(
                "cvd-v1.0", 1, "ACTIVE", (0.42, 0.31, -0.18, 0.14), 0.25, 0,
                0.08, 0.96, 0.002, 2.5, 4.5, 2.4, 0.35, 1e-6, _now_ms(),
            )
            self._insert_revision(snap)
            self._append_audit("POLICY_SEED", snap.policy_version, snap.revision, "", "Initialized policy ledger", {"step_count": snap.step_count})
            self._conn.commit()

    def _row_to_snapshot(self, row: sqlite3.Row) -> PolicySnapshot:
        p = json.loads(row["params_json"])
        return PolicySnapshot(
            row["policy_version"], int(row["revision"]), row["status"],
            tuple(float(v) for v in json.loads(row["weights_json"])),
            float(row["bias"]), int(row["step_count"]),
            float(p["learning_rate"]), float(p["lr_decay_gamma"]), float(p["l2_regularization"]),
            float(p["gradient_clip_norm"]), float(p["popcorn_z_quarantine"]), float(p["popcorn_z_attenuate"]),
            float(p["long_tail_floor_weight"]), float(p["min_scale_floor"]),
            int(row["created_at_ms"]), row["restored_from_revision"],
        )

    def _insert_revision(self, snap: PolicySnapshot) -> None:
        params = {
            "learning_rate": snap.learning_rate, "lr_decay_gamma": snap.lr_decay_gamma,
            "l2_regularization": snap.l2_regularization, "gradient_clip_norm": snap.gradient_clip_norm,
            "popcorn_z_quarantine": snap.popcorn_z_quarantine, "popcorn_z_attenuate": snap.popcorn_z_attenuate,
            "long_tail_floor_weight": snap.long_tail_floor_weight, "min_scale_floor": snap.min_scale_floor,
        }
        self._conn.execute(
            "INSERT INTO policy_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (snap.revision, snap.policy_version, snap.status, json.dumps(list(snap.weights)),
             snap.bias, snap.step_count, json.dumps(params, sort_keys=True),
             snap.created_at_ms or _now_ms(), snap.restored_from_revision),
        )

    def _append_audit(self, event_type: str, policy_version: str, revision: int, lot_id: str, detail: str, metadata: dict[str, object] | None = None) -> None:
        self._conn.execute(
            "INSERT INTO policy_audit_log (event_type, policy_version, revision, lot_id, detail, metadata_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (event_type, policy_version, revision, lot_id, detail, json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True), _now_ms()),
        )

    def get_active_snapshot(self) -> PolicySnapshot:
        with self._lock:
            row = self._conn.execute("SELECT * FROM policy_revisions WHERE status = 'ACTIVE' ORDER BY revision DESC LIMIT 1").fetchone()
            if row is None:
                raise PolicyNotFoundError("No active CVD policy revision found")
            return self._row_to_snapshot(row)

    def get_revision(self, revision: int) -> PolicySnapshot:
        with self._lock:
            row = self._conn.execute("SELECT * FROM policy_revisions WHERE revision = ?", (revision,)).fetchone()
            if row is None:
                raise PolicyNotFoundError(f"Policy revision {revision} not found")
            return self._row_to_snapshot(row)

    def publish_policy_version(self, new_policy_version: str, expected_revision: int, updates: dict[str, float] | None = None) -> PolicySnapshot:
        with self._write_tx():
            active = self.get_active_snapshot()
            if active.revision != expected_revision:
                raise OptimisticLockError(f"Expected revision {expected_revision}, active is {active.revision}")
            params = dict(updates or {})
            new_rev = active.revision + 1
            self._conn.execute("UPDATE policy_revisions SET status = 'SUPERSEDED' WHERE revision = ?", (active.revision,))
            next_snap = active.evolve(
                policy_version=new_policy_version, revision=new_rev, status="ACTIVE",
                created_at_ms=_now_ms(), restored_from_revision=None,
                **{k: float(v) for k, v in params.items() if hasattr(active, k)},
            )
            self._insert_revision(next_snap)
            self._append_audit("POLICY_PUBLISH", next_snap.policy_version, new_rev, "", f"Published {new_policy_version}", params)
            return next_snap

    def commit_lot(
        self, *, lot_id: str, idempotency_key: str, payload_digest: str, policy_version: str,
        expected_revision: int, valid_samples: int, quarantined_shards: int,
        downweighted_shards: int, gate_decision: str, weights_after: tuple[float, ...],
        bias_after: float, step_increment: int,
    ) -> CommitReceipt:
        with self._write_tx():
            existing = self._conn.execute("SELECT * FROM lot_commits WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest:
                    raise IdempotencyConflictError(f"Idempotency key {idempotency_key} digest mismatch")
                active = self.get_active_snapshot()
                return CommitReceipt(
                    existing["status"], existing["lot_id"], existing["idempotency_key"],
                    int(existing["committed_revision"]), existing["policy_version"], True,
                    tuple(float(v) for v in json.loads(existing["weights_after_json"])),
                    float(existing["bias_after"]), active.step_count,
                )
            active = self.get_active_snapshot()
            if active.policy_version != policy_version:
                raise PolicyVersionMismatchError(f"Policy {policy_version} != active {active.policy_version}")
            if active.revision != expected_revision:
                raise OptimisticLockError(f"Expected revision {expected_revision}, active is {active.revision}")
            new_rev = active.revision + 1
            self._conn.execute("UPDATE policy_revisions SET status = 'SUPERSEDED' WHERE revision = ?", (active.revision,))
            next_snap = active.evolve(
                revision=new_rev, status="ACTIVE", weights=tuple(float(v) for v in weights_after),
                bias=float(bias_after), step_count=active.step_count + int(step_increment),
                created_at_ms=_now_ms(), restored_from_revision=None,
            )
            self._insert_revision(next_snap)
            self._conn.execute(
                "INSERT INTO lot_commits (lot_id, idempotency_key, payload_digest, policy_version, base_revision, committed_revision, status, valid_samples, quarantined_shards, downweighted_shards, gate_decision, weights_after_json, bias_after, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (lot_id, idempotency_key, payload_digest, policy_version, expected_revision, new_rev,
                 "COMMITTED", int(valid_samples), int(quarantined_shards), int(downweighted_shards),
                 gate_decision, json.dumps(list(next_snap.weights)), next_snap.bias, _now_ms()),
            )
            self._append_audit("LOT_COMMIT", next_snap.policy_version, new_rev, lot_id, f"Committed {lot_id} ({gate_decision})",
                               {"valid_samples": valid_samples, "quarantined_shards": quarantined_shards, "downweighted_shards": downweighted_shards})
            return CommitReceipt("COMMITTED", lot_id, idempotency_key, new_rev, next_snap.policy_version, False, next_snap.weights, next_snap.bias, next_snap.step_count)

    def _freeze_after(self, cutoff_revision: int, inclusive_revisions: bool) -> tuple[str, ...]:
        frozen_rows = self._conn.execute(
            "SELECT lot_id FROM lot_commits WHERE committed_revision > ? AND status = 'COMMITTED' ORDER BY committed_revision",
            (cutoff_revision,),
        ).fetchall()
        self._conn.execute("UPDATE lot_commits SET status = 'FROZEN' WHERE committed_revision > ? AND status = 'COMMITTED'", (cutoff_revision,))
        op = ">=" if inclusive_revisions else ">"
        self._conn.execute(f"UPDATE policy_revisions SET status = 'ROLLED_BACK' WHERE revision {op} ?", (cutoff_revision,))
        return tuple(r["lot_id"] for r in frozen_rows)

    def rollback_to_revision(self, target_revision: int, reason: str = "operator_rollback") -> RollbackReceipt:
        with self._write_tx():
            active = self.get_active_snapshot()
            target = self.get_revision(target_revision)
            frozen_lots = self._freeze_after(target_revision, inclusive_revisions=False)
            new_rev = active.revision + 1
            restored = target.evolve(revision=new_rev, status="ACTIVE", created_at_ms=_now_ms(), restored_from_revision=target_revision)
            self._insert_revision(restored)
            self._append_audit("POLICY_ROLLBACK", restored.policy_version, new_rev, "", reason,
                               {"target_revision": target_revision, "previous_revision": active.revision, "frozen_lots": list(frozen_lots)})
            return RollbackReceipt(active.revision, new_rev, target_revision, frozen_lots, restored)

    def retract_lot(self, lot_id: str, reason: str = "late_lot_retraction") -> RetractReceipt:
        with self._write_tx():
            lot_row = self._conn.execute("SELECT * FROM lot_commits WHERE lot_id = ?", (lot_id,)).fetchone()
            if lot_row is None:
                raise PolicyNotFoundError(f"Lot {lot_id} not found")
            base_rev, committed_rev = int(lot_row["base_revision"]), int(lot_row["committed_revision"])
            active = self.get_active_snapshot()
            target = self.get_revision(base_rev)
            self._conn.execute("UPDATE lot_commits SET status = 'RETRACTED' WHERE lot_id = ?", (lot_id,))
            frozen_lots = self._freeze_after(committed_rev, inclusive_revisions=True)
            new_rev = active.revision + 1
            restored = target.evolve(revision=new_rev, status="ACTIVE", created_at_ms=_now_ms(), restored_from_revision=base_rev)
            self._insert_revision(restored)
            self._append_audit("LOT_RETRACT", restored.policy_version, new_rev, lot_id, reason,
                               {"retracted_revision": committed_rev, "restored_from_revision": base_rev, "frozen_lots": list(frozen_lots)})
            return RetractReceipt(lot_id, new_rev, base_rev, frozen_lots, restored)

    def list_commits(self, limit: int = 50) -> list[LotCommitRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM lot_commits ORDER BY committed_revision DESC LIMIT ?", (limit,)).fetchall()
            return [
                LotCommitRecord(
                    r["lot_id"], r["idempotency_key"], r["payload_digest"], r["policy_version"],
                    int(r["base_revision"]), int(r["committed_revision"]), r["status"], int(r["valid_samples"]),
                    int(r["quarantined_shards"]), int(r["downweighted_shards"]), r["gate_decision"],
                    tuple(float(v) for v in json.loads(r["weights_after_json"])), float(r["bias_after"]), int(r["created_at_ms"]),
                )
                for r in rows
            ]

    def list_audit_entries(self, limit: int = 50) -> list[PolicyAuditEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM policy_audit_log ORDER BY audit_id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PolicyAuditEntry(int(r["audit_id"]), r["event_type"], r["policy_version"], int(r["revision"]),
                                 r["lot_id"], r["detail"], int(r["created_at_ms"]), json.loads(r["metadata_json"]))
                for r in rows
            ]
