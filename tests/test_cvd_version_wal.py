import tempfile
import unittest
from pathlib import Path

from poly_cvd_deposit.cvd_version_wal import (
    CvdVersionWalStore,
    IdempotencyConflictError,
    OptimisticLockError,
)


class TestCvdVersionWal(unittest.TestCase):
    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        wal = CvdVersionWalStore(":memory:")
        try:
            r1 = wal.commit_lot(
                lot_id="LOT-1",
                idempotency_key="key-1",
                payload_digest="digest-a",
                policy_version="cvd-v1.0",
                expected_revision=1,
                valid_samples=10,
                quarantined_shards=0,
                downweighted_shards=0,
                gate_decision="COMMIT_APPROVED",
                weights_after=(0.45, 0.31, -0.18, 0.14),
                bias_after=0.30,
                step_increment=1,
            )
            r2 = wal.commit_lot(
                lot_id="LOT-1",
                idempotency_key="key-1",
                payload_digest="digest-a",
                policy_version="cvd-v1.0",
                expected_revision=1,
                valid_samples=10,
                quarantined_shards=0,
                downweighted_shards=0,
                gate_decision="COMMIT_APPROVED",
                weights_after=(0.45, 0.31, -0.18, 0.14),
                bias_after=0.30,
                step_increment=1,
            )
            self.assertFalse(r1.deduplicated)
            self.assertTrue(r2.deduplicated)
            self.assertEqual(r1.revision, r2.revision)
            self.assertEqual(wal.get_active_snapshot().revision, 2)
        finally:
            wal.close()

    def test_idempotency_key_payload_mismatch_raises_conflict(self) -> None:
        wal = CvdVersionWalStore(":memory:")
        try:
            wal.commit_lot(
                lot_id="LOT-1",
                idempotency_key="key-dup",
                payload_digest="digest-1",
                policy_version="cvd-v1.0",
                expected_revision=1,
                valid_samples=8,
                quarantined_shards=0,
                downweighted_shards=0,
                gate_decision="COMMIT_APPROVED",
                weights_after=(0.43, 0.31, -0.18, 0.14),
                bias_after=0.26,
                step_increment=1,
            )
            with self.assertRaises(IdempotencyConflictError):
                wal.commit_lot(
                    lot_id="LOT-2",
                    idempotency_key="key-dup",
                    payload_digest="digest-different",
                    policy_version="cvd-v1.0",
                    expected_revision=2,
                    valid_samples=8,
                    quarantined_shards=0,
                    downweighted_shards=0,
                    gate_decision="COMMIT_APPROVED",
                    weights_after=(0.44, 0.31, -0.18, 0.14),
                    bias_after=0.27,
                    step_increment=1,
                )
        finally:
            wal.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        wal = CvdVersionWalStore(":memory:")
        try:
            wal.commit_lot(
                lot_id="LOT-1",
                idempotency_key="k1",
                payload_digest="d1",
                policy_version="cvd-v1.0",
                expected_revision=1,
                valid_samples=5,
                quarantined_shards=0,
                downweighted_shards=0,
                gate_decision="COMMIT_APPROVED",
                weights_after=(0.43, 0.31, -0.18, 0.14),
                bias_after=0.26,
                step_increment=1,
            )
            with self.assertRaises(OptimisticLockError):
                wal.commit_lot(
                    lot_id="LOT-2",
                    idempotency_key="k2",
                    payload_digest="d2",
                    policy_version="cvd-v1.0",
                    expected_revision=1,
                    valid_samples=5,
                    quarantined_shards=0,
                    downweighted_shards=0,
                    gate_decision="COMMIT_APPROVED",
                    weights_after=(0.44, 0.31, -0.18, 0.14),
                    bias_after=0.27,
                    step_increment=1,
                )
        finally:
            wal.close()

    def test_rollback_freezes_superseded_lots_and_restores_checkpoint(self) -> None:
        wal = CvdVersionWalStore(":memory:")
        try:
            r1 = wal.commit_lot(
                lot_id="LOT-A",
                idempotency_key="ka",
                payload_digest="da",
                policy_version="cvd-v1.0",
                expected_revision=1,
                valid_samples=6,
                quarantined_shards=0,
                downweighted_shards=0,
                gate_decision="COMMIT_APPROVED",
                weights_after=(0.50, 0.32, -0.17, 0.15),
                bias_after=0.31,
                step_increment=1,
            )
            wal.commit_lot(
                lot_id="LOT-B",
                idempotency_key="kb",
                payload_digest="db",
                policy_version="cvd-v1.0",
                expected_revision=r1.revision,
                valid_samples=6,
                quarantined_shards=0,
                downweighted_shards=0,
                gate_decision="COMMIT_APPROVED",
                weights_after=(0.99, 0.99, 0.99, 0.99),
                bias_after=0.99,
                step_increment=1,
            )
            rb = wal.rollback_to_revision(r1.revision, reason="revert_bad_lot")
            self.assertEqual(rb.frozen_lots, ("LOT-B",))
            self.assertEqual(rb.snapshot.weights, (0.50, 0.32, -0.17, 0.15))
            self.assertEqual(rb.snapshot.step_count, 1)
            commits = {c.lot_id: c.status for c in wal.list_commits()}
            self.assertEqual(commits["LOT-B"], "FROZEN")
            self.assertEqual(commits["LOT-A"], "COMMITTED")
        finally:
            wal.close()

    def test_late_lot_retraction_freezes_dependent_checkpoints(self) -> None:
        wal = CvdVersionWalStore(":memory:")
        try:
            r1 = wal.commit_lot(
                lot_id="LOT-1",
                idempotency_key="k1",
                payload_digest="d1",
                policy_version="cvd-v1.0",
                expected_revision=1,
                valid_samples=6,
                quarantined_shards=0,
                downweighted_shards=0,
                gate_decision="COMMIT_APPROVED",
                weights_after=(0.55, 0.33, -0.16, 0.15),
                bias_after=0.33,
                step_increment=1,
            )
            wal.commit_lot(
                lot_id="LOT-2",
                idempotency_key="k2",
                payload_digest="d2",
                policy_version="cvd-v1.0",
                expected_revision=r1.revision,
                valid_samples=6,
                quarantined_shards=0,
                downweighted_shards=0,
                gate_decision="COMMIT_APPROVED",
                weights_after=(0.65, 0.35, -0.15, 0.16),
                bias_after=0.38,
                step_increment=1,
            )
            ret = wal.retract_lot("LOT-1", reason="sensor_calibration_recall")
            self.assertEqual(ret.frozen_lots, ("LOT-2",))
            self.assertEqual(ret.snapshot.weights, (0.42, 0.31, -0.18, 0.14))
            commits = {c.lot_id: c.status for c in wal.list_commits()}
            self.assertEqual(commits["LOT-1"], "RETRACTED")
            self.assertEqual(commits["LOT-2"], "FROZEN")
        finally:
            wal.close()

    def test_file_backed_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "cvd.sqlite3"
            w1 = CvdVersionWalStore(db_file)
            w1.publish_policy_version("cvd-v2.0", expected_revision=1, updates={"learning_rate": 0.05})
            w1.close()

            w2 = CvdVersionWalStore(db_file)
            try:
                snap = w2.get_active_snapshot()
                self.assertEqual(snap.policy_version, "cvd-v2.0")
                self.assertEqual(snap.revision, 2)
                self.assertAlmostEqual(snap.learning_rate, 0.05)
            finally:
                w2.close()


if __name__ == "__main__":
    unittest.main()
