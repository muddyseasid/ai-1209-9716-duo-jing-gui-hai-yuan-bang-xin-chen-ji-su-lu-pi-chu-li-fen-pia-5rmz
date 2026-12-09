from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace


class WalLedgerError(Exception):
    """Base error for CVD version WAL ledger operations."""


class OptimisticLockError(WalLedgerError):
    """Raised when expected_revision does not match active ledger revision."""


class IdempotencyConflictError(WalLedgerError):
    """Raised when an idempotency_key is reused with a different payload digest."""


class PolicyVersionMismatchError(WalLedgerError):
    """Raised when a commit targets a non-active or frozen policy version."""


class PolicyNotFoundError(WalLedgerError):
    """Raised when a target revision or lot record cannot be located."""


@dataclass(frozen=True)
class PolicySnapshot:
    policy_version: str
    revision: int
    status: str
    weights: tuple[float, ...]
    bias: float
    step_count: int
    learning_rate: float
    lr_decay_gamma: float
    l2_regularization: float
    gradient_clip_norm: float
    popcorn_z_quarantine: float
    popcorn_z_attenuate: float
    long_tail_floor_weight: float
    min_scale_floor: float
    created_at_ms: int = 0
    restored_from_revision: int | None = None

    def evolve(self, **changes: object) -> PolicySnapshot:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class LotCommitRecord:
    lot_id: str
    idempotency_key: str
    payload_digest: str
    policy_version: str
    base_revision: int
    committed_revision: int
    status: str
    valid_samples: int
    quarantined_shards: int
    downweighted_shards: int
    gate_decision: str
    weights_after: tuple[float, ...]
    bias_after: float
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights_after"] = list(self.weights_after)
        return data


@dataclass(frozen=True)
class CommitReceipt:
    status: str
    lot_id: str
    idempotency_key: str
    revision: int
    policy_version: str
    deduplicated: bool
    weights: tuple[float, ...]
    bias: float
    step_count: int


@dataclass(frozen=True)
class RollbackReceipt:
    previous_revision: int
    new_revision: int
    restored_from_revision: int
    frozen_lots: tuple[str, ...]
    snapshot: PolicySnapshot


@dataclass(frozen=True)
class RetractReceipt:
    retracted_lot_id: str
    new_revision: int
    restored_from_revision: int
    frozen_lots: tuple[str, ...]
    snapshot: PolicySnapshot


@dataclass(frozen=True)
class PolicyAuditEntry:
    audit_id: int
    event_type: str
    policy_version: str
    revision: int
    lot_id: str
    detail: str
    created_at_ms: int
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
