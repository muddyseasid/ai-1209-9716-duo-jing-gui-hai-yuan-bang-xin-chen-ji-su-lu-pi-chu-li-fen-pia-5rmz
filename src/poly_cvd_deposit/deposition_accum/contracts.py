from __future__ import annotations

from dataclasses import dataclass


class AccumVersionError(ValueError):
    """Raised when gradient accumulation encounters inactive or mismatched policy versions."""


@dataclass(frozen=True)
class AccumulationState:
    policy_version: str
    revision: int
    dim: int
    weights_snapshot: tuple[float, ...]
    bias_snapshot: float
    grad_w_sums: tuple[float, ...]
    grad_w_comps: tuple[float, ...]
    grad_b_sum: float
    grad_b_comp: float
    effective_weight_sum: float
    effective_weight_comp: float
    loss_sum: float
    loss_comp: float
    valid_samples: int
    skipped_padding: int
    skipped_non_finite: int


@dataclass(frozen=True)
class GradientCommitCandidate:
    lot_id: str
    policy_version: str
    revision: int
    valid_samples: int
    effective_weight_sum: float
    effective_lr: float
    grad_norm_before_clip: float
    grad_norm_after_clip: float
    clipped: bool
    mean_squared_error: float
    weights_before: tuple[float, ...]
    bias_before: float
    weights_after: tuple[float, ...]
    bias_after: float
    step_increment: int

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "policy_version": self.policy_version,
            "revision": self.revision,
            "valid_samples": self.valid_samples,
            "effective_weight_sum": self.effective_weight_sum,
            "effective_lr": self.effective_lr,
            "grad_norm_before_clip": self.grad_norm_before_clip,
            "grad_norm_after_clip": self.grad_norm_after_clip,
            "clipped": self.clipped,
            "mean_squared_error": self.mean_squared_error,
            "weights_before": list(self.weights_before),
            "bias_before": self.bias_before,
            "weights_after": list(self.weights_after),
            "bias_after": self.bias_after,
            "step_increment": self.step_increment,
        }
