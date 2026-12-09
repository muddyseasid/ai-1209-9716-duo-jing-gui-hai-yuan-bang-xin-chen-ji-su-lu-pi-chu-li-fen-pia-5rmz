from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from poly_cvd_deposit.cvd_version_wal.contracts import PolicySnapshot
from poly_cvd_deposit.trichloro_norm.contracts import NormalizedRodSample

from .contracts import AccumulationState, AccumVersionError, GradientCommitCandidate


def _comp_add(cur_sum: float, cur_comp: float, value: float) -> tuple[float, float]:
    nxt = cur_sum + value
    comp = cur_comp + (((cur_sum - nxt) + value) if abs(cur_sum) >= abs(value) else ((value - nxt) + cur_sum))
    return nxt, comp


class DepositionGradientAccumulator:
    """Deterministic unnormalized ridge-regression gradient accumulator for CVD growth curves."""

    def init_state(self, policy: PolicySnapshot) -> AccumulationState:
        if policy.status != "ACTIVE":
            raise AccumVersionError(f"Cannot initialize accumulation under inactive policy {policy.policy_version}@{policy.revision}")
        dim = len(policy.weights)
        zeros = (0.0,) * dim
        return AccumulationState(
            policy.policy_version, policy.revision, dim, policy.weights, policy.bias,
            zeros, zeros, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0,
        )

    def accumulate_micro_batch(
        self, state: AccumulationState, samples: Iterable[NormalizedRodSample],
        policy: PolicySnapshot, shard_factors: Mapping[str, float] | None = None,
    ) -> AccumulationState:
        if policy.status != "ACTIVE":
            raise AccumVersionError(f"Policy {policy.policy_version}@{policy.revision} is {policy.status}")
        if state.policy_version != policy.policy_version or state.revision != policy.revision:
            raise AccumVersionError(f"State {state.policy_version}@{state.revision} != {policy.policy_version}@{policy.revision}")

        gw_sums, gw_comps = list(state.grad_w_sums), list(state.grad_w_comps)
        gb_sum, gb_comp = state.grad_b_sum, state.grad_b_comp
        ew_sum, ew_comp = state.effective_weight_sum, state.effective_weight_comp
        ls_sum, ls_comp = state.loss_sum, state.loss_comp
        valid_cnt, pad_cnt, nonfin_cnt = state.valid_samples, state.skipped_padding, state.skipped_non_finite
        w_snap, b_snap, dim = state.weights_snapshot, state.bias_snapshot, state.dim

        for sample in sorted(samples, key=lambda s: s.canonical_key()):
            if sample.policy_version != policy.policy_version or sample.revision != policy.revision:
                raise AccumVersionError(f"Sample {sample.reading_id} carries stale version")
            if sample.is_padding or sample.sample_weight <= 0.0:
                pad_cnt += 1
                continue
            if len(sample.features) != dim:
                raise AccumVersionError(f"Expected {dim} features, got {len(sample.features)}")
            if not (all(math.isfinite(x) for x in sample.features) and math.isfinite(sample.deposit_rate_um_hr)):
                nonfin_cnt += 1
                continue
            factor = 1.0 if shard_factors is None else float(shard_factors.get(sample.furnace_id, 1.0))
            eff_w = sample.sample_weight * factor
            if eff_w <= 0.0 or not math.isfinite(eff_w):
                pad_cnt += 1
                continue

            err = (b_snap + sum(w_snap[j] * sample.features[j] for j in range(dim))) - sample.deposit_rate_um_hr
            for j in range(dim):
                gw_sums[j], gw_comps[j] = _comp_add(gw_sums[j], gw_comps[j], eff_w * err * sample.features[j])
            gb_sum, gb_comp = _comp_add(gb_sum, gb_comp, eff_w * err)
            ew_sum, ew_comp = _comp_add(ew_sum, ew_comp, eff_w)
            ls_sum, ls_comp = _comp_add(ls_sum, ls_comp, 0.5 * eff_w * (err * err))
            valid_cnt += 1

        return AccumulationState(
            state.policy_version, state.revision, dim, w_snap, b_snap,
            tuple(gw_sums), tuple(gw_comps), gb_sum, gb_comp,
            ew_sum, ew_comp, ls_sum, ls_comp, valid_cnt, pad_cnt, nonfin_cnt,
        )

    def merge_states(self, states: Sequence[AccumulationState], policy: PolicySnapshot) -> AccumulationState:
        merged = self.init_state(policy)
        gw_sums, gw_comps = list(merged.grad_w_sums), list(merged.grad_w_comps)
        gb_sum = gb_comp = ew_sum = ew_comp = ls_sum = ls_comp = 0.0
        valid_cnt = pad_cnt = nonfin_cnt = 0
        for st in states:
            if st.policy_version != policy.policy_version or st.revision != policy.revision:
                raise AccumVersionError("State version mismatch during merge")
            for j in range(merged.dim):
                gw_sums[j], gw_comps[j] = _comp_add(gw_sums[j], gw_comps[j], st.grad_w_sums[j] + st.grad_w_comps[j])
            gb_sum, gb_comp = _comp_add(gb_sum, gb_comp, st.grad_b_sum + st.grad_b_comp)
            ew_sum, ew_comp = _comp_add(ew_sum, ew_comp, st.effective_weight_sum + st.effective_weight_comp)
            ls_sum, ls_comp = _comp_add(ls_sum, ls_comp, st.loss_sum + st.loss_comp)
            valid_cnt += st.valid_samples
            pad_cnt += st.skipped_padding
            nonfin_cnt += st.skipped_non_finite
        return AccumulationState(
            merged.policy_version, merged.revision, merged.dim, merged.weights_snapshot, merged.bias_snapshot,
            tuple(gw_sums), tuple(gw_comps), gb_sum, gb_comp, ew_sum, ew_comp, ls_sum, ls_comp,
            valid_cnt, pad_cnt, nonfin_cnt,
        )

    def finalize_lot(self, lot_id: str, state: AccumulationState, policy: PolicySnapshot) -> GradientCommitCandidate:
        if policy.status != "ACTIVE":
            raise AccumVersionError(f"Cannot finalize lot under non-active policy {policy.policy_version}@{policy.revision}")
        if state.policy_version != policy.policy_version or state.revision != policy.revision:
            raise AccumVersionError("State version mismatch during finalization")
        total_ew = state.effective_weight_sum + state.effective_weight_comp
        eff_lr = policy.learning_rate * (policy.lr_decay_gamma ** max(0, policy.step_count))
        if total_ew <= 0.0 or state.valid_samples == 0:
            return GradientCommitCandidate(
                lot_id, policy.policy_version, policy.revision, 0, 0.0, eff_lr,
                0.0, 0.0, False, 0.0, policy.weights, policy.bias, policy.weights, policy.bias, 0,
            )

        mean_gw = [((state.grad_w_sums[j] + state.grad_w_comps[j]) / total_ew) + policy.l2_regularization * policy.weights[j] for j in range(state.dim)]
        mean_gb = (state.grad_b_sum + state.grad_b_comp) / total_ew
        grad_norm = math.sqrt(sum(g * g for g in mean_gw) + mean_gb * mean_gb)
        clipped = policy.gradient_clip_norm > 0.0 and grad_norm > policy.gradient_clip_norm
        scale = (policy.gradient_clip_norm / grad_norm) if clipped else 1.0
        weights_after = tuple(policy.weights[j] - eff_lr * mean_gw[j] * scale for j in range(state.dim))
        bias_after = policy.bias - eff_lr * mean_gb * scale
        mse = (2.0 * (state.loss_sum + state.loss_comp)) / total_ew
        return GradientCommitCandidate(
            lot_id, policy.policy_version, policy.revision, state.valid_samples, total_ew, eff_lr,
            grad_norm, grad_norm * scale, clipped, mse, policy.weights, policy.bias, weights_after, bias_after, 1,
        )
