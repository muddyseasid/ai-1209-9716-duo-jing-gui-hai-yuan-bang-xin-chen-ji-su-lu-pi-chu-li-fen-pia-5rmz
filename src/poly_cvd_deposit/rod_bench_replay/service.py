from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from poly_cvd_deposit.belljar_lot_in import BelljarLotIngestor, RodSensorReading, WindowSpec
from poly_cvd_deposit.cvd_version_wal import PolicySnapshot
from poly_cvd_deposit.deposition_accum import DepositionGradientAccumulator
from poly_cvd_deposit.popcorn_defect_gate import PopcornDefectGate
from poly_cvd_deposit.rod_canonical_agg import FurnaceShardPartial, RodCanonicalAggregator
from poly_cvd_deposit.rod_segment_relay import RodSegmentRelay
from poly_cvd_deposit.trichloro_norm import NormalizedRodSample, TrichloroNormalizer

from .contracts import BenchMetrics, FaultReplaySummary, FiveWayParityReport, ModeOutcome, SegmentBenchMetrics


def default_bench_policy() -> PolicySnapshot:
    return PolicySnapshot(
        policy_version="cvd-v1.0", revision=1, status="ACTIVE",
        weights=(0.42, 0.31, -0.18, 0.14), bias=0.25, step_count=0,
        learning_rate=0.08, lr_decay_gamma=0.96, l2_regularization=0.002,
        gradient_clip_norm=2.5, popcorn_z_quarantine=4.5, popcorn_z_attenuate=2.4,
        long_tail_floor_weight=0.35, min_scale_floor=1e-6,
    )


def generate_synthetic_readings(
    count: int, seed: int = 17, base_ts_ms: int = 1_700_000_000_000, include_faults: bool = False,
) -> tuple[list[RodSensorReading], WindowSpec]:
    rng = random.Random(seed)
    furnaces = ("BJ-01", "BJ-02", "BJ-03", "BJ-04", "BJ-05")
    readings: list[RodSensorReading] = []
    for idx in range(count):
        furnace = furnaces[idx % len(furnaces)]
        tcs_h2 = 0.18 + rng.uniform(-0.04, 0.06)
        temp_c = 1080.0 + rng.uniform(-12.0, 14.0)
        curr_d = 1.45 + rng.uniform(-0.2, 0.25)
        press_kpa = 450.0 + rng.uniform(-18.0, 22.0)
        rate = 11.2 + 14.0 * (tcs_h2 - 0.18) + 0.04 * (temp_c - 1080.0) + 1.8 * (curr_d - 1.45)
        if furnace == "BJ-05" and include_faults:
            rate += 165.0
        elif furnace == "BJ-04" and include_faults:
            rate += 7.5
        readings.append(RodSensorReading(
            f"RD-{idx:05d}", furnace, f"ROD-{(idx % 12) + 1:02d}", base_ts_ms + idx * 250,
            tcs_h2, temp_c, curr_d, press_kpa, rate, 1.0 + (idx % 3) * 0.25, False,
        ))
    window = WindowSpec(base_ts_ms, base_ts_ms + max(count, 1) * 250 + 1000, late_grace_ms=5000)
    if include_faults and count >= 10:
        readings.extend([
            RodSensorReading("RD-SENTINEL", "BJ-01", "ROD-01", base_ts_ms + 500, -9999.0, 1080.0, 1.45, 450.0, 11.2),
            RodSensorReading("RD-NONFINITE", "BJ-02", "ROD-02", base_ts_ms + 750, 0.18, float("nan"), 1.45, 450.0, 11.4),
            RodSensorReading("RD-FUTURE", "BJ-03", "ROD-03", window.window_end_ms + 9000, 0.19, 1082.0, 1.46, 452.0, 11.5),
            RodSensorReading("RD-EXPIRED", "BJ-03", "ROD-04", window.earliest_allowed_ms - 5000, 0.19, 1082.0, 1.46, 452.0, 11.5),
        ])
    return readings, window


class RodBenchReplaySuite:
    """Runs 5-way batch-invariance parity checks, adversarial fault replay, and linear tracemalloc bench."""

    def __init__(self) -> None:
        self._ingestor = BelljarLotIngestor(default_batch_size=16)
        self._normalizer = TrichloroNormalizer()
        self._aggregator = RodCanonicalAggregator()
        self._accumulator = DepositionGradientAccumulator()
        self._gate = PopcornDefectGate()

    def _run_slice_topology(
        self, mode: str, lot_id: str, readings: Sequence[RodSensorReading],
        window: WindowSpec, policy: PolicySnapshot, batch_size: int, pad_to_batch: bool,
    ) -> ModeOutcome:
        ingested = self._ingestor.ingest_and_slice(lot_id, readings, window, batch_size=batch_size, pad_to_batch=pad_to_batch)
        norm_batch = self._normalizer.normalize_slices(lot_id, ingested.slices, policy)
        agg = self._aggregator.aggregate_batch(lot_id, norm_batch.samples, policy)
        plan = self._gate.evaluate_shards(agg, policy)
        state = self._accumulator.init_state(policy)
        for i in range(0, len(norm_batch.samples), batch_size):
            state = self._accumulator.accumulate_micro_batch(state, norm_batch.samples[i : i + batch_size], policy, plan.shard_factors)
        cand = self._accumulator.finalize_lot(lot_id, state, policy)
        verdict = self._gate.verify_commit_gate(cand, plan, policy)
        return ModeOutcome(mode, cand.valid_samples, cand.effective_weight_sum, agg.global_mean_rate,
                           cand.weights_after, cand.bias_after, verdict.quarantined_shards, verdict.downweighted_shards)

    def _run_sharded_topology(
        self, lot_id: str, readings: Sequence[RodSensorReading], window: WindowSpec, policy: PolicySnapshot
    ) -> ModeOutcome:
        shards, _ = self._ingestor.partition_by_furnace(readings, window)
        shard_moments, valid_by_furnace = [], {}
        for fid, shard_items in shards.items():
            m, valid_items, _ = self._normalizer.compute_moments(shard_items, policy)
            if m.sample_count > 0:
                shard_moments.append(m)
                valid_by_furnace[fid] = valid_items
        merged_moments = self._normalizer.merge_shard_moments(shard_moments, policy)
        partials: list[FurnaceShardPartial] = []
        norm_by_furnace: dict[str, tuple[NormalizedRodSample, ...]] = {}
        for fid, valid_items in sorted(valid_by_furnace.items()):
            ing = self._ingestor.ingest_and_slice(lot_id, valid_items, window, batch_size=max(len(valid_items), 1), pad_to_batch=False)
            nb = self._normalizer.normalize_slices(lot_id, ing.slices, policy, override_moments=merged_moments)
            norm_by_furnace[fid] = nb.samples
            partial = self._aggregator.aggregate_shard_partial(fid, nb.samples, policy)
            if partial is not None:
                partials.append(partial)
        agg = self._aggregator.merge_partials(lot_id, partials, policy)
        plan = self._gate.evaluate_shards(agg, policy)
        shard_states = [
            self._accumulator.accumulate_micro_batch(self._accumulator.init_state(policy), norm_by_furnace[fid], policy, plan.shard_factors)
            for fid in sorted(norm_by_furnace)
        ]
        cand = self._accumulator.finalize_lot(lot_id, self._accumulator.merge_states(shard_states, policy), policy)
        verdict = self._gate.verify_commit_gate(cand, plan, policy)
        return ModeOutcome("sharded", cand.valid_samples, cand.effective_weight_sum, agg.global_mean_rate,
                           cand.weights_after, cand.bias_after, verdict.quarantined_shards, verdict.downweighted_shards)

    def verify_five_way_parity(
        self, lot_id: str, readings: Sequence[RodSensorReading], window: WindowSpec,
        policy: PolicySnapshot | None = None, micro_batch_size: int = 8, tolerance: float = 1e-11, seed: int = 42,
    ) -> FiveWayParityReport:
        active_policy = policy or default_bench_policy()
        shuffled = list(readings)
        random.Random(seed).shuffle(shuffled)
        single = self._run_slice_topology("single", lot_id, readings, window, active_policy, 1, False)
        micro = self._run_slice_topology("micro_batch", lot_id, readings, window, active_policy, micro_batch_size, True)
        full = self._run_slice_topology("full_batch", lot_id, readings, window, active_policy, max(len(readings), 1), True)
        shuf = self._run_slice_topology("shuffled", lot_id, shuffled, window, active_policy, micro_batch_size, True)
        sharded = self._run_sharded_topology(lot_id, readings, window, active_policy)
        outcomes = (single, micro, full, shuf, sharded)
        max_w = max(abs(w1 - w2) for it in outcomes[1:] for w1, w2 in zip(it.weights_after, single.weights_after))
        max_b = max(abs(it.bias_after - single.bias_after) for it in outcomes[1:])
        max_r = max(abs(it.global_mean_rate - single.global_mean_rate) for it in outcomes[1:])
        shards_ok = all(
            it.quarantined_shards == single.quarantined_shards
            and it.downweighted_shards == single.downweighted_shards
            and it.valid_samples == single.valid_samples
            for it in outcomes[1:]
        )
        passed = shards_ok and max(max_w, max_b, max_r) <= tolerance and all(math.isfinite(x) for x in single.weights_after)
        return FiveWayParityReport(lot_id, tolerance, passed, max_w, max_b, max_r, outcomes)

    def run_bench(self, items: int = 1500, batch_size: int = 50, policy: PolicySnapshot | None = None) -> BenchMetrics:
        active_policy = policy or default_bench_policy()
        half_n = max(100, items // 2)
        readings_half, win_half = generate_synthetic_readings(half_n, seed=101, include_faults=False)
        readings_full, win_full = generate_synthetic_readings(items, seed=102, include_faults=False)

        t0_half = time.perf_counter()
        self._run_slice_topology("bench_half", "BENCH-HALF", readings_half, win_half, active_policy, batch_size, True)
        dt_half = max(time.perf_counter() - t0_half, 1e-6)

        t0_full = time.perf_counter()
        out = self._run_slice_topology("bench_full", "BENCH-FULL", readings_full, win_full, active_policy, batch_size, True)
        dt_full = max(time.perf_counter() - t0_full, 1e-6)

        tracemalloc.start()
        self._run_slice_topology("bench_mem", "BENCH-MEM", readings_full, win_full, active_policy, batch_size, True)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return BenchMetrics(items, batch_size, dt_full * 1000.0, items / dt_full, peak_bytes / 1024.0, dt_full / dt_half, out.valid_samples)

    def _segment_stream_run(
        self,
        lot_id: str,
        items: int,
        num_segments: int,
        seed: int,
        batch_size: int,
        policy: PolicySnapshot,
        trace_memory: bool = False,
    ) -> tuple[float, float, list, object, object, int, int]:
        """Submit one shuffled segment stream with retransmissions; return timing, peak, and curve."""
        readings, window = generate_synthetic_readings(items, seed=seed, include_faults=False)
        seg_size = max(1, (items + num_segments - 1) // num_segments)
        chunks = [readings[i : i + seg_size] for i in range(0, items, seg_size)]
        total_segments = len(chunks)

        relay = RodSegmentRelay(
            self._ingestor, self._normalizer, self._aggregator, self._accumulator, self._gate,
            batch_size=batch_size,
        )
        order = list(range(total_segments))
        random.Random(seed).shuffle(order)
        submissions: list[int] = []
        duplicates = 0
        for idx in order:
            submissions.append(idx)
            if idx % 3 == 0:
                submissions.append(idx)  # immediate retry retransmission
                duplicates += 1
        submissions.append(order[0])  # late retransmission after completion
        duplicates += 1

        if trace_memory:
            tracemalloc.start()
        t0 = time.perf_counter()
        for sidx in submissions:
            relay.submit_segment(
                lot_id=lot_id,
                segment_id=f"{lot_id}-SEG-{sidx:04d}",
                segment_index=sidx,
                total_segments=total_segments,
                idempotency_key=f"{lot_id}-seg-{sidx:04d}",
                payload_digest=f"{lot_id}-digest-{sidx:04d}",
                readings=chunks[sidx],
                window=window,
                policy=policy,
                batch_size=batch_size,
            )
        elapsed = max(time.perf_counter() - t0, 1e-6)
        peak_kb = 0.0
        if trace_memory:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_kb = peak_bytes / 1024.0

        state = relay.get_state(lot_id)
        return elapsed, peak_kb, readings, window, state, duplicates, total_segments

    def run_segment_bench(
        self,
        items: int = 2000,
        num_segments: int = 40,
        seed: int = 97,
        batch_size: int = 16,
        policy: PolicySnapshot | None = None,
    ) -> SegmentBenchMetrics:
        """Segmented-relay bench: shuffled segments + duplicates, parity vs whole-furnace curve."""
        active_policy = policy or default_bench_policy()
        half_items = max(100, items // 2)
        half_segments = max(2, num_segments // 2)

        dt_half, _, _, _, _, _, _ = self._segment_stream_run(
            "BENCH-SEG-HALF", half_items, half_segments, seed + 1, batch_size, active_policy
        )
        dt_full, _, readings, window, state, duplicates, total_segments = self._segment_stream_run(
            "BENCH-SEG-FULL", items, num_segments, seed, batch_size, active_policy
        )
        _, peak_kb, _, _, _, _, _ = self._segment_stream_run(
            "BENCH-SEG-MEM", items, num_segments, seed, batch_size, active_policy, trace_memory=True
        )

        whole = self._run_slice_topology(
            "bench_whole", "BENCH-SEG-WHOLE", readings, window, active_policy, batch_size, True
        )
        weight_diffs = [abs(w1 - w2) for w1, w2 in zip(state.weights, whole.weights_after)]
        parity_max = max(weight_diffs + [abs(state.bias - whole.bias_after)]) if weight_diffs else abs(
            state.bias - whole.bias_after
        )

        return SegmentBenchMetrics(
            items=items,
            num_segments=total_segments,
            duplicate_submissions=duplicates,
            elapsed_ms=dt_full * 1000.0,
            items_per_sec=items / dt_full,
            peak_memory_kb=peak_kb,
            linear_scaling_ratio=dt_full / max(dt_half, 1e-6),
            parity_max_diff=parity_max,
            curve_match=parity_max <= 1e-11,
            committed_valid_samples=state.valid_samples,
        )

    def run_fault_replay(self, seed: int = 42, policy: PolicySnapshot | None = None) -> FaultReplaySummary:
        active_policy = policy or default_bench_policy()
        readings, window = generate_synthetic_readings(90, seed=seed, include_faults=True)
        shifted = [
            RodSensorReading(
                r.reading_id, r.furnace_id, r.rod_slot, r.timestamp_ms, r.tcs_h2_ratio,
                r.rod_temp_c + 1_000_000.0 if math.isfinite(r.rod_temp_c) and r.rod_temp_c > -100 else r.rod_temp_c,
                r.current_density, r.chamber_kpa, r.deposit_rate_um_hr, r.sample_weight, r.is_padding,
            )
            for r in readings
        ]
        ingested = self._ingestor.ingest_and_slice("FAULT-LOT", shifted, window, batch_size=12, pad_to_batch=True)
        norm_batch = self._normalizer.normalize_slices("FAULT-LOT", ingested.slices, active_policy)
        parity = self.verify_five_way_parity("FAULT-LOT", shifted, window, active_policy, micro_batch_size=12, seed=seed)

        pad_ing = self._ingestor.ingest_and_slice(
            "PAD-ONLY", [RodSensorReading("PAD-0", "BJ-01", "ROD-01", window.window_start_ms, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)],
            window, batch_size=4, pad_to_batch=True,
        )
        pad_norm = self._normalizer.normalize_slices("PAD-ONLY", pad_ing.slices, active_policy)
        pad_st = self._accumulator.accumulate_micro_batch(self._accumulator.init_state(active_policy), pad_norm.samples, active_policy)
        pad_cand = self._accumulator.finalize_lot("PAD-ONLY", pad_st, active_policy)
        all_pad_zero = pad_cand.weights_after == active_policy.weights and pad_cand.bias_after == active_policy.bias and pad_cand.step_increment == 0

        return FaultReplaySummary(
            seed, parity.passed, max(parity.max_weight_diff, parity.max_bias_diff, parity.max_rate_diff),
            norm_batch.isolation.sentinel_isolated, norm_batch.isolation.non_finite_isolated,
            norm_batch.isolation.padding_masked, ingested.reject_stats.future_rejected,
            ingested.reject_stats.expired_rejected, parity.modes[0].quarantined_shards,
            parity.modes[0].downweighted_shards, all_pad_zero,
        )
