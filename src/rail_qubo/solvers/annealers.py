"""OpenJij SA and SQA sampler wrappers with QUBO normalization and violation telemetry."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Optional, Sequence

from ..qubo import (
    build_domain_wall_qubo,
    build_one_hot_qubo,
    evaluate_qubo,
    normalize_qubo,
)
from ..types import Instance, QUBOModel, RunRecord
from ..validator import move_cost, validate_qubo_sample
from .greedy import repair_from_sample

DEFAULT_SEED_BASE = 1010000


def sampler_seed(
    derived_seed: int,
    algorithm: str,
    repeat: int,
    *,
    seed_base: int = DEFAULT_SEED_BASE,
) -> int:
    """Compute paired deterministic sampler seed matching V10/V11."""
    alg = algorithm.upper()
    offset = 0 if alg == "SA" else 50000
    return int(seed_base + int(derived_seed) * 17 + offset + int(repeat))


def _create_openjij_sampler(algorithm: str) -> Any:
    try:
        import openjij as oj
    except ImportError as exc:
        raise ImportError(
            "OpenJij is required to run SA/SQA samplers. Install it with `pip install openjij`."
        ) from exc

    alg = algorithm.upper()
    if alg == "SA":
        return oj.SASampler()
    if alg == "SQA":
        return oj.SQASampler()
    raise ValueError(f"Unknown annealing algorithm: {algorithm!r}. Expected 'SA' or 'SQA'.")


def _normalize_openjij_schedule(
    algorithm: str,
    schedule: Sequence[Any],
) -> list[tuple[Any, ...]]:
    """Normalize custom SA/SQA schedule into plain Python tuples without NumPy shape bugs."""
    if not schedule:
        raise ValueError("Custom schedule must not be empty")
    alg = algorithm.upper()
    first = schedule[0]

    if alg == "SA":
        if isinstance(first, (int, float)):
            return [(float(beta), 1) for beta in schedule]
        out_sa: list[tuple[float, int]] = []
        for entry in schedule:
            if len(entry) != 2:
                raise ValueError(
                    "SA schedule entries must be (beta, one_mc_step) pairs or scalar betas"
                )
            out_sa.append((float(entry[0]), int(entry[1])))
        return out_sa

    if alg == "SQA":
        out_sqa: list[tuple[Any, ...]] = []
        for entry in schedule:
            if not isinstance(entry, (tuple, list)):
                raise ValueError(
                    "SQA schedule entries must be (s, step_length) or (s, beta, step_length)"
                )
            if len(entry) == 2:
                out_sqa.append((float(entry[0]), int(entry[1])))
            elif len(entry) == 3:
                out_sqa.append((float(entry[0]), float(entry[1]), int(entry[2])))
            else:
                raise ValueError(
                    "SQA schedule entries must be (s, step_length) or (s, beta, step_length)"
                )
        return out_sqa

    raise ValueError(f"Unknown annealing algorithm: {algorithm!r}")


def _apply_penalty_scale(
    model: QUBOModel,
    instance: Instance,
    penalty_scale: float,
) -> QUBOModel:
    """Rebuild model with uniform penalty_scale multiplier when penalty_scale != 1.0."""
    if abs(penalty_scale - 1.0) <= 1e-12:
        return model
    if model.encoding == "one_hot":
        return build_one_hot_qubo(
            instance,
            model.feasible_upper_bound,
            assign_multiplier=penalty_scale,
            conflict_multiplier=penalty_scale,
        )
    if model.encoding == "domain_wall":
        return build_domain_wall_qubo(
            instance,
            model.feasible_upper_bound,
            conflict_multiplier=penalty_scale,
            wall_multiplier=penalty_scale,
        )
    raise ValueError(f"Unsupported encoding for penalty scaling: {model.encoding!r}")


def run_openjij_sampler(
    model: QUBOModel,
    instance: Instance,
    algorithm: str,
    *,
    num_reads: int,
    num_sweeps: int,
    seed: int,
    repeat: int = 0,
    phase: str = "MAIN",
    penalty_scale: float = 1.0,
    beta_range: Optional[tuple[float, float]] = None,
    schedule: Optional[Sequence[Any]] = None,
    run_repair: bool = False,
    repair_restarts: int = 5,
    sampler: Optional[Any] = None,
) -> RunRecord:
    """Run OpenJij SA or SQA on a normalized QUBO and collect raw violation diagnostics."""
    alg = algorithm.upper()
    active_model = _apply_penalty_scale(model, instance, float(penalty_scale))
    active_sampler = sampler if sampler is not None else _create_openjij_sampler(alg)
    Q_scaled, offset_scaled, scale = normalize_qubo(active_model.Q, active_model.offset)

    sample_kwargs: dict[str, Any] = {
        "num_reads": int(num_reads),
        "seed": int(seed),
    }
    if schedule is not None:
        if beta_range is not None:
            raise ValueError("Cannot specify both schedule and beta_range")
        sample_kwargs["schedule"] = _normalize_openjij_schedule(alg, schedule)
    else:
        sample_kwargs["num_sweeps"] = int(num_sweeps)
        if beta_range is not None:
            sample_kwargs["beta_min"] = float(beta_range[0])
            sample_kwargs["beta_max"] = float(beta_range[1])

    sampler_class = f"{active_sampler.__class__.__module__}.{active_sampler.__class__.__name__}"

    start = time.perf_counter()
    response = active_sampler.sample_qubo(Q_scaled, **sample_kwargs)
    runtime = time.perf_counter() - start

    response_info = getattr(response, "info", {})
    variables = list(response.variables)
    model_var_order = active_model.variables

    total_reads = 0
    valid_reads = 0
    valid_cost_sum = 0.0
    repair_success_reads = 0
    best_raw_cost: Optional[int] = None
    best_assignment: Optional[dict[int, int]] = None
    best_qubo_energy: Optional[float] = None
    best_repaired_cost: Optional[int] = None
    mean_repaired_sum = 0.0
    min_total_violations: Optional[int] = None
    unique_bitstring_set: set[tuple[int, ...]] = set()

    card_or_wall_weighted = 0
    eligibility_weighted = 0
    conflict_weighted = 0
    total_violation_weighted = 0

    for sample_index, (sample_arr, _energy, occurrence) in enumerate(response.record):
        sample = dict(zip(variables, [int(v) for v in sample_arr]))
        for var_name in model_var_order:
            sample.setdefault(var_name, 0)

        bit_tuple = tuple(sample[v] for v in model_var_order)
        unique_bitstring_set.add(bit_tuple)

        occ = int(occurrence)
        total_reads += occ
        q_energy = evaluate_qubo(active_model, sample)
        if best_qubo_energy is None or q_energy < best_qubo_energy:
            best_qubo_energy = q_energy

        val = validate_qubo_sample(sample, instance, active_model)
        if val.is_feasible and val.decoded_assignment is not None:
            valid_reads += occ
            cost = move_cost(val.decoded_assignment, instance)
            valid_cost_sum += cost * occ
            if best_raw_cost is None or cost < best_raw_cost:
                best_raw_cost = cost
                best_assignment = dict(val.decoded_assignment)

        if run_repair:
            repair = repair_from_sample(
                sample,
                instance,
                active_model,
                seed=int(seed) + sample_index * 7919,
                restarts=repair_restarts,
            )
            if repair.success and repair.cost is not None:
                repair_success_reads += occ
                mean_repaired_sum += repair.cost * occ
                if best_repaired_cost is None or repair.cost < best_repaired_cost:
                    best_repaired_cost = repair.cost

        card_or_wall_weighted += val.cardinality_or_wall_violations * occ
        eligibility_weighted += val.eligibility_violations * occ
        conflict_weighted += val.conflict_violations * occ
        total_violation_weighted += val.total_violations * occ
        if min_total_violations is None or val.total_violations < min_total_violations:
            min_total_violations = val.total_violations

    raw_feasibility_pct = (100.0 * valid_reads / total_reads) if total_reads else math.nan
    repair_pct: Optional[float] = (
        (100.0 * repair_success_reads / total_reads) if total_reads else math.nan
    ) if run_repair else None
    mean_repaired_cost: Optional[float] = (
        (mean_repaired_sum / repair_success_reads) if (run_repair and repair_success_reads) else None
    )

    return RunRecord(
        dataset_id=instance.dataset_id,
        n_trains=instance.n_trains,
        difficulty=instance.difficulty,
        seed=instance.seed,
        encoding=active_model.encoding,
        algorithm=alg,
        repeat=int(repeat),
        sampler_seed=int(seed),
        num_reads=int(num_reads),
        num_sweeps=int(num_sweeps),
        run_status="OK",
        error="",
        runtime_s=runtime,
        total_reads=total_reads,
        valid_reads=valid_reads,
        raw_feasibility_pct=raw_feasibility_pct,
        best_raw_valid_cost=best_raw_cost,
        mean_raw_valid_cost=(valid_cost_sum / valid_reads if valid_reads else None),
        mean_cardinality_or_wall_violations_per_read=(
            card_or_wall_weighted / total_reads if total_reads else math.nan
        ),
        mean_eligibility_violations_per_read=(
            eligibility_weighted / total_reads if total_reads else math.nan
        ),
        mean_conflict_violations_per_read=(
            conflict_weighted / total_reads if total_reads else math.nan
        ),
        mean_total_violations_per_read=(
            total_violation_weighted / total_reads if total_reads else math.nan
        ),
        normalization_scale=scale,
        best_qubo_energy=best_qubo_energy,
        best_assignment=best_assignment,
        repair_success_reads=repair_success_reads,
        repair_success_pct=repair_pct,
        best_repaired_cost=best_repaired_cost,
        mean_repaired_cost=mean_repaired_cost,
        min_total_violations=min_total_violations,
        unique_solutions=len(unique_bitstring_set),
        penalty_scale=float(penalty_scale),
        phase=phase,
        sampler_class=sampler_class,
        metadata={
            "offset_scaled": offset_scaled,
            "sample_kwargs_json": json.dumps(sample_kwargs, sort_keys=True),
            "response_info_json": json.dumps(response_info, sort_keys=True, default=repr),
        },
    )
