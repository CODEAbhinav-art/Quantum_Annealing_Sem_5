"""OpenJij SA and SQA sampler wrappers with QUBO normalization and violation telemetry."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Optional

from ..qubo import evaluate_qubo, normalize_qubo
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
    run_repair: bool = False,
    repair_restarts: int = 5,
    sampler: Optional[Any] = None,
) -> RunRecord:
    """Run OpenJij SA or SQA on a normalized QUBO and collect raw violation diagnostics."""
    alg = algorithm.upper()
    active_sampler = sampler if sampler is not None else _create_openjij_sampler(alg)
    Q_scaled, offset_scaled, scale = normalize_qubo(model.Q, model.offset)
    sample_kwargs = {
        "num_reads": int(num_reads),
        "num_sweeps": int(num_sweeps),
        "seed": int(seed),
    }
    sampler_class = f"{active_sampler.__class__.__module__}.{active_sampler.__class__.__name__}"

    start = time.perf_counter()
    response = active_sampler.sample_qubo(Q_scaled, **sample_kwargs)
    runtime = time.perf_counter() - start

    response_info = getattr(response, "info", {})
    variables = list(response.variables)

    total_reads = 0
    valid_reads = 0
    repair_success_reads = 0
    best_raw_cost: Optional[int] = None
    best_assignment: Optional[dict[int, int]] = None
    best_qubo_energy: Optional[float] = None
    best_repaired_cost: Optional[int] = None
    mean_repaired_sum = 0.0

    card_or_wall_weighted = 0
    eligibility_weighted = 0
    conflict_weighted = 0
    total_violation_weighted = 0

    for sample_index, (sample_arr, _energy, occurrence) in enumerate(response.record):
        sample = dict(zip(variables, [int(v) for v in sample_arr]))
        for var_name in model.variables:
            sample.setdefault(var_name, 0)

        occ = int(occurrence)
        total_reads += occ
        q_energy = evaluate_qubo(model, sample)
        if best_qubo_energy is None or q_energy < best_qubo_energy:
            best_qubo_energy = q_energy

        val = validate_qubo_sample(sample, instance, model)
        if val.is_feasible and val.decoded_assignment is not None:
            valid_reads += occ
            cost = move_cost(val.decoded_assignment, instance)
            if best_raw_cost is None or cost < best_raw_cost:
                best_raw_cost = cost
                best_assignment = dict(val.decoded_assignment)

        if run_repair:
            repair = repair_from_sample(
                sample,
                instance,
                model,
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
        encoding=model.encoding,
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
        phase=phase,
        sampler_class=sampler_class,
        metadata={
            "offset_scaled": offset_scaled,
            "sample_kwargs_json": json.dumps(sample_kwargs, sort_keys=True),
            "response_info_json": json.dumps(response_info, sort_keys=True, default=repr),
        },
    )
