"""Exact CP-SAT solver using Google OR-Tools interval scheduling constraints."""

from __future__ import annotations

import time
from typing import Optional

from ..types import AssignmentResult, Instance
from ..validator import move_cost, validate_assignment


def solve(
    instance: Instance,
    time_limit_s: float = 60.0,
    num_threads: int = 1,
) -> AssignmentResult:
    """Solve the platform allocation instance using OR-Tools CP-SAT.

    Uses boolean platform-selection literals with ``AddExactlyOne`` per train,
    ``NewOptionalFixedSizeIntervalVar`` + ``AddNoOverlap`` per platform over
    half-open intervals ``[a_i, d_i + c)``, and minimizes nominal reassignments.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise ImportError(
            "ortools is required for CP-SAT solving. Install it with `pip install ortools`."
        ) from exc

    wall_start = time.perf_counter()
    model = cp_model.CpModel()

    x: dict[tuple[int, int], cp_model.IntVar] = {}
    platform_intervals: list[list[cp_model.IntervalVar]] = [
        [] for _ in range(instance.n_platforms)
    ]
    penalty_terms: list[cp_model.IntVar] = []

    for train in instance.trains:
        i = train.train_index
        start = int(train.actual_arrival_min)
        end = int(train.actual_departure_min) + int(instance.clearance_min)
        duration = end - start
        if duration < 0:
            raise ValueError(
                f"Train {i} has negative occupied duration [{start}, {end})"
            )

        train_lits: list[cp_model.IntVar] = []
        for p in train.eligible_platforms:
            lit = model.new_bool_var(f"x_{i}_{p}")
            x[(i, p)] = lit
            train_lits.append(lit)
            iv = model.new_optional_fixed_size_interval_var(
                start,
                duration,
                lit,
                f"iv_{i}_{p}",
            )
            platform_intervals[p].append(iv)
            if p != train.nominal_platform:
                penalty_terms.append(lit)

        model.add_exactly_one(train_lits)

    for intervals in platform_intervals:
        if len(intervals) >= 2:
            model.add_no_overlap(intervals)

    model.minimize(cp_model.LinearExpr.sum(penalty_terms))

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = int(num_threads)
    solver.parameters.max_time_in_seconds = float(time_limit_s)

    cp_status = solver.solve(model)
    elapsed = time.perf_counter() - wall_start

    if cp_status == cp_model.OPTIMAL:
        status = "OPTIMAL"
    elif cp_status == cp_model.FEASIBLE:
        status = "FEASIBLE"
    elif cp_status == cp_model.INFEASIBLE:
        status = "INFEASIBLE"
    else:
        status = "TIMEOUT"

    assignment: Optional[dict[int, int]] = None
    final_cost: Optional[int] = None
    validation = None
    is_feasible = False
    best_bound: Optional[float] = None
    mip_gap: Optional[float] = None

    if status in ("OPTIMAL", "FEASIBLE"):
        decoded: dict[int, int] = {}
        for train in instance.trains:
            i = train.train_index
            for p in train.eligible_platforms:
                if solver.value(x[(i, p)]) == 1:
                    decoded[i] = p
                    break
        assignment = decoded
        validation = validate_assignment(assignment, instance)
        is_feasible = validation.is_feasible
        final_cost = move_cost(assignment, instance)
        best_bound = float(solver.best_objective_bound)
        if final_cost == 0 and abs(best_bound) < 1e-9:
            mip_gap = 0.0
        else:
            mip_gap = abs(float(final_cost) - best_bound) / max(1.0, abs(float(final_cost)))

    branches = int(solver.num_branches)
    return AssignmentResult(
        method="Exact_ORTools_CPSAT",
        status=status,
        assignment=assignment,
        move_cost=final_cost,
        is_feasible=is_feasible,
        runtime_s=elapsed,
        branches=branches,
        best_bound=best_bound,
        mip_gap=mip_gap,
        validation=validation,
        diagnostics={
            "cpsat_status": solver.status_name(cp_status),
            "num_conflicts": int(solver.num_conflicts),
            "num_booleans": int(solver.num_booleans),
            "solver_wall_time_s": float(solver.wall_time),
        },
    )
