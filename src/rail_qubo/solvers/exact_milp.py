"""Exact MILP solver using HiGHS with maximal-clique or pairwise interval constraints."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Optional, Sequence

import numpy as np

from ..types import AssignmentResult, Instance, Train
from ..validator import find_overlapping_pairs, move_cost, validate_assignment


def extract_maximal_cliques(
    trains: Sequence[Train],
    clearance_min: int,
) -> list[tuple[int, ...]]:
    """Extract all maximal cliques of size >= 2 over half-open intervals [a_i, d_i + c).

    Because half-open interval graphs have their maximal cliques realized at start-to-end
    transition points, a single O(N log N) sweep line enumerates every maximal clique.
    """
    events: dict[int, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for train in trains:
        start = int(train.actual_arrival_min)
        end = int(train.actual_departure_min) + int(clearance_min)
        if end < start:
            raise ValueError(
                f"Train {train.train_index} has negative occupied interval [{start}, {end})"
            )
        if end == start:
            continue
        events[end][0].append(train.train_index)
        events[start][1].append(train.train_index)

    active: set[int] = set()
    grew = False
    cliques: list[tuple[int, ...]] = []

    for ts in sorted(events):
        ending, starting = events[ts]
        if ending:
            if grew and len(active) >= 2:
                cliques.append(tuple(sorted(active)))
            active.difference_update(ending)
            grew = False
        if starting:
            active.update(starting)
            grew = True

    return cliques


def solve(
    instance: Instance,
    time_limit_s: float = 60.0,
    num_threads: int = 1,
    *,
    use_cliques: bool = True,
) -> AssignmentResult:
    """Solve the platform allocation instance via binary MILP using HiGHS.

    Args:
        instance: Platform allocation problem instance.
        time_limit_s: Solver wall-clock time limit in seconds.
        num_threads: Number of solver threads (default 1).
        use_cliques: If True, enforce maximal-clique constraints per platform;
            if False, enforce pairwise edge constraints per platform.
    """
    try:
        import highspy
    except ImportError as exc:
        raise ImportError(
            "highspy is required for exact MILP solving. Install it with `pip install highspy`."
        ) from exc

    wall_start = time.perf_counter()
    n = instance.n_trains

    var_index: dict[tuple[int, int], int] = {}
    costs_list: list[float] = []
    for train in instance.trains:
        i = train.train_index
        for p in train.eligible_platforms:
            var_index[(i, p)] = len(costs_list)
            costs_list.append(0.0 if p == train.nominal_platform else 1.0)

    n_cols = len(costs_list)
    row_lower: list[float] = []
    row_upper: list[float] = []
    row_starts: list[int] = []
    row_indices: list[int] = []
    row_values: list[float] = []

    # Assignment constraints: sum_{p in P_i} x_{i,p} == 1
    for train in instance.trains:
        i = train.train_index
        row_starts.append(len(row_indices))
        for p in train.eligible_platforms:
            row_indices.append(var_index[(i, p)])
            row_values.append(1.0)
        row_lower.append(1.0)
        row_upper.append(1.0)

    # Conflict constraints
    n_cliques_or_edges = 0
    if use_cliques:
        cliques = extract_maximal_cliques(instance.trains, instance.clearance_min)
        n_cliques_or_edges = len(cliques)
        for clique in cliques:
            for p in range(instance.n_platforms):
                cols = [var_index[(i, p)] for i in clique if (i, p) in var_index]
                if len(cols) >= 2:
                    row_starts.append(len(row_indices))
                    row_indices.extend(cols)
                    row_values.extend([1.0] * len(cols))
                    row_lower.append(-highspy.kHighsInf)
                    row_upper.append(1.0)
    else:
        edges = find_overlapping_pairs(instance.trains, instance.clearance_min)
        n_cliques_or_edges = len(edges)
        for i, j in edges:
            common = set(instance.trains[i].eligible_platforms).intersection(
                instance.trains[j].eligible_platforms
            )
            for p in sorted(common):
                row_starts.append(len(row_indices))
                row_indices.extend((var_index[(i, p)], var_index[(j, p)]))
                row_values.extend((1.0, 1.0))
                row_lower.append(-highspy.kHighsInf)
                row_upper.append(1.0)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", int(num_threads))
    if int(num_threads) == 1:
        h.setOptionValue("parallel", "off")
    h.setOptionValue("time_limit", float(time_limit_s))

    costs_arr = np.asarray(costs_list, dtype=np.float64)
    lb_arr = np.zeros(n_cols, dtype=np.float64)
    ub_arr = np.ones(n_cols, dtype=np.float64)
    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float64)

    h.addCols(n_cols, costs_arr, lb_arr, ub_arr, 0, empty_i, empty_i, empty_f)
    h.changeColsIntegrality(
        n_cols,
        np.arange(n_cols, dtype=np.int32),
        np.full(n_cols, int(highspy.HighsVarType.kInteger), dtype=np.uint8),
    )
    h.changeObjectiveSense(highspy.ObjSense.kMinimize)

    n_rows = len(row_lower)
    if n_rows > 0:
        h.addRows(
            n_rows,
            np.asarray(row_lower, dtype=np.float64),
            np.asarray(row_upper, dtype=np.float64),
            len(row_indices),
            np.asarray(row_starts, dtype=np.int32),
            np.asarray(row_indices, dtype=np.int32),
            np.asarray(row_values, dtype=np.float64),
        )

    h.run()
    elapsed = time.perf_counter() - wall_start

    model_status = h.getModelStatus()
    info = h.getInfo()
    has_primal = (
        info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    )

    if model_status == highspy.HighsModelStatus.kOptimal:
        status = "OPTIMAL"
    elif model_status == highspy.HighsModelStatus.kInfeasible:
        status = "INFEASIBLE"
    elif has_primal:
        status = "FEASIBLE"
    elif model_status == highspy.HighsModelStatus.kTimeLimit:
        status = "TIMEOUT"
    else:
        status = "TIMEOUT"

    assignment: Optional[dict[int, int]] = None
    final_cost: Optional[int] = None
    validation = None
    is_feasible = False

    if status in ("OPTIMAL", "FEASIBLE") and has_primal:
        col_values = h.getSolution().col_value
        decoded: dict[int, int] = {}
        for train in instance.trains:
            i = train.train_index
            best_p = max(
                train.eligible_platforms,
                key=lambda p: float(col_values[var_index[(i, p)]]),
            )
            if float(col_values[var_index[(i, best_p)]]) > 0.5:
                decoded[i] = best_p
        if len(decoded) == n:
            assignment = decoded
            validation = validate_assignment(assignment, instance)
            is_feasible = validation.is_feasible
            final_cost = move_cost(assignment, instance)

    best_bound: Optional[float] = float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else None
    mip_gap: Optional[float] = float(info.mip_gap) if np.isfinite(info.mip_gap) else None
    nodes = int(info.mip_node_count)
    method = "Exact_HiGHS_MILP" if use_cliques else "Exact_HiGHS_MILP_Pairwise"

    return AssignmentResult(
        method=method,
        status=status,
        assignment=assignment,
        move_cost=final_cost,
        is_feasible=is_feasible,
        runtime_s=elapsed,
        nodes=nodes,
        best_bound=best_bound,
        mip_gap=mip_gap,
        validation=validation,
        diagnostics={
            "highs_status": model_status.name,
            "use_cliques": use_cliques,
            "n_cols": n_cols,
            "n_rows": n_rows,
            "n_cliques_or_edges": n_cliques_or_edges,
            "simplex_iterations": int(info.simplex_iteration_count),
        },
    )
