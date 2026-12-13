"""Bounded exact branch-and-bound reference solver (ported from V9.1)."""

from __future__ import annotations

import time
from typing import Mapping, Optional

from ..types import AssignmentResult, Instance
from ..validator import move_cost, validate_assignment


def solve_exact_bb(
    instance: Instance,
    *,
    incumbent: Optional[Mapping[int, int]] = None,
    time_limit_s: float = 2.0,
) -> AssignmentResult:
    """Solve small instances exactly using MRV/degree branch-and-bound with a time limit."""
    n = instance.n_trains
    neighbours: list[set[int]] = [set() for _ in range(n)]
    for i, j in instance.conflicts:
        neighbours[i].add(j)
        neighbours[j].add(i)

    best_assignment: Optional[dict[int, int]] = None
    best_cost: float = float("inf")
    if incumbent is not None:
        val = validate_assignment(incumbent, instance)
        if val.is_feasible:
            best_assignment = {int(k): int(v) for k, v in incumbent.items()}
            best_cost = float(move_cost(best_assignment, instance))

    eligible_by_train = [t.eligible_platforms for t in instance.trains]
    nominal_by_train = [t.nominal_platform for t in instance.trains]

    start = time.perf_counter()
    nodes = 0
    timed_out = False

    def recurse(assigned: dict[int, int], current_cost: int) -> None:
        nonlocal best_assignment, best_cost, nodes, timed_out
        nodes += 1
        if time.perf_counter() - start >= time_limit_s:
            timed_out = True
            return
        if len(assigned) == n:
            if current_cost < best_cost:
                best_cost = float(current_cost)
                best_assignment = dict(assigned)
            return

        domains: dict[int, list[int]] = {}
        for i in range(n):
            if i in assigned:
                continue
            used = {assigned[j] for j in neighbours[i] if j in assigned}
            opts = [p for p in eligible_by_train[i] if p not in used]
            if not opts:
                return
            domains[i] = opts

        lower_bound = current_cost
        for i, options in domains.items():
            if nominal_by_train[i] not in options:
                lower_bound += 1
        if lower_bound >= best_cost:
            return

        chosen_train = min(domains, key=lambda k: (len(domains[k]), -len(neighbours[k]), k))
        nominal = nominal_by_train[chosen_train]
        for p in sorted(domains[chosen_train], key=lambda p: (p != nominal, p)):
            new_cost = current_cost + int(p != nominal)
            if new_cost >= best_cost:
                continue
            assigned[chosen_train] = p
            recurse(assigned, new_cost)
            del assigned[chosen_train]
            if timed_out:
                return

    recurse({}, 0)
    elapsed = time.perf_counter() - start

    if timed_out:
        status = "TIMEOUT"
    elif best_assignment is None:
        status = "INFEASIBLE"
    else:
        status = "OPTIMAL"

    final_cost = int(best_cost) if best_assignment is not None else None
    validation = validate_assignment(best_assignment, instance) if best_assignment is not None else None
    return AssignmentResult(
        method="Exact_Branch_And_Bound",
        status=status,
        assignment=best_assignment,
        move_cost=final_cost,
        is_feasible=best_assignment is not None and (validation is not None and validation.is_feasible),
        runtime_s=elapsed,
        nodes=nodes,
        validation=validation,
    )
