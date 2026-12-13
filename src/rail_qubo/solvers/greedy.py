"""Classical greedy baselines and sample-preference-guided deterministic repair."""

from __future__ import annotations

import time
from typing import Mapping, Optional

import numpy as np

from ..types import AssignmentResult, Instance, QUBOModel, RepairResult
from ..validator import move_cost, validate_assignment


def solve_greedy_interval(
    instance: Instance,
    *,
    seed: int = 0,
    restarts: int = 20,
) -> AssignmentResult:
    """Time-ordered interval Greedy with short-only pool reservation (V10/V11 baseline)."""
    start_time = time.perf_counter()
    n = instance.n_trains
    arrivals = [t.actual_arrival_min for t in instance.trains]
    departures = [t.actual_departure_min for t in instance.trains]
    nominal = [t.nominal_platform for t in instance.trains]
    is_long = [t.is_long for t in instance.trains]
    eligible_lists = [t.eligible_platforms for t in instance.trains]
    short_only_platforms = set(range(instance.long_platform_count, instance.n_platforms))

    master_rng = np.random.default_rng(int(seed))
    best_assignment: Optional[dict[int, int]] = None
    best_cost: Optional[int] = None
    best_validation = None
    attempts = max(1, int(restarts))
    attempts_done = 0

    for _ in range(attempts):
        attempts_done += 1
        rng = np.random.default_rng(int(master_rng.integers(0, 2**31 - 1)))
        tie = rng.random(n)
        order = sorted(
            range(n),
            key=lambda i: (arrivals[i], not is_long[i], float(tie[i]), i),
        )
        available_at = {p: -10**18 for p in range(instance.n_platforms)}
        platform_load = {p: 0 for p in range(instance.n_platforms)}
        assigned: dict[int, int] = {}

        for i in order:
            start_i = arrivals[i]
            available = [p for p in eligible_lists[i] if available_at[p] <= start_i]
            if not is_long[i]:
                short_available = [p for p in available if p in short_only_platforms]
                if short_available:
                    available = short_available
            if not available:
                break
            jitter = {p: float(rng.random()) for p in available}
            chosen = min(
                available,
                key=lambda p: (p != nominal[i], platform_load[p], jitter[p], p),
            )
            assigned[i] = chosen
            available_at[chosen] = departures[i] + instance.clearance_min
            platform_load[chosen] += 1

        if len(assigned) == n:
            val = validate_assignment(assigned, instance)
            if val.is_feasible:
                cost = move_cost(assigned, instance)
                if best_cost is None or cost < best_cost:
                    best_assignment = dict(assigned)
                    best_cost = cost
                    best_validation = val
                if best_cost == 0:
                    break

    elapsed = time.perf_counter() - start_time
    return AssignmentResult(
        method="Greedy_Interval_Reserved",
        status="FEASIBLE" if best_assignment is not None else "FAILED",
        assignment=best_assignment,
        move_cost=best_cost,
        is_feasible=best_assignment is not None,
        runtime_s=elapsed,
        restarts_attempted=attempts_done,
        validation=best_validation,
    )


def solve_greedy_mrv(
    instance: Instance,
    *,
    seed: int = 0,
    restarts: int = 20,
) -> AssignmentResult:
    """Generic MRV/degree-ordered Greedy using public eligibility and conflicts only."""
    start_time = time.perf_counter()
    n = instance.n_trains
    neighbours: list[set[int]] = [set() for _ in range(n)]
    for i, j in instance.conflicts:
        neighbours[i].add(j)
        neighbours[j].add(i)

    degrees = [len(nb) for nb in neighbours]
    eligible_lists = [t.eligible_platforms for t in instance.trains]
    domain_sizes = [len(el) for el in eligible_lists]
    arrivals = [t.actual_arrival_min for t in instance.trains]
    dwells = [t.actual_departure_min - t.actual_arrival_min for t in instance.trains]
    nominal = [t.nominal_platform for t in instance.trains]

    master_rng = np.random.default_rng(int(seed))
    best_assignment: Optional[dict[int, int]] = None
    best_cost: Optional[int] = None
    best_validation = None
    attempts = max(1, int(restarts))
    attempts_done = 0

    for _ in range(attempts):
        attempts_done += 1
        rng = np.random.default_rng(int(master_rng.integers(0, 2**31 - 1)))
        tie = rng.random(n)
        order = sorted(
            range(n),
            key=lambda i: (
                domain_sizes[i],
                -degrees[i],
                arrivals[i],
                -dwells[i],
                float(tie[i]),
                i,
            ),
        )
        assigned: dict[int, int] = {}
        platform_load = {p: 0 for p in range(instance.n_platforms)}

        for i in order:
            forbidden = {assigned[j] for j in neighbours[i] if j in assigned}
            available = [p for p in eligible_lists[i] if p not in forbidden]
            if not available:
                break
            jitter = {p: float(rng.random()) for p in available}
            chosen = min(
                available,
                key=lambda p: (p != nominal[i], platform_load[p], jitter[p], p),
            )
            assigned[i] = chosen
            platform_load[chosen] += 1

        if len(assigned) == n:
            val = validate_assignment(assigned, instance)
            if val.is_feasible:
                cost = move_cost(assigned, instance)
                if best_cost is None or cost < best_cost:
                    best_assignment = dict(assigned)
                    best_cost = cost
                    best_validation = val
                if best_cost == 0:
                    break

    elapsed = time.perf_counter() - start_time
    return AssignmentResult(
        method="Greedy_MRV_Generic",
        status="FEASIBLE" if best_assignment is not None else "FAILED",
        assignment=best_assignment,
        move_cost=best_cost,
        is_feasible=best_assignment is not None,
        runtime_s=elapsed,
        restarts_attempted=attempts_done,
        validation=best_validation,
    )


def sample_preferences(
    sample: Mapping[str, int],
    instance: Instance,
    model: QUBOModel,
) -> dict[int, list[int]]:
    """Rank each train's eligible platforms by proximity to a raw QUBO bitstring sample."""
    preferences: dict[int, list[int]] = {}
    for train in instance.trains:
        i = train.train_index
        eligible = list(train.eligible_platforms)
        nominal = train.nominal_platform
        if model.encoding == "one_hot":
            if model.y is None:
                raise ValueError("One-hot model missing 'y'")
            selected = {p: int(sample.get(model.y[(i, p)], 0)) for p in eligible}
            ranked = sorted(
                eligible,
                key=lambda p: (0 if selected[p] == 1 else 1, 0 if p == nominal else 1, p),
            )
        elif model.encoding == "domain_wall":
            if model.bits is None or model.choices is None:
                raise ValueError("Domain-wall model missing 'bits' or 'choices'")
            observed = [int(sample.get(name, 0)) for name in model.bits[i]]
            ordered = model.choices[i]
            ordinal_by_platform = {p: k for k, p in enumerate(ordered)}

            def _hamming(p: int) -> int:
                ordinal = ordinal_by_platform[p]
                return sum(obs != int(k < ordinal) for k, obs in enumerate(observed))

            ranked = sorted(
                eligible,
                key=lambda p: (_hamming(p), 0 if p == nominal else 1, p),
            )
        else:
            raise ValueError(f"Unsupported encoding: {model.encoding!r}")
        preferences[i] = ranked
    return preferences


def repair_from_sample(
    sample: Mapping[str, int],
    instance: Instance,
    model: QUBOModel,
    *,
    seed: int = 0,
    restarts: int = 5,
) -> RepairResult:
    """Preference-guided deterministic greedy repair post-processing (never uses witness)."""
    n = instance.n_trains
    preferences = sample_preferences(sample, instance, model)
    pref_rank = {i: {p: k for k, p in enumerate(preferences[i])} for i in range(n)}

    neighbours: list[set[int]] = [set() for _ in range(n)]
    for i, j in instance.conflicts:
        neighbours[i].add(j)
        neighbours[j].add(i)

    master = np.random.default_rng(int(seed))
    best_assignment: Optional[dict[int, int]] = None
    best_cost: Optional[int] = None
    best_changed: Optional[int] = None
    attempts_done = 0

    for attempt in range(max(1, int(restarts))):
        attempts_done = attempt + 1
        tie = master.random(n)
        order = sorted(
            range(n),
            key=lambda i: (
                -len(neighbours[i]),
                len(instance.trains[i].eligible_platforms),
                -(instance.trains[i].actual_departure_min - instance.trains[i].actual_arrival_min),
                instance.trains[i].actual_arrival_min,
                float(tie[i]),
                i,
            ),
        )
        assigned: dict[int, int] = {}
        loads = {p: 0 for p in range(instance.n_platforms)}

        for i in order:
            forbidden = {assigned[j] for j in neighbours[i] if j in assigned}
            available = [p for p in instance.trains[i].eligible_platforms if p not in forbidden]
            if not available:
                break
            nominal = instance.trains[i].nominal_platform
            jitter = {p: float(master.random()) for p in available}
            available.sort(key=lambda p: (pref_rank[i][p], p != nominal, loads[p], jitter[p], p))
            chosen = available[0]
            assigned[i] = chosen
            loads[chosen] += 1

        if len(assigned) == n:
            val = validate_assignment(assigned, instance)
            if val.is_feasible:
                cost = move_cost(assigned, instance)
                changed = sum(1 for i in range(n) if assigned[i] != preferences[i][0])
                if best_cost is None or (cost, changed) < (best_cost, best_changed if best_changed is not None else 10**18):
                    best_assignment = dict(assigned)
                    best_cost = cost
                    best_changed = changed
                if best_cost == 0:
                    break

    return RepairResult(
        success=best_assignment is not None,
        assignment=best_assignment,
        cost=best_cost,
        changed_vs_top_preference=best_changed,
        restarts_attempted=attempts_done,
    )
