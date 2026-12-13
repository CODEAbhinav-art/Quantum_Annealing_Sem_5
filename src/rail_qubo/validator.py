"""Independent feasibility and constraint-violation checker for assignments and QUBO samples."""

from __future__ import annotations

import heapq
from typing import Mapping, Optional, Sequence

from .types import Instance, QUBOModel, Train, ValidationResult


def intervals_overlap(
    a_i: int,
    d_i: int,
    a_j: int,
    d_j: int,
    clearance_min: int,
) -> bool:
    """Return True iff half-open occupied intervals [a_i, d_i + c) and [a_j, d_j + c) overlap."""
    return max(int(a_i), int(a_j)) < min(int(d_i) + int(clearance_min), int(d_j) + int(clearance_min))


def find_overlapping_pairs(
    trains: Sequence[Train],
    clearance_min: int,
) -> list[tuple[int, int]]:
    """Independently compute all strictly overlapping train pairs (i < j) from train intervals."""
    starts = [int(t.actual_arrival_min) for t in trains]
    ends = [int(t.actual_departure_min) + int(clearance_min) for t in trains]
    order = sorted(range(len(trains)), key=lambda idx: (starts[idx], idx))
    expiry_heap: list[tuple[int, int]] = []
    active: set[int] = set()
    pairs: list[tuple[int, int]] = []

    for i in order:
        start_i = starts[i]
        while expiry_heap and expiry_heap[0][0] <= start_i:
            _, expired = heapq.heappop(expiry_heap)
            active.discard(expired)
        for j in active:
            pairs.append((i, j) if i < j else (j, i))
        active.add(i)
        heapq.heappush(expiry_heap, (ends[i], i))

    pairs.sort()
    return pairs


def move_cost(assignment: Mapping[int, int], instance: Instance) -> int:
    """Count platform reassignments relative to nominal platforms."""
    return sum(
        1
        for t in instance.trains
        if int(assignment[t.train_index]) != t.nominal_platform
    )


def validate_assignment(
    assignment: Optional[Mapping[int, int]],
    instance: Instance,
) -> ValidationResult:
    """Independently validate completeness, eligibility, and strict interval overlap."""
    n = instance.n_trains
    if assignment is None:
        return ValidationResult(
            cardinality_or_wall_violations=n,
            conflict_violations=0,
            eligibility_violations=0,
            total_violations=n,
            is_feasible=False,
            is_decodable=False,
            decoded_assignment=None,
            messages=("missing_assignment",),
        )

    expected_indices = set(range(n))
    present_indices = {int(k) for k in assignment}
    missing = expected_indices - present_indices
    extra = present_indices - expected_indices
    cardinality_violations = len(missing) + len(extra)

    messages: list[str] = []
    if missing:
        messages.append(f"missing_trains:{len(missing)}")
    if extra:
        messages.append(f"unexpected_trains:{len(extra)}")

    eligibility_violations = 0
    normalized: dict[int, int] = {}
    for i in range(n):
        if i not in assignment:
            continue
        p = int(assignment[i])
        normalized[i] = p
        if p not in instance.trains[i].eligible_platforms:
            eligibility_violations += 1
            if len(messages) < 10:
                messages.append(f"ineligible_platform_train_{i}")

    conflict_violations = 0
    overlapping_pairs = find_overlapping_pairs(instance.trains, instance.clearance_min)
    for i, j in overlapping_pairs:
        if i in normalized and j in normalized and normalized[i] == normalized[j]:
            conflict_violations += 1
            if len(messages) < 10:
                messages.append(f"overlap_conflict_{i}_{j}")

    total_violations = cardinality_violations + conflict_violations + eligibility_violations
    is_feasible = total_violations == 0
    is_decodable = cardinality_violations == 0
    return ValidationResult(
        cardinality_or_wall_violations=cardinality_violations,
        conflict_violations=conflict_violations,
        eligibility_violations=eligibility_violations,
        total_violations=total_violations,
        is_feasible=is_feasible,
        is_decodable=is_decodable,
        decoded_assignment=normalized if is_decodable else None,
        messages=tuple(messages),
    )


def validate_qubo_sample(
    sample: Mapping[str, int],
    instance: Instance,
    model: QUBOModel,
) -> ValidationResult:
    """Score all constraint families independently on a binary QUBO sample."""
    n = instance.n_trains
    encoding = model.encoding
    cardinality_or_wall = 0
    wall_transitions = 0
    eligibility_violations = 0
    selected_sets: dict[int, set[int]] = {}
    decoded: dict[int, int] = {}
    messages: list[str] = []

    if encoding == "one_hot":
        if model.y is None:
            raise ValueError("One-hot QUBOModel missing variable index map 'y'")
        vars_by_train: dict[int, list[tuple[int, str]]] = {i: [] for i in range(n)}
        for (i, p), var_name in model.y.items():
            vars_by_train[int(i)].append((int(p), var_name))

        for i in range(n):
            eligible_set = set(instance.trains[i].eligible_platforms)
            selected = [p for p, name in vars_by_train[i] if int(sample.get(name, 0)) == 1]
            selected_sets[i] = set(selected)
            if len(selected) != 1:
                cardinality_or_wall += 1
            else:
                decoded[i] = selected[0]
            if any(p not in eligible_set for p in selected):
                eligibility_violations += 1
                if len(messages) < 10:
                    messages.append(f"ineligible_platform_train_{i}")
    elif encoding == "domain_wall":
        if model.bits is None or model.choices is None:
            raise ValueError("Domain-wall QUBOModel missing 'bits' or 'choices'")
        for i in range(n):
            eligible_set = set(instance.trains[i].eligible_platforms)
            bit_values = [int(sample.get(name, 0)) for name in model.bits[i]]
            rises = sum(
                1 for k in range(len(bit_values) - 1) if bit_values[k] == 0 and bit_values[k + 1] == 1
            )
            wall_transitions += rises
            if rises > 0:
                cardinality_or_wall += 1

            ordered = model.choices[i]
            indicators = [1 - bit_values[0]]
            for k in range(1, len(ordered) - 1):
                indicators.append(bit_values[k - 1] - bit_values[k])
            indicators.append(bit_values[-1])

            selected = [int(p) for p, val in zip(ordered, indicators) if val > 0]
            selected_sets[i] = set(selected)
            if rises == 0 and len(selected) == 1:
                decoded[i] = selected[0]
            if any(p not in eligible_set for p in selected):
                eligibility_violations += 1
                if len(messages) < 10:
                    messages.append(f"ineligible_platform_train_{i}")
    else:
        raise ValueError(f"Unsupported encoding: {encoding!r}")

    conflict_violations = 0
    overlapping_pairs = find_overlapping_pairs(instance.trains, instance.clearance_min)
    for i, j in overlapping_pairs:
        if selected_sets[i].intersection(selected_sets[j]):
            conflict_violations += 1
            if len(messages) < 10:
                messages.append(f"overlap_conflict_{i}_{j}")

    is_decodable = len(decoded) == n
    total_violations = cardinality_or_wall + conflict_violations + eligibility_violations
    is_feasible = total_violations == 0 and is_decodable
    return ValidationResult(
        cardinality_or_wall_violations=cardinality_or_wall,
        conflict_violations=conflict_violations,
        eligibility_violations=eligibility_violations,
        total_violations=total_violations,
        is_feasible=is_feasible,
        wall_transition_violations=wall_transitions,
        is_decodable=is_decodable,
        decoded_assignment=decoded if is_decodable else None,
        messages=tuple(messages),
    )
