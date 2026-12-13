"""Tests for QUBO energy identities, exhaustive tiny ground states, and penalties."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from rail_qubo import (
    Instance,
    Train,
    build_domain_wall_qubo,
    build_one_hot_qubo,
    categorical_energy,
    encode_assignment,
    evaluate_qubo,
    generate_instance,
    interval_conflicts,
    move_cost,
    normalize_qubo,
    validate_assignment,
    validate_qubo_sample,
)
from rail_qubo.solvers import solve_exact_bb


def _make_tiny_instance(
    specs: list[tuple[tuple[int, ...], int, int, int]],
    *,
    clearance_min: int = 5,
    n_platforms: int = 6,
) -> Instance:
    """Build a synthetic tiny instance from (eligible_platforms, nominal, arrival, departure)."""
    trains = tuple(
        Train(
            train_index=i,
            train_id=f"TINY_{i}",
            coaches=26 if len(elig) < n_platforms else 16,
            is_long=len(elig) < n_platforms,
            eligible_platforms=tuple(elig),
            witness_platform=elig[0],
            dwell_min=dep - arr,
            delay_min=0,
            scheduled_arrival_min=arr,
            scheduled_departure_min=dep,
            actual_arrival_min=arr,
            actual_departure_min=dep,
            nominal_platform=nom,
        )
        for i, (elig, nom, arr, dep) in enumerate(specs)
    )
    conflicts = tuple(interval_conflicts(trains, clearance_min=clearance_min))
    return Instance(
        dataset_id="TINY",
        n_trains=len(trains),
        difficulty="tiny",
        seed=0,
        derived_seed=0,
        n_platforms=n_platforms,
        long_platform_count=4,
        long_train_coach_threshold=24,
        clearance_min=clearance_min,
        target_utilization=0.5,
        nominal_witness_probability=0.5,
        trains=trains,
        conflicts=conflicts,
    )


@pytest.mark.parametrize("encoding", ["one_hot", "domain_wall"])
def test_qubo_energy_identity_on_valid_assignments(encoding: str) -> None:
    inst = generate_instance(n_trains=16, difficulty="high", seed=11)
    witness = inst.witness_assignment
    u = move_cost(witness, inst)
    model = (
        build_one_hot_qubo(inst, u)
        if encoding == "one_hot"
        else build_domain_wall_qubo(inst, u)
    )

    # Check witness first
    witness_sample = encode_assignment(witness, model)
    assert abs(evaluate_qubo(model, witness_sample) - move_cost(witness, inst)) < 1e-6

    # Check additional randomly sampled valid (non-conflicting) and arbitrary assignments
    rng = np.random.default_rng(2026)
    neighbours: list[set[int]] = [set() for _ in range(inst.n_trains)]
    for i, j in inst.conflicts:
        neighbours[i].add(j)
        neighbours[j].add(i)

    for _ in range(25):
        assignment: dict[int, int] = {}
        for t in inst.trains:
            assignment[t.train_index] = int(rng.choice(t.eligible_platforms))
        sample = encode_assignment(assignment, model)
        q_energy = evaluate_qubo(model, sample)
        expected_cat = categorical_energy(assignment, inst, model.lambda_conflict)
        assert abs(q_energy - expected_cat) < 1e-6

        if validate_assignment(assignment, inst).is_feasible:
            assert abs(q_energy - move_cost(assignment, inst)) < 1e-6


@pytest.mark.parametrize("n_trains", [2, 3, 4, 5, 6])
def test_exhaustive_ground_state_validity_tiny_instances(n_trains: int) -> None:
    """Enumerate all 2^V states on tiny instances (N <= 6) and check ground-state validity."""
    # Keep eligible platform counts small for N=5,6 so 2^V <= 4096.
    rng = np.random.default_rng(700 + n_trains)
    specs: list[tuple[tuple[int, ...], int, int, int]] = []
    for i in range(n_trains):
        if n_trains <= 3:
            elig = (0, 1, 2) if i % 2 == 0 else (0, 1, 2, 3)
            arr = 0 if i < max(2, n_trains // 2) else 5
        else:
            elig = (0, 1) if i % 2 == 0 else (0, 1, 2)
            # Two waves [0, 12) and [12, 24) with clearance_min=2: touching at 12, feasible on 3 platforms
            arr = 0 if i < (n_trains + 1) // 2 else 12
        nom = int(rng.choice(elig))
        dep = arr + 10
        specs.append((elig, nom, arr, dep))

    inst = _make_tiny_instance(specs, clearance_min=2, n_platforms=4)
    exact = solve_exact_bb(inst, time_limit_s=5.0)
    assert exact.status == "OPTIMAL"
    assert exact.assignment is not None
    assert exact.move_cost is not None

    # Use a strictly worse feasible incumbent when possible to test U >= opt too.
    valid_assignments = []
    for choice_tuple in itertools.product(*[t.eligible_platforms for t in inst.trains]):
        cand = {i: p for i, p in enumerate(choice_tuple)}
        if validate_assignment(cand, inst).is_feasible:
            valid_assignments.append(cand)
    incumbent = max(valid_assignments, key=lambda a: move_cost(a, inst))
    upper_bound = move_cost(incumbent, inst)

    for builder in (build_one_hot_qubo, build_domain_wall_qubo):
        model = builder(inst, upper_bound)
        n_vars = len(model.variables)
        assert n_vars <= 15

        best_energy = float("inf")
        ground_samples: list[dict[str, int]] = []
        for mask in range(1 << n_vars):
            sample = {name: (mask >> k) & 1 for k, name in enumerate(model.variables)}
            energy = evaluate_qubo(model, sample)
            if energy < best_energy - 1e-9:
                best_energy = energy
                ground_samples = [sample]
            elif abs(energy - best_energy) <= 1e-9:
                ground_samples.append(sample)

        assert abs(best_energy - exact.move_cost) < 1e-6
        assert len(ground_samples) >= 1
        for gs in ground_samples:
            val = validate_qubo_sample(gs, inst, model)
            assert val.is_feasible
            assert val.total_violations == 0
            assert val.decoded_assignment is not None
            assert move_cost(val.decoded_assignment, inst) == exact.move_cost


def test_penalty_multipliers_and_pre_normalization_diagnostics() -> None:
    inst = _make_tiny_instance(
        [
            ((0, 1, 2, 3), 0, 0, 10),
            ((0, 1, 2, 3, 4, 5), 0, 0, 10),
        ],
        clearance_min=5,
    )
    u = 1
    oh_default = build_one_hot_qubo(inst, u)
    oh_scaled = build_one_hot_qubo(inst, u, assign_multiplier=2.5, conflict_multiplier=0.5)
    assert oh_default.lambda_assign == pytest.approx(2.0)
    assert oh_default.lambda_conflict == pytest.approx(2.0)
    assert oh_scaled.lambda_assign == pytest.approx(5.0)
    assert oh_scaled.lambda_conflict == pytest.approx(1.0)

    # R_max = (6 - 1) // 2 = 2, Delta_max = 1, U = 1
    # lambda_C = 2, lambda_W = (1 + 1) * (2 + 1) * 1 + 1 + 2 = 9
    dw_default = build_domain_wall_qubo(inst, u)
    assert dw_default.lambda_conflict == pytest.approx(2.0)
    assert dw_default.lambda_wall == pytest.approx(9.0)
    assert dw_default.diagnostics is not None
    assert dw_default.diagnostics.max_abs_coefficient >= 9.0
    assert dw_default.diagnostics.coefficient_dynamic_range is not None
    assert dw_default.diagnostics.coefficient_dynamic_range >= 1.0

    dw_scaled = build_domain_wall_qubo(inst, u, conflict_multiplier=0.5, wall_multiplier=2.0)
    assert dw_scaled.lambda_conflict == pytest.approx(1.0)
    assert dw_scaled.lambda_wall == pytest.approx(18.0)

    q_scaled, _, scale = normalize_qubo(dw_default.Q, dw_default.offset)
    assert max(abs(v) for v in q_scaled.values()) == pytest.approx(1.0)
    assert scale == pytest.approx(1.0 / dw_default.diagnostics.max_abs_coefficient)
