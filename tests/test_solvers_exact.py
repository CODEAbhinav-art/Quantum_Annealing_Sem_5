"""Cross-solver equivalence and boundary tests for exact B&B, HiGHS MILP, and OR-Tools CP-SAT."""

from __future__ import annotations

import pytest

from rail_qubo import Instance, Train, find_overlapping_pairs, generate_instance, validate_assignment
from rail_qubo.solvers import exact_cpsat, exact_milp, extract_maximal_cliques, solve_exact_bb

EXACT_CASES: list[tuple[int, str, int]] = [
    (8, "low", 11),
    (8, "low", 22),
    (8, "medium", 11),
    (8, "high", 11),
    (8, "high", 22),
    (12, "low", 11),
    (12, "medium", 11),
    (12, "medium", 22),
    (12, "high", 11),
    (12, "high", 22),
    (16, "low", 11),
    (16, "medium", 11),
    (16, "medium", 22),
    (16, "high", 11),
    (16, "high", 22),
]


@pytest.mark.parametrize(("n_trains", "difficulty", "seed"), EXACT_CASES)
def test_exact_solvers_agree_across_15_instances(
    n_trains: int, difficulty: str, seed: int
) -> None:
    inst = generate_instance(n_trains=n_trains, difficulty=difficulty, seed=seed)

    res_bb = solve_exact_bb(inst, incumbent=inst.witness_assignment, time_limit_s=15.0)
    res_milp_cliques = exact_milp.solve(inst, time_limit_s=15.0, num_threads=1, use_cliques=True)
    res_milp_pairs = exact_milp.solve(inst, time_limit_s=15.0, num_threads=1, use_cliques=False)
    res_cpsat = exact_cpsat.solve(inst, time_limit_s=15.0, num_threads=1)

    for res in (res_bb, res_milp_cliques, res_milp_pairs, res_cpsat):
        assert res.status == "OPTIMAL"
        assert res.is_feasible
        assert res.assignment is not None
        assert res.objective is not None
        val = validate_assignment(res.assignment, inst)
        assert val.is_feasible
        assert val.total_violations == 0

    assert res_milp_cliques.objective == res_bb.objective
    assert res_milp_pairs.objective == res_bb.objective
    assert res_cpsat.objective == res_bb.objective

    assert res_milp_cliques.nodes is not None
    assert res_milp_cliques.best_bound is not None
    assert res_milp_cliques.mip_gap == pytest.approx(0.0)
    assert res_cpsat.branches is not None
    assert res_cpsat.best_bound is not None
    assert res_cpsat.mip_gap == pytest.approx(0.0)


def _two_train_interval_instance(
    a0: int, d0: int, a1: int, d1: int, clearance_min: int = 0
) -> Instance:
    trains = (
        Train(
            train_index=0,
            train_id="T0",
            coaches=26,
            is_long=True,
            eligible_platforms=(0, 1, 2, 3),
            witness_platform=0,
            dwell_min=d0 - a0,
            delay_min=0,
            scheduled_arrival_min=a0,
            scheduled_departure_min=d0,
            actual_arrival_min=a0,
            actual_departure_min=d0,
            nominal_platform=0,
        ),
        Train(
            train_index=1,
            train_id="T1",
            coaches=18,
            is_long=False,
            eligible_platforms=(0, 1, 2, 3, 4, 5),
            witness_platform=4,
            dwell_min=d1 - a1,
            delay_min=0,
            scheduled_arrival_min=a1,
            scheduled_departure_min=d1,
            actual_arrival_min=a1,
            actual_departure_min=d1,
            nominal_platform=0,
        ),
    )
    return Instance(
        dataset_id="ENDPOINT_TEST",
        n_trains=2,
        difficulty="test",
        seed=0,
        derived_seed=0,
        n_platforms=6,
        long_platform_count=4,
        long_train_coach_threshold=24,
        clearance_min=clearance_min,
        target_utilization=0.5,
        nominal_witness_probability=0.5,
        trains=trains,
        conflicts=tuple(find_overlapping_pairs(trains, clearance_min)),
    )


def test_touching_endpoints_allowed_by_highs_and_cpsat() -> None:
    touching = _two_train_interval_instance(0, 10, 10, 20, clearance_min=0)
    assert extract_maximal_cliques(touching.trains, touching.clearance_min) == []

    for solver_fn in (
        lambda inst: exact_milp.solve(inst, time_limit_s=10.0, num_threads=1, use_cliques=True),
        lambda inst: exact_milp.solve(inst, time_limit_s=10.0, num_threads=1, use_cliques=False),
        lambda inst: exact_cpsat.solve(inst, time_limit_s=10.0, num_threads=1),
    ):
        res = solver_fn(touching)
        assert res.status == "OPTIMAL"
        assert res.objective == 0
        assert res.assignment == {0: 0, 1: 0}
        assert validate_assignment(res.assignment, touching).is_feasible

    overlapping = _two_train_interval_instance(0, 10, 9, 20, clearance_min=0)
    assert extract_maximal_cliques(overlapping.trains, overlapping.clearance_min) == [(0, 1)]

    for solver_fn in (
        lambda inst: exact_milp.solve(inst, time_limit_s=10.0, num_threads=1, use_cliques=True),
        lambda inst: exact_cpsat.solve(inst, time_limit_s=10.0, num_threads=1),
    ):
        res = solver_fn(overlapping)
        assert res.status == "OPTIMAL"
        assert res.objective == 1
        assert res.assignment is not None
        assert res.assignment[0] != res.assignment[1]
        assert validate_assignment(res.assignment, overlapping).is_feasible
