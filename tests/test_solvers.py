"""Tests for solver wrappers (Greedy, Exact B&B, and OpenJij SA/SQA)."""

from __future__ import annotations

import pytest

from rail_qubo import (
    build_domain_wall_qubo,
    build_one_hot_qubo,
    encode_assignment,
    generate_instance,
)
from rail_qubo.solvers import (
    run_openjij_sampler,
    sampler_seed,
    solve_exact_bb,
    solve_greedy_interval,
    solve_greedy_mrv,
)


class _DummyResponse:
    def __init__(self, variables: list[str], sample: dict[str, int], energy: float = 0.0) -> None:
        self.variables = variables
        self.record = [([sample[v] for v in variables], energy, 3)]
        self.info = {"schedule": {"mode": "mock"}}


class _DummySampler:
    def __init__(self, target_sample: dict[str, int]) -> None:
        self._sample = target_sample

    def sample_qubo(self, Q, **kwargs):  # noqa: ARG002
        vars_list = sorted(self._sample.keys())
        return _DummyResponse(vars_list, self._sample)


def test_annealer_wrapper_with_mock_sampler_and_repair() -> None:
    inst = generate_instance(n_trains=8, difficulty="low", seed=11)
    greedy = solve_greedy_interval(inst, seed=inst.derived_seed + 5, restarts=10)
    assert greedy.is_feasible and greedy.assignment is not None and greedy.move_cost is not None

    model = build_one_hot_qubo(inst, greedy.move_cost)
    valid_sample = encode_assignment(greedy.assignment, model)

    rec = run_openjij_sampler(
        model,
        inst,
        "SA",
        num_reads=3,
        num_sweeps=10,
        seed=sampler_seed(inst.derived_seed, "SA", 0),
        run_repair=True,
        sampler=_DummySampler(valid_sample),
    )
    assert rec.run_status == "OK"
    assert rec.total_reads == 3
    assert rec.valid_reads == 3
    assert rec.raw_feasibility_pct == 100.0
    assert rec.best_raw_valid_cost == greedy.move_cost
    assert rec.mean_total_violations_per_read == 0.0
    assert rec.repair_success_reads == 3
    assert rec.best_repaired_cost is not None


def test_openjij_sa_and_sqa_end_to_end_on_small_instance() -> None:
    pytest.importorskip("openjij")
    inst = generate_instance(n_trains=8, difficulty="low", seed=11)
    exact = solve_exact_bb(inst, incumbent=inst.witness_assignment, time_limit_s=5.0)
    assert exact.is_feasible and exact.move_cost is not None

    for model in (
        build_one_hot_qubo(inst, exact.move_cost),
        build_domain_wall_qubo(inst, exact.move_cost),
    ):
        for alg in ("SA", "SQA"):
            rec = run_openjij_sampler(
                model,
                inst,
                alg,
                num_reads=8,
                num_sweeps=100,
                seed=sampler_seed(inst.derived_seed, alg, 0),
            )
            assert rec.run_status == "OK"
            assert rec.total_reads == 8
            assert 0.0 <= rec.raw_feasibility_pct <= 100.0
            assert rec.normalization_scale > 0.0


def test_greedy_solvers_return_feasible_solutions_on_medium_instance() -> None:
    inst = generate_instance(n_trains=32, difficulty="medium", seed=22)
    g_iv = solve_greedy_interval(inst, seed=inst.derived_seed + 5, restarts=20)
    g_mrv = solve_greedy_mrv(inst, seed=inst.derived_seed + 105, restarts=20)
    assert g_iv.is_feasible
    assert g_mrv.is_feasible
    assert g_iv.move_cost is not None and g_mrv.move_cost is not None
