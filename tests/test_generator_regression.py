"""Tests for generator determinism and regression against archived V10/V9.1 outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from rail_qubo import (
    build_domain_wall_qubo,
    build_one_hot_qubo,
    derive_seed,
    generate_instance,
    permute_platform_labels,
    validate_assignment,
)
from rail_qubo.solvers import solve_exact_bb, solve_greedy_interval, solve_greedy_mrv

REPO_ROOT = Path(__file__).resolve().parents[1]
V10_DIR = REPO_ROOT / "legacy" / "railway_v10_outputs_full"
V9_1_DIR = REPO_ROOT / "legacy" / "railway_v9_1_outputs"


def _load_v10_diagnostics() -> dict[str, dict[str, str]]:
    with (V10_DIR / "railway_v10_dataset_diagnostics.csv").open(newline="", encoding="utf-8") as f:
        return {row["dataset_id"]: row for row in csv.DictReader(f)}


def _load_v10_trains(dataset_id: str) -> list[dict[str, str]]:
    with (V10_DIR / "railway_v10_generated_train_tables.csv").open(newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row["dataset_id"] == dataset_id]


def _load_v10_edges(dataset_id: str) -> list[tuple[int, int]]:
    with (V10_DIR / "railway_v10_conflict_edges.csv").open(newline="", encoding="utf-8") as f:
        return [
            (int(row["train_i"]), int(row["train_j"]))
            for row in csv.DictReader(f)
            if row["dataset_id"] == dataset_id
        ]


def _load_v10_qubo_metrics() -> dict[tuple[str, str, str], dict[str, str]]:
    with (V10_DIR / "railway_v10_qubo_model_metrics.csv").open(newline="", encoding="utf-8") as f:
        return {
            (row["dataset_id"], row["phase"], row["encoding"]): row
            for row in csv.DictReader(f)
        }


def test_seed_formula_matches_v10_archive() -> None:
    assert derive_seed(64, "low", 11) == 64587
    assert derive_seed(64, "medium", 33) == 164612
    assert derive_seed(64, "high", 11) == 264593
    assert derive_seed(256, "low", 11) == 258315


@pytest.mark.parametrize(
    ("n_trains", "difficulty", "base_seed"),
    [
        (64, "low", 11),
        (64, "medium", 33),
        (64, "high", 11),
        (256, "low", 11),
    ],
)
def test_regeneration_matches_archived_v10_instances(
    n_trains: int, difficulty: str, base_seed: int
) -> None:
    diagnostics = _load_v10_diagnostics()
    qubo_metrics_rows = _load_v10_qubo_metrics()

    instance = generate_instance(n_trains=n_trains, difficulty=difficulty, seed=base_seed)
    expected = diagnostics[instance.dataset_id]

    assert instance.derived_seed == int(expected["derived_seed"])
    assert instance.n_trains == int(expected["n_trains"])
    assert sum(1 for t in instance.trains if t.is_long) == int(expected["long_train_count"])

    archived_trains = _load_v10_trains(instance.dataset_id)
    assert len(archived_trains) == instance.n_trains
    for t, row in zip(instance.trains, archived_trains):
        assert t.train_index == int(row["train_index"])
        assert t.train_id == row["train_id"]
        assert t.coaches == int(row["coaches"])
        assert t.is_long == (row["is_long"] == "True")
        assert list(t.eligible_platforms) == json.loads(row["eligible_platforms"])
        assert t.witness_platform == int(row["witness_platform"])
        assert t.actual_arrival_min == int(row["actual_arrival_min"])
        assert t.actual_departure_min == int(row["actual_departure_min"])
        assert t.nominal_platform == int(row["nominal_platform"])

    archived_edges = _load_v10_edges(instance.dataset_id)
    assert list(instance.conflicts) == archived_edges
    assert len(instance.conflicts) == int(expected["n_conflict_edges"])

    witness_val = validate_assignment(instance.witness_assignment, instance)
    assert witness_val.is_feasible
    assert instance.move_cost(instance.witness_assignment) == int(expected["witness_cost"])

    greedy_iv = solve_greedy_interval(instance, seed=instance.derived_seed + 5, restarts=20)
    assert greedy_iv.is_feasible == (expected["greedy_interval_feasible"] == "True")
    if greedy_iv.is_feasible:
        assert greedy_iv.move_cost == int(expected["greedy_interval_cost"])

    greedy_mrv = solve_greedy_mrv(instance, seed=instance.derived_seed + 105, restarts=20)
    assert greedy_mrv.is_feasible == (expected["greedy_mrv_feasible"] == "True")
    if greedy_mrv.is_feasible:
        assert greedy_mrv.move_cost == int(float(expected["greedy_mrv_cost"]))

    candidates = [
        res.move_cost
        for res in (greedy_iv, greedy_mrv)
        if res.is_feasible and res.move_cost is not None
    ]
    upper_bound = min(candidates)
    assert upper_bound == int(expected["best_greedy_cost"])

    oh = build_one_hot_qubo(instance, feasible_upper_bound=upper_bound)
    dw = build_domain_wall_qubo(instance, feasible_upper_bound=upper_bound)

    for enc, model in (("one_hot", oh), ("domain_wall", dw)):
        m_row = qubo_metrics_rows[(instance.dataset_id, "MAIN", enc)]
        assert model.diagnostics is not None
        assert model.diagnostics.n_variables == int(m_row["n_variables"])
        assert model.diagnostics.n_quadratic_interactions == int(m_row["n_quadratic_interactions"])
        assert model.diagnostics.max_abs_coefficient == pytest.approx(float(m_row["max_abs_coefficient"]))
        assert model.diagnostics.offset == pytest.approx(float(m_row["offset"]))


def test_exact_bb_matches_archived_v9_1_optima() -> None:
    with (V9_1_DIR / "railway_v9_1_dataset_diagnostics.csv").open(newline="", encoding="utf-8") as f:
        v9_1_rows = {row["dataset_id"]: row for row in csv.DictReader(f)}

    for n_trains, diff, seed in [(8, "medium", 33), (16, "medium", 11)]:
        inst = generate_instance(n_trains=n_trains, difficulty=diff, seed=seed)
        row = v9_1_rows[inst.dataset_id]
        exact = solve_exact_bb(inst, incumbent=inst.witness_assignment, time_limit_s=5.0)
        assert exact.status == "OPTIMAL"
        assert exact.is_feasible
        assert exact.move_cost == int(float(row["exact_cost"]))


def test_platform_label_permutation_preserves_feasibility_and_cost() -> None:
    inst = generate_instance(n_trains=16, difficulty="medium", seed=22)
    perm = [2, 5, 1, 4, 0, 3]
    perm_inst = permute_platform_labels(inst, perm)

    orig_witness = inst.witness_assignment
    perm_witness = {i: perm[p] for i, p in orig_witness.items()}
    assert validate_assignment(perm_witness, perm_inst).is_feasible
    assert perm_inst.move_cost(perm_witness) == inst.move_cost(orig_witness)
