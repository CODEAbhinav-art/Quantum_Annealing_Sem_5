"""Tests for Categorical SA, OpenJij custom schedules/penalty_scale, and run_benchmark.py."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from rail_qubo import (
    build_domain_wall_qubo,
    build_one_hot_qubo,
    generate_instance,
    move_cost,
    validate_assignment,
)
from rail_qubo.solvers import (
    run_openjij_sampler,
    sampler_seed,
    solve_categorical_sa,
    solve_exact_milp,
    solve_greedy_interval,
)
from rail_qubo.solvers.cat_sa import _compute_conflicts_and_move

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cat_sa_incremental_delta_matches_full_validator() -> None:
    inst = generate_instance(n_trains=16, difficulty="high", seed=11)
    n = inst.n_trains
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in inst.conflicts:
        adj[i].append(j)
        adj[j].append(i)
    neighbours = [tuple(nbrs) for nbrs in adj]

    rng = np.random.default_rng(12345)
    z = [
        int(inst.trains[i].eligible_platforms[int(rng.integers(0, len(inst.trains[i].eligible_platforms)))])
        for i in range(n)
    ]
    cur_move, cur_conflicts = _compute_conflicts_and_move(z, inst, neighbours)

    for _ in range(200):
        i = int(rng.integers(0, n))
        elig = inst.trains[i].eligible_platforms
        old_p = z[i]
        alt_idx = int(rng.integers(0, len(elig) - 1))
        new_p = elig[alt_idx]
        if new_p == old_p:
            new_p = elig[-1]

        nom = inst.trains[i].nominal_platform
        delta_move = (1 if new_p != nom else 0) - (1 if old_p != nom else 0)
        old_c = sum(1 for j in neighbours[i] if z[j] == old_p)
        new_c = sum(1 for j in neighbours[i] if z[j] == new_p)
        delta_conflicts = new_c - old_c

        z[i] = new_p
        cur_move += delta_move
        cur_conflicts += delta_conflicts

        cand = {k: p for k, p in enumerate(z)}
        val = validate_assignment(cand, inst)
        assert cur_move == move_cost(cand, inst)
        assert cur_conflicts == val.conflict_violations
        assert val.eligibility_violations == 0


def test_cat_sa_solver_produces_valid_telemetry() -> None:
    inst = generate_instance(n_trains=16, difficulty="medium", seed=11)
    rec = solve_categorical_sa(
        inst,
        num_reads=16,
        num_sweeps=150,
        beta_min=0.1,
        beta_max=5.0,
        penalty_scale=1.0,
        seed=42,
    )
    assert rec.run_status == "OK"
    assert rec.encoding == "categorical"
    assert rec.algorithm == "CAT_SA"
    assert rec.total_reads == 16
    assert rec.valid_reads >= 1
    assert rec.raw_feasibility_pct > 0.0
    assert rec.mean_card_or_wall_violations == 0.0
    assert rec.mean_eligibility_violations_per_read == 0.0
    assert rec.min_total_violations == 0
    assert rec.unique_bitstrings >= 1
    assert rec.best_raw_valid_cost is not None
    assert rec.mean_raw_valid_cost is not None
    assert rec.best_raw_valid_cost <= rec.mean_raw_valid_cost


def test_openjij_custom_schedules_and_penalty_scale() -> None:
    pytest.importorskip("openjij")
    inst = generate_instance(n_trains=8, difficulty="medium", seed=11)
    greedy = solve_greedy_interval(inst, seed=inst.derived_seed + 5, restarts=10)
    assert greedy.move_cost is not None

    oh = build_one_hot_qubo(inst, greedy.move_cost)
    dw = build_domain_wall_qubo(inst, greedy.move_cost)

    # Custom SA schedules: 2-tuple (beta, step) and scalar beta list
    rec_sa_sched = run_openjij_sampler(
        oh,
        inst,
        "SA",
        num_reads=6,
        num_sweeps=20,
        seed=sampler_seed(inst.derived_seed, "SA", 0),
        schedule=[(0.1, 10), (1.0, 10), (5.0, 10)],
        penalty_scale=0.5,
    )
    assert rec_sa_sched.run_status == "OK"
    assert rec_sa_sched.total_reads == 6
    assert rec_sa_sched.penalty_scale == pytest.approx(0.5)
    assert rec_sa_sched.unique_bitstrings >= 1
    assert rec_sa_sched.min_total_violations is not None

    rec_sa_scalars = run_openjij_sampler(
        dw,
        inst,
        "SA",
        num_reads=4,
        num_sweeps=10,
        seed=101,
        schedule=[0.1, 0.5, 1.5, 4.0],
    )
    assert rec_sa_scalars.run_status == "OK"
    assert rec_sa_scalars.total_reads == 4

    # Custom SQA schedules: 2-tuple (s, step) and 3-tuple (s, beta, step), plus beta_range
    rec_sqa_2 = run_openjij_sampler(
        oh,
        inst,
        "SQA",
        num_reads=4,
        num_sweeps=15,
        seed=202,
        schedule=[(0.1, 5), (0.5, 5), (0.9, 5)],
    )
    assert rec_sqa_2.run_status == "OK"
    assert rec_sqa_2.total_reads == 4

    rec_sqa_3 = run_openjij_sampler(
        dw,
        inst,
        "SQA",
        num_reads=4,
        num_sweeps=15,
        seed=303,
        schedule=[(0.1, 2.0, 5), (0.5, 4.0, 5), (0.9, 6.0, 5)],
    )
    assert rec_sqa_3.run_status == "OK"
    assert rec_sqa_3.total_reads == 4

    rec_sqa_beta = run_openjij_sampler(
        oh,
        inst,
        "SQA",
        num_reads=4,
        num_sweeps=20,
        seed=404,
        beta_range=(0.1, 5.0),
    )
    assert rec_sqa_beta.run_status == "OK"
    assert rec_sqa_beta.total_reads == 4


def test_run_benchmark_end_to_end_temp_config(tmp_path: Path) -> None:
    cfg = {
        "train_counts": [8],
        "difficulties": ["low"],
        "seeds": [11],
        "solvers": [
            "interval_greedy",
            "mrv_greedy",
            "exact_milp",
            "exact_cpsat",
            "cat_sa",
            "oh_sa",
            "dw_sa",
            "oh_sqa",
            "dw_sqa",
        ],
        "greedy_restarts": 5,
        "exact_time_limit_s": 10.0,
        "num_threads": 1,
        "annealing": {
            "repeats": 1,
            "num_reads": 8,
            "num_sweeps": 40,
            "beta_min": 0.1,
            "beta_max": 5.0,
            "penalty_scales": [1.0],
        },
    }
    cfg_path = tmp_path / "tiny.yaml"
    out_dir = tmp_path / "out"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_benchmark.py"),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Benchmark complete" in proc.stdout

    runs_csv = out_dir / "runs.csv"
    metadata_json = out_dir / "metadata.json"
    assert runs_csv.exists()
    assert metadata_json.exists()

    with runs_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9
    solvers_seen = {r["solver"] for r in rows}
    assert solvers_seen == set(cfg["solvers"])

    # For N=8 low seed=11, exact_opt_cost == 0 -> rel_gap_pct should be empty (NaN)
    milp_row = next(r for r in rows if r["solver"] == "exact_milp")
    assert milp_row["status"] == "OPTIMAL"
    assert int(milp_row["exact_opt_cost"]) == 0
    assert milp_row["rel_gap_pct"] == ""

    meta = json.loads(metadata_json.read_text(encoding="utf-8"))
    assert meta["python_version"].startswith("3.12")
    assert "openjij" in meta["packages"]
    assert "highspy" in meta["packages"]
    assert "ortools" in meta["packages"]
    assert meta["config"]["train_counts"] == [8]
