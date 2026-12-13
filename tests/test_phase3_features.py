"""Tests for Phase 3 features: beta_mode, decoupled DW ratio, Reverse-SQA, congestion generator, and configs."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from rail_qubo import (
    build_domain_wall_qubo,
    build_one_hot_qubo,
    generate_congestion_instance,
    generate_instance,
    max_interval_concurrency,
    validate_assignment,
)
from rail_qubo.solvers import run_openjij_sampler, solve_greedy_interval

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_domain_wall_empirical_ratios_reduce_dynamic_range() -> None:
    inst = generate_instance(n_trains=32, difficulty="medium", seed=11)
    g = solve_greedy_interval(inst, seed=inst.derived_seed + 5, restarts=20)
    assert g.move_cost is not None

    dw_theo = build_domain_wall_qubo(inst, g.move_cost)
    dw_ratio = build_domain_wall_qubo(inst, g.move_cost, wall_to_conflict_ratio=2.5)
    dw_override = build_domain_wall_qubo(inst, g.move_cost, wall_penalty_override=50.0)

    assert dw_theo.wall_to_conflict_ratio is None
    assert dw_ratio.wall_to_conflict_ratio == pytest.approx(2.5)
    assert dw_ratio.lambda_wall == pytest.approx(2.5 * dw_ratio.lambda_conflict)
    assert dw_override.lambda_wall == pytest.approx(50.0)

    assert dw_theo.diagnostics is not None and dw_ratio.diagnostics is not None
    assert dw_ratio.diagnostics.max_abs_coefficient < dw_theo.diagnostics.max_abs_coefficient
    assert (dw_ratio.diagnostics.coefficient_dynamic_range or 0.0) < (
        dw_theo.diagnostics.coefficient_dynamic_range or 0.0
    )


def test_beta_modes_and_reverse_sqa() -> None:
    pytest.importorskip("openjij")
    inst = generate_instance(n_trains=16, difficulty="medium", seed=11)
    g = solve_greedy_interval(inst, seed=inst.derived_seed + 5, restarts=20)
    assert g.move_cost is not None
    oh = build_one_hot_qubo(inst, g.move_cost)
    dw = build_domain_wall_qubo(inst, g.move_cost, wall_to_conflict_ratio=3.0)

    r_auto = run_openjij_sampler(
        oh, inst, "SA", num_reads=8, num_sweeps=60, seed=101, beta_mode="auto"
    )
    r_scaled = run_openjij_sampler(
        oh,
        inst,
        "SA",
        num_reads=8,
        num_sweeps=60,
        seed=101,
        beta_mode="scale_matched",
        beta_range=(0.1, 5.0),
    )
    assert r_auto.beta_mode == "auto"
    assert r_scaled.beta_mode == "scale_matched"
    assert r_auto.raw_feasibility_pct > 0.0
    assert r_scaled.raw_feasibility_pct > 0.0

    r_rev_oh = run_openjij_sampler(
        oh,
        inst,
        "SQA",
        num_reads=8,
        num_sweeps=60,
        seed=202,
        beta_mode="auto",
        reverse_sqa_s_rev=0.7,
        pause_fraction=0.2,
        warm_start_source="interval_greedy",
    )
    r_rev_dw = run_openjij_sampler(
        dw,
        inst,
        "SQA",
        num_reads=8,
        num_sweeps=60,
        seed=202,
        beta_mode="auto",
        reverse_sqa_s_rev=0.85,
        pause_fraction=0.2,
        warm_start_source="interval_greedy",
    )
    assert r_rev_oh.algorithm == "REV_SQA"
    assert r_rev_oh.s_rev == pytest.approx(0.7)
    assert r_rev_oh.warm_start_cost == g.move_cost
    assert r_rev_oh.pct_equal_to_warm_start is not None
    assert r_rev_oh.pct_strictly_better_than_warm_start is not None
    assert 0.0 <= r_rev_oh.pct_equal_to_warm_start <= 100.0
    assert 0.0 <= r_rev_oh.pct_strictly_better_than_warm_start <= 100.0
    assert r_rev_dw.s_rev == pytest.approx(0.85)
    assert r_rev_dw.warm_start_cost == g.move_cost
    assert r_rev_dw.wall_to_conflict_ratio == pytest.approx(3.0)
    assert r_rev_oh.total_reads == 8
    assert r_rev_dw.total_reads == 8


def test_congestion_generator_scales_concurrency_and_stays_feasible() -> None:
    low_u = generate_congestion_instance(n_trains=128, target_utilization=0.40, seed=11)
    high_u = generate_congestion_instance(n_trains=128, target_utilization=0.95, seed=11)

    assert low_u.n_trains == 128 and high_u.n_trains == 128
    assert validate_assignment(low_u.witness_assignment, low_u).is_feasible
    assert validate_assignment(high_u.witness_assignment, high_u).is_feasible
    assert len(high_u.conflicts) > len(low_u.conflicts)
    assert max_interval_concurrency(high_u.trains, high_u.clearance_min) >= max_interval_concurrency(
        low_u.trains, low_u.clearance_min
    )


def test_runner_logs_phase3_columns_and_configs_valid(tmp_path: Path) -> None:
    for name in (
        "smoke.yaml",
        "exp1_main_scaling.yaml",
        "exp2a_calibration.yaml",
        "exp2b_oh_penalties.yaml",
        "exp2b_dw_ratios.yaml",
        "exp2c_sweeps.yaml",
        "exp3_congestion_scaling.yaml",
    ):
        data = yaml.safe_load((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
        assert "train_counts" in data and "solvers" in data

    cfg = {
        "train_counts": [16],
        "target_utilizations": [0.55],
        "seeds": [11],
        "solvers": ["exact_milp", "dw_sqa", "oh_rev_sqa"],
        "exact_time_limit_s": 10.0,
        "num_threads": 1,
        "annealing": {
            "repeats": 1,
            "num_reads": 8,
            "num_sweeps": 40,
            "beta_mode": "auto",
            "penalty_scales": [1.0],
            "wall_to_conflict_ratios": [3.0, "theoretical"],
        },
        "reverse_sqa": {
            "s_rev_values": [0.7],
            "pause_fraction": 0.2,
            "warm_start_source": "interval_greedy",
        },
    }
    cfg_path = tmp_path / "phase3_tiny.yaml"
    out_dir = tmp_path / "out"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_benchmark.py"),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )

    with (out_dir / "runs.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 1 exact_milp + 2 dw_sqa (ratio 3.0 & theoretical) + 1 oh_rev_sqa
    assert len(rows) == 4
    for col in (
        "pre_norm_max_abs",
        "pre_norm_dynamic_range",
        "max_interval_concurrency",
        "mean_conflict_degree",
        "beta_mode",
        "wall_to_conflict_ratio",
        "s_rev",
        "target_utilization",
    ):
        assert col in rows[0]

    dw_rows = [r for r in rows if r["solver"] == "dw_sqa"]
    assert {r["wall_to_conflict_ratio"] for r in dw_rows} == {"3.0", "theoretical"}
    rev_row = next(r for r in rows if r["solver"] == "oh_rev_sqa")
    assert float(rev_row["s_rev"]) == pytest.approx(0.7)
    assert rev_row["beta_mode"] == "auto"
    assert rev_row["warm_start_cost"] != ""
    assert rev_row["pct_equal_to_warm_start"] != ""
    assert rev_row["pct_strictly_better_than_warm_start"] != ""


def test_runner_resume_and_beta_modes_sweep(tmp_path: Path) -> None:
    cfg_part1 = {
        "train_counts": [8],
        "difficulties": ["low"],
        "seeds": [11],
        "solvers": ["exact_milp", "oh_sa"],
        "exact_time_limit_s": 10.0,
        "num_threads": 1,
        "annealing": {
            "repeats": 1,
            "num_reads": 4,
            "num_sweeps": 20,
            "beta_modes": ["fixed", "auto"],
            "penalty_scales": [1.0],
        },
    }
    cfg_path = tmp_path / "resume_cfg.yaml"
    out_dir = tmp_path / "resume_out"
    cfg_path.write_text(yaml.safe_dump(cfg_part1), encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_benchmark.py"),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    with (out_dir / "runs.csv").open(newline="", encoding="utf-8") as f:
        rows1 = list(csv.DictReader(f))
    # 1 exact_milp + 2 oh_sa (fixed, auto) = 3 rows
    assert len(rows1) == 3

    # Expand seeds to [11, 22] and run with --resume
    cfg_part2 = {**cfg_part1, "seeds": [11, 22]}
    cfg_path.write_text(yaml.safe_dump(cfg_part2), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_benchmark.py"),
            "--config",
            str(cfg_path),
            "--out-dir",
            str(out_dir),
            "--resume",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    with (out_dir / "runs.csv").open(newline="", encoding="utf-8") as f:
        rows2 = list(csv.DictReader(f))
    assert len(rows2) == 6
    assert {(r["dataset_id"], r["solver"], r["beta_mode"]) for r in rows2} == {
        ("N8_LOW_S11", "exact_milp", ""),
        ("N8_LOW_S11", "oh_sa", "fixed"),
        ("N8_LOW_S11", "oh_sa", "auto"),
        ("N8_LOW_S22", "exact_milp", ""),
        ("N8_LOW_S22", "oh_sa", "fixed"),
        ("N8_LOW_S22", "oh_sa", "auto"),
    }
