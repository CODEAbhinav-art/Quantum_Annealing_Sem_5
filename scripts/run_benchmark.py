"""Unified config-driven benchmark runner for classical, exact, and annealing solvers."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

from rail_qubo import (
    Instance,
    QUBOModel,
    build_domain_wall_qubo,
    build_one_hot_qubo,
    generate_instance,
)
from rail_qubo.solvers import (
    exact_cpsat,
    exact_milp,
    run_openjij_sampler,
    sampler_seed,
    solve_categorical_sa,
    solve_greedy_interval,
    solve_greedy_mrv,
)
from rail_qubo.types import AssignmentResult, RunRecord

CSV_COLUMNS: list[str] = [
    "dataset_id",
    "n_trains",
    "difficulty",
    "seed",
    "derived_seed",
    "solver",
    "encoding",
    "algorithm",
    "repeat",
    "penalty_scale",
    "status",
    "raw_feasibility_pct",
    "total_reads",
    "valid_reads",
    "best_feasible_cost",
    "mean_feasible_cost",
    "exact_opt_cost",
    "abs_gap",
    "rel_gap_pct",
    "mean_card_or_wall_violations",
    "mean_eligibility_violations",
    "mean_conflict_violations",
    "mean_total_violations",
    "min_total_violations",
    "unique_bitstrings",
    "runtime_s",
    "best_bound",
    "mip_gap",
    "nodes_or_branches",
    "qubo_n_vars",
    "qubo_n_interactions",
    "qubo_max_abs_coeff",
    "qubo_dynamic_range",
    "normalization_scale",
]


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _package_versions() -> dict[str, str]:
    pkgs = ("rail-qubo", "openjij", "highspy", "ortools", "numpy", "pandas", "pyyaml")
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _compute_gaps(
    best_cost: Optional[int],
    exact_opt_cost: Optional[int],
) -> tuple[float, float]:
    if best_cost is None or exact_opt_cost is None:
        return math.nan, math.nan
    abs_gap = float(best_cost - exact_opt_cost)
    if exact_opt_cost == 0:
        return abs_gap, math.nan
    return abs_gap, 100.0 * abs_gap / float(exact_opt_cost)


def _row_from_assignment_result(
    inst: Instance,
    solver_name: str,
    res: AssignmentResult,
    exact_opt_cost: Optional[int],
) -> dict[str, Any]:
    best_cost = res.objective if res.is_feasible else None
    abs_gap, rel_gap = _compute_gaps(best_cost, exact_opt_cost)
    val = res.validation
    card_viol = float(val.cardinality_or_wall_violations) if val is not None else math.nan
    elig_viol = float(val.eligibility_violations) if val is not None else math.nan
    conf_viol = float(val.conflict_violations) if val is not None else math.nan
    tot_viol = float(val.total_violations) if val is not None else math.nan
    min_viol: Any = int(tot_viol) if val is not None else math.nan
    nodes_or_branches = res.nodes if res.nodes is not None else res.branches

    return {
        "dataset_id": inst.dataset_id,
        "n_trains": inst.n_trains,
        "difficulty": inst.difficulty,
        "seed": inst.seed,
        "derived_seed": inst.derived_seed,
        "solver": solver_name,
        "encoding": "categorical",
        "algorithm": solver_name.upper(),
        "repeat": 0,
        "penalty_scale": math.nan,
        "status": res.status,
        "raw_feasibility_pct": 100.0 if res.is_feasible else 0.0,
        "total_reads": 1,
        "valid_reads": 1 if res.is_feasible else 0,
        "best_feasible_cost": best_cost if best_cost is not None else math.nan,
        "mean_feasible_cost": float(best_cost) if best_cost is not None else math.nan,
        "exact_opt_cost": exact_opt_cost if exact_opt_cost is not None else math.nan,
        "abs_gap": abs_gap,
        "rel_gap_pct": rel_gap,
        "mean_card_or_wall_violations": card_viol,
        "mean_eligibility_violations": elig_viol,
        "mean_conflict_violations": conf_viol,
        "mean_total_violations": tot_viol,
        "min_total_violations": min_viol,
        "unique_bitstrings": 1 if res.assignment is not None else 0,
        "runtime_s": res.runtime_s,
        "best_bound": res.best_bound if res.best_bound is not None else math.nan,
        "mip_gap": res.mip_gap if res.mip_gap is not None else math.nan,
        "nodes_or_branches": nodes_or_branches if nodes_or_branches is not None else math.nan,
        "qubo_n_vars": math.nan,
        "qubo_n_interactions": math.nan,
        "qubo_max_abs_coeff": math.nan,
        "qubo_dynamic_range": math.nan,
        "normalization_scale": math.nan,
    }


def _row_from_run_record(
    inst: Instance,
    solver_name: str,
    rec: RunRecord,
    exact_opt_cost: Optional[int],
    qubo_model: Optional[QUBOModel] = None,
) -> dict[str, Any]:
    abs_gap, rel_gap = _compute_gaps(rec.best_raw_valid_cost, exact_opt_cost)
    diag = qubo_model.diagnostics if qubo_model is not None else None
    return {
        "dataset_id": inst.dataset_id,
        "n_trains": inst.n_trains,
        "difficulty": inst.difficulty,
        "seed": inst.seed,
        "derived_seed": inst.derived_seed,
        "solver": solver_name,
        "encoding": rec.encoding,
        "algorithm": rec.algorithm,
        "repeat": rec.repeat,
        "penalty_scale": rec.penalty_scale,
        "status": rec.run_status,
        "raw_feasibility_pct": rec.raw_feasibility_pct,
        "total_reads": rec.total_reads,
        "valid_reads": rec.valid_reads,
        "best_feasible_cost": rec.best_raw_valid_cost if rec.best_raw_valid_cost is not None else math.nan,
        "mean_feasible_cost": rec.mean_raw_valid_cost if rec.mean_raw_valid_cost is not None else math.nan,
        "exact_opt_cost": exact_opt_cost if exact_opt_cost is not None else math.nan,
        "abs_gap": abs_gap,
        "rel_gap_pct": rel_gap,
        "mean_card_or_wall_violations": rec.mean_cardinality_or_wall_violations_per_read,
        "mean_eligibility_violations": rec.mean_eligibility_violations_per_read,
        "mean_conflict_violations": rec.mean_conflict_violations_per_read,
        "mean_total_violations": rec.mean_total_violations_per_read,
        "min_total_violations": rec.min_total_violations if rec.min_total_violations is not None else math.nan,
        "unique_bitstrings": rec.unique_solutions,
        "runtime_s": rec.runtime_s,
        "best_bound": math.nan,
        "mip_gap": math.nan,
        "nodes_or_branches": math.nan,
        "qubo_n_vars": diag.n_variables if diag is not None else math.nan,
        "qubo_n_interactions": diag.n_quadratic_interactions if diag is not None else math.nan,
        "qubo_max_abs_coeff": diag.max_abs_coefficient if diag is not None else math.nan,
        "qubo_dynamic_range": (
            diag.coefficient_dynamic_range
            if (diag is not None and diag.coefficient_dynamic_range is not None)
            else math.nan
        ),
        "normalization_scale": rec.normalization_scale,
    }


def _csv_cell(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def run_benchmark(config: dict[str, Any], out_dir: Path) -> Path:
    """Execute the configured benchmark sweep and emit runs.csv + metadata.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.csv"
    metadata_path = out_dir / "metadata.json"

    metadata: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu": platform.processor() or "unknown",
        "packages": _package_versions(),
        "config": config,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    train_counts = [int(n) for n in config["train_counts"]]
    difficulties = [str(d) for d in config["difficulties"]]
    seeds = [int(s) for s in config["seeds"]]
    solvers = [str(s) for s in config["solvers"]]

    greedy_restarts = int(config.get("greedy_restarts", 20))
    exact_time_limit_s = float(config.get("exact_time_limit_s", 60.0))
    num_threads = int(config.get("num_threads", 1))

    anneal_cfg = dict(config.get("annealing", {}))
    repeats = int(anneal_cfg.get("repeats", 1))
    num_reads = int(anneal_cfg.get("num_reads", 32))
    num_sweeps = int(anneal_cfg.get("num_sweeps", 300))
    beta_min = float(anneal_cfg.get("beta_min", 0.1))
    beta_max = float(anneal_cfg.get("beta_max", 5.0))
    penalty_scales = [float(p) for p in anneal_cfg.get("penalty_scales", [1.0])]
    run_repair = bool(anneal_cfg.get("run_repair", False))

    with runs_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        csv_file.flush()

        total_rows = 0
        for n in train_counts:
            for difficulty in difficulties:
                for seed in seeds:
                    inst = generate_instance(n_trains=n, difficulty=difficulty, seed=seed)
                    print(f"Running {inst.dataset_id} ...", flush=True)

                    # Compute baseline greedy solutions & upper bound U
                    greedy_iv = solve_greedy_interval(
                        inst, seed=inst.derived_seed + 5, restarts=greedy_restarts
                    )
                    greedy_mrv = (
                        solve_greedy_mrv(
                            inst, seed=inst.derived_seed + 105, restarts=greedy_restarts
                        )
                        if "mrv_greedy" in solvers
                        else None
                    )
                    ub_candidates = [
                        res.move_cost
                        for res in (greedy_iv, greedy_mrv)
                        if res is not None and res.is_feasible and res.move_cost is not None
                    ]
                    upper_bound = (
                        min(ub_candidates)
                        if ub_candidates
                        else inst.move_cost(inst.witness_assignment)
                    )

                    # Run exact_milp first if configured so exact_opt_cost is available for all rows
                    milp_res = (
                        exact_milp.solve(
                            inst,
                            time_limit_s=exact_time_limit_s,
                            num_threads=num_threads,
                            use_cliques=True,
                        )
                        if "exact_milp" in solvers
                        else None
                    )
                    exact_opt_cost: Optional[int] = (
                        milp_res.objective
                        if (milp_res is not None and milp_res.status == "OPTIMAL")
                        else None
                    )

                    qubo_cache: dict[tuple[str, float], QUBOModel] = {}

                    def _get_qubo(enc: str, scale: float) -> QUBOModel:
                        key = (enc, scale)
                        if key not in qubo_cache:
                            if enc == "one_hot":
                                qubo_cache[key] = build_one_hot_qubo(
                                    inst,
                                    upper_bound,
                                    assign_multiplier=scale,
                                    conflict_multiplier=scale,
                                )
                            else:
                                qubo_cache[key] = build_domain_wall_qubo(
                                    inst,
                                    upper_bound,
                                    conflict_multiplier=scale,
                                    wall_multiplier=scale,
                                )
                        return qubo_cache[key]

                    instance_rows: list[dict[str, Any]] = []
                    for solver_name in solvers:
                        if solver_name == "interval_greedy":
                            instance_rows.append(
                                _row_from_assignment_result(
                                    inst, solver_name, greedy_iv, exact_opt_cost
                                )
                            )
                        elif solver_name == "mrv_greedy":
                            assert greedy_mrv is not None
                            instance_rows.append(
                                _row_from_assignment_result(
                                    inst, solver_name, greedy_mrv, exact_opt_cost
                                )
                            )
                        elif solver_name == "exact_milp":
                            assert milp_res is not None
                            instance_rows.append(
                                _row_from_assignment_result(
                                    inst, solver_name, milp_res, exact_opt_cost
                                )
                            )
                        elif solver_name == "exact_cpsat":
                            cp_res = exact_cpsat.solve(
                                inst,
                                time_limit_s=exact_time_limit_s,
                                num_threads=num_threads,
                            )
                            instance_rows.append(
                                _row_from_assignment_result(
                                    inst, solver_name, cp_res, exact_opt_cost
                                )
                            )
                        elif solver_name == "cat_sa":
                            for p_scale in penalty_scales:
                                for repeat in range(repeats):
                                    s_seed = sampler_seed(inst.derived_seed, "SA", repeat)
                                    rec = solve_categorical_sa(
                                        inst,
                                        num_reads=num_reads,
                                        num_sweeps=num_sweeps,
                                        beta_min=beta_min,
                                        beta_max=beta_max,
                                        feasible_upper_bound=upper_bound,
                                        penalty_scale=p_scale,
                                        seed=s_seed,
                                        repeat=repeat,
                                    )
                                    instance_rows.append(
                                        _row_from_run_record(
                                            inst, solver_name, rec, exact_opt_cost
                                        )
                                    )
                        elif solver_name in ("oh_sa", "dw_sa", "oh_sqa", "dw_sqa"):
                            enc = "one_hot" if solver_name.startswith("oh_") else "domain_wall"
                            alg = "SA" if solver_name.endswith("_sa") else "SQA"
                            for p_scale in penalty_scales:
                                model = _get_qubo(enc, p_scale)
                                for repeat in range(repeats):
                                    s_seed = sampler_seed(inst.derived_seed, alg, repeat)
                                    rec = run_openjij_sampler(
                                        model,
                                        inst,
                                        alg,
                                        num_reads=num_reads,
                                        num_sweeps=num_sweeps,
                                        seed=s_seed,
                                        repeat=repeat,
                                        beta_range=(beta_min, beta_max),
                                        run_repair=run_repair,
                                    )
                                    # Record the penalty_scale actually used to build the QUBO
                                    rec_with_scale = dataclasses.replace(rec, penalty_scale=p_scale)
                                    instance_rows.append(
                                        _row_from_run_record(
                                            inst,
                                            solver_name,
                                            rec_with_scale,
                                            exact_opt_cost,
                                            qubo_model=model,
                                        )
                                    )
                        else:
                            raise ValueError(f"Unknown solver in config: {solver_name!r}")

                    for row in instance_rows:
                        writer.writerow({k: _csv_cell(row[k]) for k in CSV_COLUMNS})
                    csv_file.flush()
                    total_rows += len(instance_rows)

    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["total_rows"] = total_rows
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return runs_path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run rail-qubo benchmark sweep.")
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML config file.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory.")
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    runs_path = run_benchmark(config, args.out_dir)
    print(f"Benchmark complete. Wrote {runs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
