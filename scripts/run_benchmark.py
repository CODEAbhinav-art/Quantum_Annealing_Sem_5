"""Unified config-driven benchmark runner for classical, exact, and annealing solvers."""

from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import dataclasses
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import yaml

from rail_qubo import (
    Instance,
    QUBOModel,
    build_domain_wall_qubo,
    build_one_hot_qubo,
    generate_congestion_instance,
    generate_instance,
    make_dataset_id,
    max_interval_concurrency,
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
    "target_utilization",
    "seed",
    "derived_seed",
    "max_interval_concurrency",
    "mean_conflict_degree",
    "solver",
    "encoding",
    "algorithm",
    "repeat",
    "num_sweeps",
    "beta_mode",
    "penalty_scale",
    "wall_to_conflict_ratio",
    "s_rev",
    "warm_start_cost",
    "pct_equal_to_warm_start",
    "pct_strictly_better_than_warm_start",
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
    "pre_norm_max_abs",
    "pre_norm_dynamic_range",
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


def _norm_key_token(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float):
        if math.isnan(val):
            return ""
        return f"{val:.6g}"
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return ""
    try:
        f = float(s)
        if math.isnan(f):
            return ""
        return f"{f:.6g}"
    except ValueError:
        return s


def _make_row_key(
    dataset_id: str,
    solver: str,
    repeat: Any,
    num_sweeps: Any,
    beta_mode: Any,
    penalty_scale: Any,
    wall_to_conflict_ratio: Any,
    s_rev: Any,
) -> tuple[str, ...]:
    return (
        str(dataset_id),
        str(solver),
        _norm_key_token(repeat),
        _norm_key_token(num_sweeps),
        str(beta_mode or ""),
        _norm_key_token(penalty_scale),
        _norm_key_token(wall_to_conflict_ratio),
        _norm_key_token(s_rev),
    )


def _row_key_from_dict(row: Mapping[str, Any]) -> tuple[str, ...]:
    return _make_row_key(
        row["dataset_id"],
        row["solver"],
        row.get("repeat", ""),
        row.get("num_sweeps", ""),
        row.get("beta_mode", ""),
        row.get("penalty_scale", ""),
        row.get("wall_to_conflict_ratio", ""),
        row.get("s_rev", ""),
    )


def _instance_base_fields(
    inst: Instance,
    max_conc: int,
    mean_deg: float,
) -> dict[str, Any]:
    return {
        "dataset_id": inst.dataset_id,
        "n_trains": inst.n_trains,
        "difficulty": inst.difficulty,
        "target_utilization": inst.target_utilization,
        "seed": inst.seed,
        "derived_seed": inst.derived_seed,
        "max_interval_concurrency": max_conc,
        "mean_conflict_degree": mean_deg,
    }


def _row_from_assignment_result(
    inst: Instance,
    max_conc: int,
    mean_deg: float,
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
        **_instance_base_fields(inst, max_conc, mean_deg),
        "solver": solver_name,
        "encoding": "categorical",
        "algorithm": solver_name.upper(),
        "repeat": 0,
        "num_sweeps": math.nan,
        "beta_mode": "",
        "penalty_scale": math.nan,
        "wall_to_conflict_ratio": math.nan,
        "s_rev": math.nan,
        "warm_start_cost": math.nan,
        "pct_equal_to_warm_start": math.nan,
        "pct_strictly_better_than_warm_start": math.nan,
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
        "pre_norm_max_abs": math.nan,
        "pre_norm_dynamic_range": math.nan,
        "normalization_scale": math.nan,
    }


def _row_from_run_record(
    inst: Instance,
    max_conc: int,
    mean_deg: float,
    solver_name: str,
    rec: RunRecord,
    exact_opt_cost: Optional[int],
    qubo_model: Optional[QUBOModel] = None,
    wall_ratio_label: Any = math.nan,
) -> dict[str, Any]:
    abs_gap, rel_gap = _compute_gaps(rec.best_raw_valid_cost, exact_opt_cost)
    diag = qubo_model.diagnostics if qubo_model is not None else None
    return {
        **_instance_base_fields(inst, max_conc, mean_deg),
        "solver": solver_name,
        "encoding": rec.encoding,
        "algorithm": rec.algorithm,
        "repeat": rec.repeat,
        "num_sweeps": rec.num_sweeps,
        "beta_mode": rec.beta_mode,
        "penalty_scale": rec.penalty_scale,
        "wall_to_conflict_ratio": wall_ratio_label,
        "s_rev": rec.s_rev if rec.s_rev is not None else math.nan,
        "warm_start_cost": rec.warm_start_cost if rec.warm_start_cost is not None else math.nan,
        "pct_equal_to_warm_start": (
            rec.pct_equal_to_warm_start if rec.pct_equal_to_warm_start is not None else math.nan
        ),
        "pct_strictly_better_than_warm_start": (
            rec.pct_strictly_better_than_warm_start
            if rec.pct_strictly_better_than_warm_start is not None
            else math.nan
        ),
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
        "pre_norm_max_abs": diag.max_abs_coefficient if diag is not None else math.nan,
        "pre_norm_dynamic_range": (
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


def _parse_wall_ratios(anneal_cfg: dict[str, Any]) -> list[Optional[float]]:
    if "wall_to_conflict_ratios" in anneal_cfg:
        raw_list = anneal_cfg["wall_to_conflict_ratios"]
    elif "wall_to_conflict_ratio" in anneal_cfg:
        raw_list = [anneal_cfg["wall_to_conflict_ratio"]]
    else:
        return [None]

    parsed: list[Optional[float]] = []
    for item in raw_list:
        if item is None or str(item).lower() == "theoretical":
            parsed.append(None)
        else:
            parsed.append(float(item))
    return parsed


def _parse_beta_modes(anneal_cfg: dict[str, Any]) -> list[str]:
    if "beta_modes" in anneal_cfg:
        return [str(m) for m in anneal_cfg["beta_modes"]]
    return [str(anneal_cfg.get("beta_mode", "auto"))]


def _resolve_seeds_for_n(config: dict[str, Any], n_trains: int) -> list[int]:
    by_n = config.get("seeds_by_n")
    if isinstance(by_n, dict):
        if n_trains in by_n:
            return [int(s) for s in by_n[n_trains]]
        if str(n_trains) in by_n:
            return [int(s) for s in by_n[str(n_trains)]]
    return [int(s) for s in config["seeds"]]


def _resolve_sweeps_list(anneal_cfg: dict[str, Any], n_trains: int) -> list[int]:
    if "num_sweeps_list" in anneal_cfg:
        return [int(s) for s in anneal_cfg["num_sweeps_list"]]
    by_n = anneal_cfg.get("num_sweeps_by_n")
    if isinstance(by_n, dict):
        if n_trains in by_n:
            return [int(by_n[n_trains])]
        if str(n_trains) in by_n:
            return [int(by_n[str(n_trains)])]
    return [int(anneal_cfg.get("num_sweeps", 300))]


def _expected_instance_keys(
    dataset_id: str,
    solvers: list[str],
    sweeps_list: list[int],
    beta_modes: list[str],
    penalty_scales: list[float],
    wall_ratios: list[Optional[float]],
    s_rev_values: list[float],
    repeats: int,
) -> list[tuple[str, ...]]:
    keys: list[tuple[str, ...]] = []
    for solver_name in solvers:
        if solver_name in ("interval_greedy", "mrv_greedy", "exact_milp", "exact_cpsat"):
            keys.append(_make_row_key(dataset_id, solver_name, 0, "", "", "", "", ""))
        elif solver_name == "cat_sa":
            for sweeps in sweeps_list:
                for p_scale in penalty_scales:
                    for repeat in range(repeats):
                        keys.append(
                            _make_row_key(
                                dataset_id, solver_name, repeat, sweeps, "fixed", p_scale, "", ""
                            )
                        )
        elif solver_name in ("oh_sa", "dw_sa", "oh_sqa", "dw_sqa"):
            enc = "one_hot" if solver_name.startswith("oh_") else "domain_wall"
            ratios = wall_ratios if enc == "domain_wall" else [None]
            for sweeps in sweeps_list:
                for b_mode in beta_modes:
                    for p_scale in penalty_scales:
                        for w_ratio in ratios:
                            r_label: Any = (
                                "theoretical"
                                if (enc == "domain_wall" and w_ratio is None)
                                else (w_ratio if w_ratio is not None else "")
                            )
                            for repeat in range(repeats):
                                keys.append(
                                    _make_row_key(
                                        dataset_id,
                                        solver_name,
                                        repeat,
                                        sweeps,
                                        b_mode,
                                        p_scale,
                                        r_label,
                                        "",
                                    )
                                )
        elif solver_name in ("oh_rev_sqa", "dw_rev_sqa"):
            enc = "one_hot" if solver_name.startswith("oh_") else "domain_wall"
            ratios = wall_ratios if enc == "domain_wall" else [None]
            for sweeps in sweeps_list:
                for b_mode in beta_modes:
                    for p_scale in penalty_scales:
                        for w_ratio in ratios:
                            r_label = (
                                "theoretical"
                                if (enc == "domain_wall" and w_ratio is None)
                                else (w_ratio if w_ratio is not None else "")
                            )
                            for s_rev in s_rev_values:
                                for repeat in range(repeats):
                                    keys.append(
                                        _make_row_key(
                                            dataset_id,
                                            solver_name,
                                            repeat,
                                            sweeps,
                                            b_mode,
                                            p_scale,
                                            r_label,
                                            s_rev,
                                        )
                                    )
    return keys


def run_benchmark(config: dict[str, Any], out_dir: Path, *, resume: bool = False) -> Path:
    """Execute the configured benchmark sweep and emit runs.csv + metadata.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.csv"
    metadata_path = out_dir / "metadata.json"

    completed_keys: set[tuple[str, ...]] = set()
    cached_exact_opt: dict[str, Optional[int]] = {}
    file_mode = "w"
    write_header = True

    if resume and runs_path.exists():
        with runs_path.open("r", newline="", encoding="utf-8") as existing_f:
            reader = csv.DictReader(existing_f)
            if reader.fieldnames != CSV_COLUMNS:
                raise ValueError(
                    f"Cannot resume {runs_path}: CSV header mismatch. Expected {CSV_COLUMNS}, got {reader.fieldnames}"
                )
            for row in reader:
                completed_keys.add(_row_key_from_dict(row))
                ds_id = row["dataset_id"]
                if row.get("exact_opt_cost"):
                    cached_exact_opt[ds_id] = int(float(row["exact_opt_cost"]))
        file_mode = "a"
        write_header = False

    metadata: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "resumed": bool(resume and not write_header),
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
    solvers = [str(s) for s in config["solvers"]]

    target_utils = config.get("target_utilizations")
    difficulties = [str(d) for d in config.get("difficulties", [])]
    if target_utils is not None:
        scenario_specs: list[tuple[str, Optional[float]]] = [
            ("congestion", float(u)) for u in target_utils
        ]
        congestion_max_delay = int(config.get("congestion_max_delay", 10))
        congestion_dwell_range = tuple(int(x) for x in config.get("congestion_dwell_range", [15, 25]))
        congestion_nominal_agreement = float(config.get("congestion_nominal_agreement", 0.55))
    else:
        scenario_specs = [(d, None) for d in difficulties]

    greedy_restarts = int(config.get("greedy_restarts", 20))
    exact_time_limit_s = float(config.get("exact_time_limit_s", 60.0))
    num_threads = int(config.get("num_threads", 1))

    anneal_cfg = dict(config.get("annealing", {}))
    repeats = int(anneal_cfg.get("repeats", 1))
    num_reads = int(anneal_cfg.get("num_reads", 32))
    beta_modes = _parse_beta_modes(anneal_cfg)
    beta_min = float(anneal_cfg.get("beta_min", 0.1))
    beta_max = float(anneal_cfg.get("beta_max", 5.0))
    penalty_scales = [float(p) for p in anneal_cfg.get("penalty_scales", [1.0])]
    wall_ratios = _parse_wall_ratios(anneal_cfg)
    run_repair = bool(anneal_cfg.get("run_repair", False))

    rev_cfg = dict(config.get("reverse_sqa", {}))
    s_rev_values = [float(x) for x in rev_cfg.get("s_rev_values", [0.7])]
    pause_fraction = float(rev_cfg.get("pause_fraction", 0.2))
    warm_start_source = str(rev_cfg.get("warm_start_source", "interval_greedy"))

    with runs_path.open(file_mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            csv_file.flush()

        new_rows_written = 0
        for n in train_counts:
            sweeps_list = _resolve_sweeps_list(anneal_cfg, n)
            seeds_for_n = _resolve_seeds_for_n(config, n)
            for difficulty, util_val in scenario_specs:
                for seed in seeds_for_n:
                    if util_val is not None:
                        u_pct = int(round(float(util_val) * 100))
                        expected_ds_id = f"N{n}_U{u_pct:02d}_S{seed}"
                    else:
                        expected_ds_id = make_dataset_id(n, difficulty, seed)

                    expected_keys = _expected_instance_keys(
                        expected_ds_id,
                        solvers,
                        sweeps_list,
                        beta_modes,
                        penalty_scales,
                        wall_ratios,
                        s_rev_values,
                        repeats,
                    )
                    if resume and all(k in completed_keys for k in expected_keys):
                        print(f"Skipping completed {expected_ds_id}", flush=True)
                        continue

                    if util_val is not None:
                        inst = generate_congestion_instance(
                            n_trains=n,
                            target_utilization=util_val,
                            seed=seed,
                            max_delay=congestion_max_delay,
                            dwell_range=(congestion_dwell_range[0], congestion_dwell_range[1]),
                            nominal_agreement=congestion_nominal_agreement,
                        )
                    else:
                        inst = generate_instance(n_trains=n, difficulty=difficulty, seed=seed)

                    print(f"Running {inst.dataset_id} ...", flush=True)
                    max_conc = max_interval_concurrency(inst.trains, inst.clearance_min)
                    mean_deg = (2.0 * len(inst.conflicts) / n) if n else 0.0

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

                    milp_key = _make_row_key(inst.dataset_id, "exact_milp", 0, "", "", "", "", "")
                    if "exact_milp" in solvers:
                        if resume and milp_key in completed_keys and inst.dataset_id in cached_exact_opt:
                            milp_res = None
                            exact_opt_cost: Optional[int] = cached_exact_opt[inst.dataset_id]
                        else:
                            milp_res = exact_milp.solve(
                                inst,
                                time_limit_s=exact_time_limit_s,
                                num_threads=num_threads,
                                use_cliques=True,
                            )
                            exact_opt_cost = (
                                milp_res.objective if milp_res.status == "OPTIMAL" else None
                            )
                    else:
                        milp_res = None
                        exact_opt_cost = cached_exact_opt.get(inst.dataset_id)

                    qubo_cache: dict[tuple[str, float, Optional[float]], QUBOModel] = {}

                    def _get_qubo(enc: str, scale: float, w_ratio: Optional[float]) -> QUBOModel:
                        key = (enc, scale, w_ratio if enc == "domain_wall" else None)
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
                                    wall_multiplier=scale if w_ratio is None else 1.0,
                                    wall_to_conflict_ratio=w_ratio,
                                )
                        return qubo_cache[key]

                    instance_rows: list[dict[str, Any]] = []
                    for solver_name in solvers:
                        if solver_name == "interval_greedy":
                            key = _make_row_key(inst.dataset_id, solver_name, 0, "", "", "", "", "")
                            if key not in completed_keys:
                                instance_rows.append(
                                    _row_from_assignment_result(
                                        inst, max_conc, mean_deg, solver_name, greedy_iv, exact_opt_cost
                                    )
                                )
                        elif solver_name == "mrv_greedy":
                            key = _make_row_key(inst.dataset_id, solver_name, 0, "", "", "", "", "")
                            if key not in completed_keys:
                                assert greedy_mrv is not None
                                instance_rows.append(
                                    _row_from_assignment_result(
                                        inst, max_conc, mean_deg, solver_name, greedy_mrv, exact_opt_cost
                                    )
                                )
                        elif solver_name == "exact_milp":
                            if milp_key not in completed_keys and milp_res is not None:
                                instance_rows.append(
                                    _row_from_assignment_result(
                                        inst, max_conc, mean_deg, solver_name, milp_res, exact_opt_cost
                                    )
                                )
                        elif solver_name == "exact_cpsat":
                            key = _make_row_key(inst.dataset_id, solver_name, 0, "", "", "", "", "")
                            if key not in completed_keys:
                                cp_res = exact_cpsat.solve(
                                    inst,
                                    time_limit_s=exact_time_limit_s,
                                    num_threads=num_threads,
                                )
                                instance_rows.append(
                                    _row_from_assignment_result(
                                        inst, max_conc, mean_deg, solver_name, cp_res, exact_opt_cost
                                    )
                                )
                        elif solver_name == "cat_sa":
                            for sweeps in sweeps_list:
                                for p_scale in penalty_scales:
                                    for repeat in range(repeats):
                                        key = _make_row_key(
                                            inst.dataset_id, solver_name, repeat, sweeps, "fixed", p_scale, "", ""
                                        )
                                        if key in completed_keys:
                                            continue
                                        s_seed = sampler_seed(inst.derived_seed, "SA", repeat)
                                        rec = solve_categorical_sa(
                                            inst,
                                            num_reads=num_reads,
                                            num_sweeps=sweeps,
                                            beta_min=beta_min,
                                            beta_max=beta_max,
                                            feasible_upper_bound=upper_bound,
                                            penalty_scale=p_scale,
                                            seed=s_seed,
                                            repeat=repeat,
                                        )
                                        instance_rows.append(
                                            _row_from_run_record(
                                                inst, max_conc, mean_deg, solver_name, rec, exact_opt_cost
                                            )
                                        )
                        elif solver_name in ("oh_sa", "dw_sa", "oh_sqa", "dw_sqa"):
                            enc = "one_hot" if solver_name.startswith("oh_") else "domain_wall"
                            alg = "SA" if solver_name.endswith("_sa") else "SQA"
                            ratios_for_solver: list[Optional[float]] = (
                                wall_ratios if enc == "domain_wall" else [None]
                            )
                            for sweeps in sweeps_list:
                                for b_mode in beta_modes:
                                    for p_scale in penalty_scales:
                                        for w_ratio in ratios_for_solver:
                                            ratio_label: Any = (
                                                "theoretical"
                                                if (enc == "domain_wall" and w_ratio is None)
                                                else (w_ratio if w_ratio is not None else math.nan)
                                            )
                                            for repeat in range(repeats):
                                                key = _make_row_key(
                                                    inst.dataset_id,
                                                    solver_name,
                                                    repeat,
                                                    sweeps,
                                                    b_mode,
                                                    p_scale,
                                                    ratio_label,
                                                    "",
                                                )
                                                if key in completed_keys:
                                                    continue
                                                model = _get_qubo(enc, p_scale, w_ratio)
                                                s_seed = sampler_seed(inst.derived_seed, alg, repeat)
                                                rec = run_openjij_sampler(
                                                    model,
                                                    inst,
                                                    alg,
                                                    num_reads=num_reads,
                                                    num_sweeps=sweeps,
                                                    seed=s_seed,
                                                    repeat=repeat,
                                                    beta_mode=b_mode,  # type: ignore[arg-type]
                                                    beta_range=(beta_min, beta_max) if b_mode != "auto" else None,
                                                    run_repair=run_repair,
                                                )
                                                rec_logged = dataclasses.replace(rec, penalty_scale=p_scale)
                                                instance_rows.append(
                                                    _row_from_run_record(
                                                        inst,
                                                        max_conc,
                                                        mean_deg,
                                                        solver_name,
                                                        rec_logged,
                                                        exact_opt_cost,
                                                        qubo_model=model,
                                                        wall_ratio_label=ratio_label,
                                                    )
                                                )
                        elif solver_name in ("oh_rev_sqa", "dw_rev_sqa"):
                            enc = "one_hot" if solver_name.startswith("oh_") else "domain_wall"
                            ratios_for_solver = wall_ratios if enc == "domain_wall" else [None]
                            for sweeps in sweeps_list:
                                for b_mode in beta_modes:
                                    for p_scale in penalty_scales:
                                        for w_ratio in ratios_for_solver:
                                            ratio_label = (
                                                "theoretical"
                                                if (enc == "domain_wall" and w_ratio is None)
                                                else (w_ratio if w_ratio is not None else math.nan)
                                            )
                                            for s_rev in s_rev_values:
                                                for repeat in range(repeats):
                                                    key = _make_row_key(
                                                        inst.dataset_id,
                                                        solver_name,
                                                        repeat,
                                                        sweeps,
                                                        b_mode,
                                                        p_scale,
                                                        ratio_label,
                                                        s_rev,
                                                    )
                                                    if key in completed_keys:
                                                        continue
                                                    model = _get_qubo(enc, p_scale, w_ratio)
                                                    s_seed = sampler_seed(inst.derived_seed, "SQA", repeat)
                                                    rec = run_openjij_sampler(
                                                        model,
                                                        inst,
                                                        "SQA",
                                                        num_reads=num_reads,
                                                        num_sweeps=sweeps,
                                                        seed=s_seed,
                                                        repeat=repeat,
                                                        beta_mode=b_mode,  # type: ignore[arg-type]
                                                        beta_range=(beta_min, beta_max) if b_mode != "auto" else None,
                                                        reverse_sqa_s_rev=s_rev,
                                                        pause_fraction=pause_fraction,
                                                        warm_start_source=warm_start_source,
                                                        run_repair=run_repair,
                                                    )
                                                    rec_logged = dataclasses.replace(rec, penalty_scale=p_scale)
                                                    instance_rows.append(
                                                        _row_from_run_record(
                                                            inst,
                                                            max_conc,
                                                            mean_deg,
                                                            solver_name,
                                                            rec_logged,
                                                            exact_opt_cost,
                                                            qubo_model=model,
                                                            wall_ratio_label=ratio_label,
                                                        )
                                                    )
                        else:
                            raise ValueError(f"Unknown solver in config: {solver_name!r}")

                    for row in instance_rows:
                        writer.writerow({k: _csv_cell(row[k]) for k in CSV_COLUMNS})
                        completed_keys.add(_row_key_from_dict(row))
                    csv_file.flush()
                    new_rows_written += len(instance_rows)

    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["new_rows_written"] = new_rows_written
    metadata["total_completed_keys"] = len(completed_keys)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return runs_path


@contextlib.contextmanager
def _keep_awake_guard(enabled: bool) -> Iterator[None]:
    """Prevent Windows system sleep during long benchmark sweeps when enabled."""
    if not enabled or os.name != "nt":
        yield
        return
    es_continuous = 0x80000000
    es_system_required = 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run rail-qubo benchmark sweep.")
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML config file.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing out-dir/runs.csv by skipping already-logged keys.",
    )
    parser.add_argument(
        "--keep-awake",
        action="store_true",
        help="Prevent Windows sleep/standby while the benchmark runs.",
    )
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    with _keep_awake_guard(args.keep_awake):
        runs_path = run_benchmark(config, args.out_dir, resume=args.resume)
    print(f"Benchmark complete. Wrote {runs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
