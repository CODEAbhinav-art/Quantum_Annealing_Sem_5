"""OpenJij SA, SQA, and Reverse-SQA sampler wrappers with QUBO normalization and diagnostics."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Literal, Mapping, Optional, Sequence

from ..qubo import (
    build_domain_wall_qubo,
    build_one_hot_qubo,
    encode_assignment,
    evaluate_qubo,
    normalize_qubo,
)
from ..types import Instance, QUBOModel, RunRecord
from ..validator import move_cost, validate_qubo_sample
from .greedy import repair_from_sample, solve_greedy_interval, solve_greedy_mrv

DEFAULT_SEED_BASE = 1010000
BetaMode = Literal["auto", "fixed", "scale_matched"]


def sampler_seed(
    derived_seed: int,
    algorithm: str,
    repeat: int,
    *,
    seed_base: int = DEFAULT_SEED_BASE,
) -> int:
    """Compute paired deterministic sampler seed matching V10/V11."""
    alg = algorithm.upper()
    offset = 0 if alg == "SA" else 50000
    return int(seed_base + int(derived_seed) * 17 + offset + int(repeat))


def _create_openjij_sampler(algorithm: str) -> Any:
    try:
        import openjij as oj
    except ImportError as exc:
        raise ImportError(
            "OpenJij is required to run SA/SQA samplers. Install it with `pip install openjij`."
        ) from exc

    alg = algorithm.upper()
    if alg == "SA":
        return oj.SASampler()
    if alg in ("SQA", "REV_SQA"):
        return oj.SQASampler()
    raise ValueError(
        f"Unknown annealing algorithm: {algorithm!r}. Expected 'SA', 'SQA', or 'REV_SQA'."
    )


def _normalize_openjij_schedule(
    algorithm: str,
    schedule: Sequence[Any],
) -> list[tuple[Any, ...]]:
    """Normalize custom SA/SQA schedule into plain Python tuples without NumPy shape bugs."""
    if not schedule:
        raise ValueError("Custom schedule must not be empty")
    alg = algorithm.upper()
    first = schedule[0]

    if alg == "SA":
        if isinstance(first, (int, float)):
            return [(float(beta), 1) for beta in schedule]
        out_sa: list[tuple[float, int]] = []
        for entry in schedule:
            if len(entry) != 2:
                raise ValueError(
                    "SA schedule entries must be (beta, one_mc_step) pairs or scalar betas"
                )
            out_sa.append((float(entry[0]), int(entry[1])))
        return out_sa

    if alg in ("SQA", "REV_SQA"):
        out_sqa: list[tuple[Any, ...]] = []
        for entry in schedule:
            if not isinstance(entry, (tuple, list)):
                raise ValueError(
                    "SQA schedule entries must be (s, step_length) or (s, beta, step_length)"
                )
            if len(entry) == 2:
                out_sqa.append((float(entry[0]), int(entry[1])))
            elif len(entry) == 3:
                out_sqa.append((float(entry[0]), float(entry[1]), int(entry[2])))
            else:
                raise ValueError(
                    "SQA schedule entries must be (s, step_length) or (s, beta, step_length)"
                )
        return out_sqa

    raise ValueError(f"Unknown annealing algorithm: {algorithm!r}")


def _resolve_model(
    model: QUBOModel,
    instance: Instance,
    penalty_scale: float,
    wall_to_conflict_ratio: Optional[float],
) -> QUBOModel:
    """Rebuild model when penalty_scale != 1.0 or wall_to_conflict_ratio is explicitly set."""
    needs_rebuild = abs(penalty_scale - 1.0) > 1e-12 or (
        wall_to_conflict_ratio is not None and model.encoding == "domain_wall"
    )
    if not needs_rebuild:
        return model
    if model.encoding == "one_hot":
        return build_one_hot_qubo(
            instance,
            model.feasible_upper_bound,
            assign_multiplier=penalty_scale,
            conflict_multiplier=penalty_scale,
        )
    if model.encoding == "domain_wall":
        return build_domain_wall_qubo(
            instance,
            model.feasible_upper_bound,
            conflict_multiplier=penalty_scale,
            wall_multiplier=penalty_scale if wall_to_conflict_ratio is None else 1.0,
            wall_to_conflict_ratio=wall_to_conflict_ratio,
        )
    raise ValueError(f"Unsupported encoding for penalty scaling: {model.encoding!r}")


def _estimate_auto_sqa_beta(Q_scaled: Mapping[tuple[str, str], float], num_sweeps: int) -> float:
    """Estimate cold-end SQA beta (trotter=8) from normalized QUBO energy quantiles."""
    import openjij as oj
    from openjij.sampler.sa_sampler import geometric_ising_beta_schedule

    bqm = oj.BinaryQuadraticModel.from_qubo(dict(Q_scaled))
    ising_graph, _ = bqm.get_cxxjij_ising_graph()
    _, beta_rng = geometric_ising_beta_schedule(
        cxxgraph=ising_graph,
        num_sweeps=max(2, int(num_sweeps)),
        from_qubo=True,
        use_quantiles=True,
    )
    # beta_rng[0] is beta_max per classical spin; SQA uses beta_cl = s * beta / trotter (trotter=8).
    return float(min(8.0 * float(beta_rng[0]), 1e6))


def _build_reverse_sqa_params(
    *,
    Q_scaled: Mapping[tuple[str, str], float],
    active_model: QUBOModel,
    instance: Instance,
    num_sweeps: int,
    s_rev: float,
    pause_fraction: float,
    warm_start_source: Optional[str],
    initial_state: Optional[Mapping[str, int]],
    beta_mode: BetaMode,
    beta_range: Optional[tuple[float, float]],
) -> tuple[list[tuple[float, float, int]], float, dict[str, int]]:
    """Build Reverse-SQA schedule [(s, beta, steps), ...], gamma, and binary initial_state."""
    if not 0.0 < s_rev < 1.0:
        raise ValueError(f"reverse_sqa_s_rev must be in (0, 1), got {s_rev}")
    if not 0.0 <= pause_fraction < 1.0:
        raise ValueError(f"pause_fraction must be in [0, 1), got {pause_fraction}")

    if initial_state is not None:
        init_dict = {v: int(initial_state.get(v, 0)) for v in active_model.variables}
    else:
        source = (warm_start_source or "interval_greedy").lower()
        warm_assign: Optional[dict[int, int]] = None
        if source == "interval_greedy":
            res = solve_greedy_interval(instance, seed=instance.derived_seed + 5, restarts=20)
            if res.is_feasible:
                warm_assign = res.assignment
        elif source == "mrv_greedy":
            res = solve_greedy_mrv(instance, seed=instance.derived_seed + 105, restarts=20)
            if res.is_feasible:
                warm_assign = res.assignment
            else:
                res2 = solve_greedy_interval(instance, seed=instance.derived_seed + 5, restarts=20)
                if res2.is_feasible:
                    warm_assign = res2.assignment
        elif source == "witness":
            warm_assign = instance.witness_assignment
        else:
            raise ValueError(f"Unknown warm_start_source: {warm_start_source!r}")

        if warm_assign is None:
            warm_assign = instance.witness_assignment
        init_dict = encode_assignment(warm_assign, active_model)

    if beta_mode == "auto":
        beta_sqa = _estimate_auto_sqa_beta(Q_scaled, num_sweeps)
    elif beta_mode == "fixed":
        b_max = float(beta_range[1]) if beta_range is not None else 5.0
        beta_sqa = 8.0 * b_max
    elif beta_mode == "scale_matched":
        b_max = float(beta_range[1]) if beta_range is not None else 5.0
        max_abs = active_model.diagnostics.max_abs_coefficient if active_model.diagnostics else 1.0
        beta_sqa = 8.0 * b_max * max_abs
    else:
        raise ValueError(f"Unknown beta_mode: {beta_mode!r}")

    total_sweeps = max(3, int(num_sweeps))
    pause_steps = int(round(total_sweeps * float(pause_fraction)))
    remaining = max(2, total_sweeps - pause_steps)
    ramp_down = max(1, remaining // 2)
    ramp_up = max(1, remaining - ramp_down)

    sched: list[tuple[float, float, int]] = []
    for k in range(1, ramp_down + 1):
        s_val = 1.0 - (1.0 - float(s_rev)) * (k / ramp_down)
        sched.append((float(s_val), beta_sqa, 1))
    if pause_steps > 0:
        sched.append((float(s_rev), beta_sqa, int(pause_steps)))
    for k in range(1, ramp_up + 1):
        s_val = float(s_rev) + (1.0 - float(s_rev)) * (k / ramp_up)
        sched.append((float(s_val), beta_sqa, 1))

    # Scale gamma so transverse field beta_cl * gamma * (1 - s_rev) stays well-conditioned (~O(1))
    beta_cl = beta_sqa / 8.0
    gamma = float(max(1e-4, 1.0 / max(beta_cl * max(1.0 - float(s_rev), 0.05), 1e-4)))

    warm_val = validate_qubo_sample(init_dict, instance, active_model)
    warm_cost: Optional[int] = (
        move_cost(warm_val.decoded_assignment, instance)
        if (warm_val.is_feasible and warm_val.decoded_assignment is not None)
        else None
    )
    return sched, gamma, init_dict, warm_cost


def run_openjij_sampler(
    model: QUBOModel,
    instance: Instance,
    algorithm: str,
    *,
    num_reads: int,
    num_sweeps: int,
    seed: int,
    repeat: int = 0,
    phase: str = "MAIN",
    penalty_scale: float = 1.0,
    wall_to_conflict_ratio: Optional[float] = None,
    beta_mode: BetaMode = "auto",
    beta_range: Optional[tuple[float, float]] = None,
    schedule: Optional[Sequence[Any]] = None,
    reverse_sqa_s_rev: Optional[float] = None,
    pause_fraction: float = 0.2,
    warm_start_source: Optional[str] = "interval_greedy",
    initial_state: Optional[Mapping[str, int]] = None,
    run_repair: bool = False,
    repair_restarts: int = 5,
    sampler: Optional[Any] = None,
) -> RunRecord:
    """Run OpenJij SA, SQA, or Reverse-SQA on a normalized QUBO and collect violation diagnostics."""
    alg = algorithm.upper()
    if beta_mode not in ("auto", "fixed", "scale_matched"):
        raise ValueError(f"Unknown beta_mode: {beta_mode!r}")

    active_model = _resolve_model(
        model, instance, float(penalty_scale), wall_to_conflict_ratio
    )
    active_sampler = sampler if sampler is not None else _create_openjij_sampler(alg)
    Q_scaled, offset_scaled, scale = normalize_qubo(active_model.Q, active_model.offset)

    sample_kwargs: dict[str, Any] = {
        "num_reads": int(num_reads),
        "seed": int(seed),
    }

    warm_start_cost: Optional[int] = None
    if reverse_sqa_s_rev is not None:
        if alg not in ("SQA", "REV_SQA"):
            raise ValueError("reverse_sqa_s_rev is only valid for SQA / REV_SQA")
        if schedule is not None:
            raise ValueError("Cannot specify both schedule and reverse_sqa_s_rev")
        rev_sched, rev_gamma, init_dict, warm_start_cost = _build_reverse_sqa_params(
            Q_scaled=Q_scaled,
            active_model=active_model,
            instance=instance,
            num_sweeps=num_sweeps,
            s_rev=float(reverse_sqa_s_rev),
            pause_fraction=float(pause_fraction),
            warm_start_source=warm_start_source,
            initial_state=initial_state,
            beta_mode=beta_mode,
            beta_range=beta_range,
        )
        sample_kwargs["schedule"] = rev_sched
        sample_kwargs["gamma"] = rev_gamma
        sample_kwargs["initial_state"] = init_dict
        alg_label = "REV_SQA"
    elif schedule is not None:
        sample_kwargs["schedule"] = _normalize_openjij_schedule(alg, schedule)
        if initial_state is not None:
            sample_kwargs["initial_state"] = dict(initial_state)
        alg_label = alg
    else:
        sample_kwargs["num_sweeps"] = int(num_sweeps)
        if initial_state is not None:
            sample_kwargs["initial_state"] = dict(initial_state)
        if beta_mode == "fixed":
            b_min, b_max = beta_range if beta_range is not None else (0.1, 5.0)
            sample_kwargs["beta_min"] = float(b_min)
            sample_kwargs["beta_max"] = float(b_max)
        elif beta_mode == "scale_matched":
            b_min, b_max = beta_range if beta_range is not None else (0.1, 5.0)
            pre_max_abs = (
                active_model.diagnostics.max_abs_coefficient
                if active_model.diagnostics is not None
                else 1.0
            )
            sample_kwargs["beta_min"] = float(b_min) * pre_max_abs
            sample_kwargs["beta_max"] = float(b_max) * pre_max_abs
        alg_label = alg

    sampler_class = f"{active_sampler.__class__.__module__}.{active_sampler.__class__.__name__}"

    start = time.perf_counter()
    response = active_sampler.sample_qubo(Q_scaled, **sample_kwargs)
    runtime = time.perf_counter() - start

    response_info = getattr(response, "info", {})
    variables = list(response.variables)
    model_var_order = active_model.variables

    total_reads = 0
    valid_reads = 0
    valid_cost_sum = 0.0
    equal_warm_reads = 0
    strictly_better_reads = 0
    repair_success_reads = 0
    best_raw_cost: Optional[int] = None
    best_assignment: Optional[dict[int, int]] = None
    best_qubo_energy: Optional[float] = None
    best_repaired_cost: Optional[int] = None
    mean_repaired_sum = 0.0
    min_total_violations: Optional[int] = None
    unique_bitstring_set: set[tuple[int, ...]] = set()

    card_or_wall_weighted = 0
    eligibility_weighted = 0
    conflict_weighted = 0
    total_violation_weighted = 0

    for sample_index, (sample_arr, _energy, occurrence) in enumerate(response.record):
        sample = dict(zip(variables, [int(v) for v in sample_arr]))
        for var_name in model_var_order:
            sample.setdefault(var_name, 0)

        bit_tuple = tuple(sample[v] for v in model_var_order)
        unique_bitstring_set.add(bit_tuple)

        occ = int(occurrence)
        total_reads += occ
        q_energy = evaluate_qubo(active_model, sample)
        if best_qubo_energy is None or q_energy < best_qubo_energy:
            best_qubo_energy = q_energy

        val = validate_qubo_sample(sample, instance, active_model)
        if val.is_feasible and val.decoded_assignment is not None:
            valid_reads += occ
            cost = move_cost(val.decoded_assignment, instance)
            valid_cost_sum += cost * occ
            if warm_start_cost is not None:
                if cost == warm_start_cost:
                    equal_warm_reads += occ
                elif cost < warm_start_cost:
                    strictly_better_reads += occ
            if best_raw_cost is None or cost < best_raw_cost:
                best_raw_cost = cost
                best_assignment = dict(val.decoded_assignment)

        if run_repair:
            repair = repair_from_sample(
                sample,
                instance,
                active_model,
                seed=int(seed) + sample_index * 7919,
                restarts=repair_restarts,
            )
            if repair.success and repair.cost is not None:
                repair_success_reads += occ
                mean_repaired_sum += repair.cost * occ
                if best_repaired_cost is None or repair.cost < best_repaired_cost:
                    best_repaired_cost = repair.cost

        card_or_wall_weighted += val.cardinality_or_wall_violations * occ
        eligibility_weighted += val.eligibility_violations * occ
        conflict_weighted += val.conflict_violations * occ
        total_violation_weighted += val.total_violations * occ
        if min_total_violations is None or val.total_violations < min_total_violations:
            min_total_violations = val.total_violations

    raw_feasibility_pct = (100.0 * valid_reads / total_reads) if total_reads else math.nan
    repair_pct: Optional[float] = (
        (100.0 * repair_success_reads / total_reads) if total_reads else math.nan
    ) if run_repair else None
    mean_repaired_cost: Optional[float] = (
        (mean_repaired_sum / repair_success_reads) if (run_repair and repair_success_reads) else None
    )

    # Avoid serializing huge initial_state/schedule dicts in metadata if not needed
    kwargs_log = {
        k: (f"<schedule:{len(v)}>" if k == "schedule" else (f"<init:{len(v)}>" if k == "initial_state" else v))
        for k, v in sample_kwargs.items()
    }

    pct_equal_warm: Optional[float] = (
        (100.0 * equal_warm_reads / total_reads)
        if (warm_start_cost is not None and total_reads)
        else None
    )
    pct_better_warm: Optional[float] = (
        (100.0 * strictly_better_reads / total_reads)
        if (warm_start_cost is not None and total_reads)
        else None
    )

    return RunRecord(
        dataset_id=instance.dataset_id,
        n_trains=instance.n_trains,
        difficulty=instance.difficulty,
        seed=instance.seed,
        encoding=active_model.encoding,
        algorithm=alg_label,
        repeat=int(repeat),
        sampler_seed=int(seed),
        num_reads=int(num_reads),
        num_sweeps=int(num_sweeps),
        run_status="OK",
        error="",
        runtime_s=runtime,
        total_reads=total_reads,
        valid_reads=valid_reads,
        raw_feasibility_pct=raw_feasibility_pct,
        best_raw_valid_cost=best_raw_cost,
        mean_raw_valid_cost=(valid_cost_sum / valid_reads if valid_reads else None),
        mean_cardinality_or_wall_violations_per_read=(
            card_or_wall_weighted / total_reads if total_reads else math.nan
        ),
        mean_eligibility_violations_per_read=(
            eligibility_weighted / total_reads if total_reads else math.nan
        ),
        mean_conflict_violations_per_read=(
            conflict_weighted / total_reads if total_reads else math.nan
        ),
        mean_total_violations_per_read=(
            total_violation_weighted / total_reads if total_reads else math.nan
        ),
        normalization_scale=scale,
        best_qubo_energy=best_qubo_energy,
        best_assignment=best_assignment,
        repair_success_reads=repair_success_reads,
        repair_success_pct=repair_pct,
        best_repaired_cost=best_repaired_cost,
        mean_repaired_cost=mean_repaired_cost,
        min_total_violations=min_total_violations,
        unique_solutions=len(unique_bitstring_set),
        penalty_scale=float(penalty_scale),
        beta_mode=beta_mode,
        wall_to_conflict_ratio=active_model.wall_to_conflict_ratio,
        s_rev=float(reverse_sqa_s_rev) if reverse_sqa_s_rev is not None else None,
        warm_start_cost=warm_start_cost,
        pct_equal_to_warm_start=pct_equal_warm,
        pct_strictly_better_than_warm_start=pct_better_warm,
        phase=phase,
        sampler_class=sampler_class,
        metadata={
            "offset_scaled": offset_scaled,
            "sample_kwargs_json": json.dumps(kwargs_log, sort_keys=True),
            "response_info_json": json.dumps(response_info, sort_keys=True, default=repr),
        },
    )
