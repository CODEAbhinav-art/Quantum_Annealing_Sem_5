"""Direct non-QUBO Categorical Simulated Annealing baseline over z_i in P_i."""

from __future__ import annotations

import math
import random
import time
from typing import Optional

from ..types import Instance, RunRecord
from ..validator import move_cost, validate_assignment
from .greedy import solve_greedy_interval


def _compute_conflicts_and_move(
    assignment: list[int],
    instance: Instance,
    neighbours: list[tuple[int, ...]],
) -> tuple[int, int]:
    """Compute exact (move_cost, conflict_count) from scratch for initialization/verification."""
    m_cost = sum(
        1 for i, p in enumerate(assignment) if p != instance.trains[i].nominal_platform
    )
    conflicts = 0
    for i, nbrs in enumerate(neighbours):
        p_i = assignment[i]
        for j in nbrs:
            if i < j and assignment[j] == p_i:
                conflicts += 1
    return m_cost, conflicts


def solve_categorical_sa(
    instance: Instance,
    *,
    num_reads: int = 32,
    num_sweeps: int = 300,
    beta_min: float = 0.1,
    beta_max: float = 5.0,
    lambda_conflict: Optional[float] = None,
    feasible_upper_bound: Optional[int] = None,
    penalty_scale: float = 1.0,
    seed: int = 0,
    repeat: int = 0,
    phase: str = "MAIN",
) -> RunRecord:
    """Run direct Categorical SA over train platform assignments z_i in P_i.

    Energy function:
        E(z) = move_cost(z) + lambda_C * conflict_count(z)
    where lambda_C defaults to (U + 1) * penalty_scale, with U obtained from
    the interval-greedy baseline (or witness fallback) if not explicitly provided.
    """
    if num_reads < 1 or num_sweeps < 1:
        raise ValueError("num_reads and num_sweeps must be >= 1")
    if beta_min <= 0.0 or beta_max <= 0.0:
        raise ValueError("beta_min and beta_max must be > 0")

    start_time = time.perf_counter()
    n = instance.n_trains

    if lambda_conflict is not None:
        base_lambda = float(lambda_conflict)
    else:
        if feasible_upper_bound is None:
            greedy = solve_greedy_interval(
                instance, seed=instance.derived_seed + 5, restarts=20
            )
            if greedy.is_feasible and greedy.move_cost is not None:
                u = greedy.move_cost
            else:
                u = instance.move_cost(instance.witness_assignment)
        else:
            u = int(feasible_upper_bound)
        base_lambda = float(u + 1)

    effective_lambda = base_lambda * float(penalty_scale)

    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in instance.conflicts:
        adj[i].append(j)
        adj[j].append(i)
    neighbours: list[tuple[int, ...]] = [tuple(nbrs) for nbrs in adj]

    eligible_by_train = [t.eligible_platforms for t in instance.trains]
    elig_lengths = [len(el) for el in eligible_by_train]
    nominal_by_train = [t.nominal_platform for t in instance.trains]

    if num_sweeps == 1:
        betas = [float(beta_max)]
    else:
        ratio = float(beta_max) / float(beta_min)
        betas = [
            float(beta_min) * (ratio ** (s / (num_sweeps - 1)))
            for s in range(num_sweeps)
        ]

    py_rng = random.Random(int(seed))
    randrange = py_rng.randrange
    rand_float = py_rng.random
    math_exp = math.exp

    valid_reads = 0
    best_raw_cost: Optional[int] = None
    valid_cost_sum = 0.0
    best_assignment: Optional[dict[int, int]] = None
    best_energy: Optional[float] = None
    total_conflict_violations = 0
    total_eligibility_violations = 0
    total_card_violations = 0
    total_violations_sum = 0
    min_total_violations: Optional[int] = None
    unique_vectors: set[tuple[int, ...]] = set()

    for _read in range(int(num_reads)):
        z = [eligible_by_train[i][randrange(elig_lengths[i])] for i in range(n)]
        cur_move, cur_conflicts = _compute_conflicts_and_move(z, instance, neighbours)

        for beta in betas:
            neg_beta = -beta
            for _step in range(n):
                i = randrange(n)
                k_elig = elig_lengths[i]
                if k_elig <= 1:
                    continue
                elig = eligible_by_train[i]
                old_p = z[i]
                new_p = elig[randrange(k_elig - 1)]
                if new_p == old_p:
                    new_p = elig[k_elig - 1]

                nom = nominal_by_train[i]
                delta_move = (1 if new_p != nom else 0) - (1 if old_p != nom else 0)

                old_c = 0
                new_c = 0
                for j in neighbours[i]:
                    zj = z[j]
                    if zj == old_p:
                        old_c += 1
                    elif zj == new_p:
                        new_c += 1
                delta_conflicts = new_c - old_c
                delta_e = delta_move + effective_lambda * delta_conflicts

                if delta_e <= 0.0 or rand_float() < math_exp(neg_beta * delta_e):
                    z[i] = new_p
                    cur_move += delta_move
                    cur_conflicts += delta_conflicts

        vec = tuple(z)
        unique_vectors.add(vec)
        cand = {i: p for i, p in enumerate(z)}
        val = validate_assignment(cand, instance)

        energy = float(cur_move) + effective_lambda * float(cur_conflicts)
        if best_energy is None or energy < best_energy:
            best_energy = energy

        if val.is_feasible:
            valid_reads += 1
            cost = move_cost(cand, instance)
            valid_cost_sum += cost
            if best_raw_cost is None or cost < best_raw_cost:
                best_raw_cost = cost
                best_assignment = cand

        total_card_violations += val.cardinality_or_wall_violations
        total_eligibility_violations += val.eligibility_violations
        total_conflict_violations += val.conflict_violations
        total_violations_sum += val.total_violations
        if min_total_violations is None or val.total_violations < min_total_violations:
            min_total_violations = val.total_violations

    runtime_s = time.perf_counter() - start_time
    reads_int = int(num_reads)
    return RunRecord(
        dataset_id=instance.dataset_id,
        n_trains=instance.n_trains,
        difficulty=instance.difficulty,
        seed=instance.seed,
        encoding="categorical",
        algorithm="CAT_SA",
        repeat=int(repeat),
        sampler_seed=int(seed),
        num_reads=reads_int,
        num_sweeps=int(num_sweeps),
        run_status="OK",
        error="",
        runtime_s=runtime_s,
        total_reads=reads_int,
        valid_reads=valid_reads,
        raw_feasibility_pct=100.0 * valid_reads / reads_int,
        best_raw_valid_cost=best_raw_cost,
        mean_raw_valid_cost=(valid_cost_sum / valid_reads if valid_reads else None),
        mean_cardinality_or_wall_violations_per_read=total_card_violations / reads_int,
        mean_eligibility_violations_per_read=total_eligibility_violations / reads_int,
        mean_conflict_violations_per_read=total_conflict_violations / reads_int,
        mean_total_violations_per_read=total_violations_sum / reads_int,
        normalization_scale=1.0,
        best_qubo_energy=best_energy,
        best_assignment=best_assignment,
        min_total_violations=min_total_violations,
        unique_solutions=len(unique_vectors),
        penalty_scale=float(penalty_scale),
        beta_mode="fixed",
        phase=phase,
        sampler_class="rail_qubo.solvers.cat_sa.solve_categorical_sa",
        metadata={
            "lambda_conflict": effective_lambda,
            "beta_min": float(beta_min),
            "beta_max": float(beta_max),
        },
    )
