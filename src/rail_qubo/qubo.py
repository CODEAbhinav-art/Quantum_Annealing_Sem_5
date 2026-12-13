"""One-hot and domain-wall QUBO builders, energy evaluation, and pre-normalization diagnostics."""

from __future__ import annotations

import itertools
import math
from typing import Mapping, Optional, Sequence

from .types import Instance, QUBODiagnostics, QUBOModel

Polynomial = dict[tuple[str, ...], float]
_COEFF_EPS = 1e-12


def poly_add(a: Mapping[tuple[str, ...], float], b: Mapping[tuple[str, ...], float], scale: float = 1.0) -> Polynomial:
    """Return a + scale * b over multilinear binary polynomials."""
    out = dict(a)
    for key, value in b.items():
        out[key] = out.get(key, 0.0) + float(scale) * float(value)
    return {k: v for k, v in out.items() if abs(v) > _COEFF_EPS}


def poly_mul(a: Mapping[tuple[str, ...], float], b: Mapping[tuple[str, ...], float]) -> Polynomial:
    """Multiply two binary polynomials using x^2 = x reduction, enforcing degree <= 2."""
    out: Polynomial = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            key = tuple(sorted(set(ka).union(kb)))
            if len(key) > 2:
                raise ValueError(f"Polynomial degree exceeded two: {key}")
            out[key] = out.get(key, 0.0) + float(va) * float(vb)
    return {k: v for k, v in out.items() if abs(v) > _COEFF_EPS}


def poly_accumulate(
    target: Polynomial,
    addition: Mapping[tuple[str, ...], float],
    scale: float = 1.0,
) -> Polynomial:
    """Accumulate scale * addition into target in-place."""
    for key, value in addition.items():
        updated = target.get(key, 0.0) + float(scale) * float(value)
        if abs(updated) <= _COEFF_EPS:
            target.pop(key, None)
        else:
            target[key] = updated
    return target


def pvar(name: str) -> Polynomial:
    """Single-variable polynomial."""
    return {(str(name),): 1.0}


def paffine(constant: float = 0.0, coefficients: Optional[Mapping[str, float]] = None) -> Polynomial:
    """Affine polynomial c_0 + sum_k c_k x_k."""
    out: Polynomial = {}
    if abs(constant) > _COEFF_EPS:
        out[()] = float(constant)
    for name, coef in (coefficients or {}).items():
        if abs(coef) > _COEFF_EPS:
            key = (str(name),)
            out[key] = out.get(key, 0.0) + float(coef)
    return {k: v for k, v in out.items() if abs(v) > _COEFF_EPS}


def poly_to_qubo(poly: Mapping[tuple[str, ...], float]) -> tuple[dict[tuple[str, str], float], float]:
    """Convert a degree <= 2 polynomial into upper-triangular Q dict and scalar offset."""
    offset = float(poly.get((), 0.0))
    Q: dict[tuple[str, str], float] = {}
    for key, value in poly.items():
        if not key:
            continue
        if len(key) > 2:
            raise ValueError(f"Non-QUBO term of degree {len(key)}: {key}")
        qkey = (key[0], key[0]) if len(key) == 1 else (key[0], key[1])
        Q[qkey] = Q.get(qkey, 0.0) + float(value)
    return {k: v for k, v in Q.items() if abs(v) > _COEFF_EPS}, offset


def add_qubo_term(Q: dict[tuple[str, str], float], a: str, b: str, value: float) -> None:
    """Accumulate a linear (a == b) or quadratic (a != b) QUBO coefficient in-place."""
    key = (a, b) if a <= b else (b, a)
    updated = Q.get(key, 0.0) + float(value)
    if abs(updated) < _COEFF_EPS:
        Q.pop(key, None)
    else:
        Q[key] = updated


def compute_qubo_diagnostics(
    Q: Mapping[tuple[str, str], float],
    variables: Sequence[str],
    offset: float,
) -> QUBODiagnostics:
    """Compute pre-normalization variable counts, interaction density, max-abs, and dynamic range."""
    nvar = len(variables)
    interactions = sum(1 for a, b in Q if a != b)
    linear = sum(1 for a, b in Q if a == b)
    coeffs = [abs(v) for v in Q.values() if abs(v) > _COEFF_EPS]
    possible = nvar * (nvar - 1) / 2
    max_abs = max(coeffs) if coeffs else 0.0
    min_abs = min(coeffs) if coeffs else 0.0
    dyn_range = (max_abs / min_abs) if coeffs and min_abs > 0.0 else None
    return QUBODiagnostics(
        n_variables=nvar,
        n_linear_terms=linear,
        n_quadratic_interactions=interactions,
        interaction_density=(interactions / possible) if possible else 0.0,
        max_abs_coefficient=max_abs,
        min_abs_nonzero_coefficient=min_abs,
        coefficient_dynamic_range=dyn_range,
        offset=float(offset),
    )


def normalize_qubo(
    Q: Mapping[tuple[str, str], float],
    offset: float,
) -> tuple[dict[tuple[str, str], float], float, float]:
    """Scale Q and offset by 1 / max_abs(|Q|) for sampler submission."""
    max_abs = max((abs(v) for v in Q.values()), default=1.0)
    scale = (1.0 / max_abs) if max_abs > 0.0 else 1.0
    return {k: float(v) * scale for k, v in Q.items()}, float(offset) * scale, scale


def build_one_hot_qubo(
    instance: Instance,
    feasible_upper_bound: int,
    *,
    assign_multiplier: float = 1.0,
    conflict_multiplier: float = 1.0,
) -> QUBOModel:
    """Build the eligibility-restricted one-hot QUBO model.

    Theoretical penalty baseline is lambda_C = U + 1 for both assignment and conflict
    terms, scaled optionally by empirical multipliers.
    """
    u = int(feasible_upper_bound)
    if u < 0:
        raise ValueError("feasible_upper_bound must be non-negative")
    base_lam = float(u + 1)
    lam_assign = base_lam * float(assign_multiplier)
    lam_conflict = base_lam * float(conflict_multiplier)
    if not (math.isfinite(lam_assign) and lam_assign > 0.0 and math.isfinite(lam_conflict) and lam_conflict > 0.0):
        raise ValueError("One-hot penalties must be positive finite numbers")

    Q: dict[tuple[str, str], float] = {}
    offset = 0.0
    y: dict[tuple[int, int], str] = {}
    variables: list[str] = []

    for train in instance.trains:
        i = train.train_index
        names: list[str] = []
        for p in train.eligible_platforms:
            name = f"oh_{i}_{p}"
            y[(i, p)] = name
            variables.append(name)
            names.append(name)
            if p != train.nominal_platform:
                add_qubo_term(Q, name, name, 1.0)
        # lambda_assign * (sum(x) - 1)^2 using x^2 = x
        offset += lam_assign
        for name in names:
            add_qubo_term(Q, name, name, -lam_assign)
        for a, b in itertools.combinations(names, 2):
            add_qubo_term(Q, a, b, 2.0 * lam_assign)

    for i, j in instance.conflicts:
        common = set(instance.trains[i].eligible_platforms).intersection(
            instance.trains[j].eligible_platforms
        )
        for p in common:
            add_qubo_term(Q, y[(i, p)], y[(j, p)], lam_conflict)

    vars_tuple = tuple(variables)
    diagnostics = compute_qubo_diagnostics(Q, vars_tuple, offset)
    return QUBOModel(
        encoding="one_hot",
        Q=Q,
        offset=offset,
        variables=vars_tuple,
        feasible_upper_bound=u,
        lambda_assign=lam_assign,
        lambda_conflict=lam_conflict,
        y=y,
        penalties={"assignment": lam_assign, "conflict": lam_conflict},
        diagnostics=diagnostics,
    )


def domain_wall_indicator_expr(ordinal: int, bit_names: Sequence[str], n_choices: int) -> Polynomial:
    """Return telescoping domain-wall indicator expression for a train's ordinal choice."""
    if n_choices < 2:
        raise ValueError("Each train must have at least two eligible platforms")
    if ordinal == 0:
        return paffine(1.0, {bit_names[0]: -1.0})
    if ordinal == n_choices - 1:
        return pvar(bit_names[-1])
    return paffine(0.0, {bit_names[ordinal - 1]: 1.0, bit_names[ordinal]: -1.0})


def build_domain_wall_qubo(
    instance: Instance,
    feasible_upper_bound: int,
    *,
    conflict_multiplier: float = 1.0,
    wall_multiplier: float = 1.0,
    wall_penalty_override: Optional[float] = None,
    wall_to_conflict_ratio: Optional[float] = None,
) -> QUBOModel:
    """Build the train-specific domain-wall QUBO model.

    Theoretical penalty baselines:
      lambda_C = U + 1
      lambda_W = (U + 1) * (R_max + 1) * Delta_max + U + 2
    Optionally scaled by ``conflict_multiplier`` and ``wall_multiplier``, or overridden
    explicitly via ``wall_penalty_override`` or ``wall_to_conflict_ratio`` (where
    ``lambda_W = wall_to_conflict_ratio * lambda_C * wall_multiplier``).
    """
    if wall_penalty_override is not None and wall_to_conflict_ratio is not None:
        raise ValueError("Specify at most one of wall_penalty_override and wall_to_conflict_ratio")
    n = instance.n_trains
    u = int(feasible_upper_bound)
    if u < 0:
        raise ValueError("feasible_upper_bound must be non-negative")

    base_conflict = float(u + 1)
    lam_conflict = base_conflict * float(conflict_multiplier)
    if not (math.isfinite(lam_conflict) and lam_conflict > 0.0):
        raise ValueError("Conflict penalty must be a positive finite number")

    degrees = [0] * n
    for i, j in instance.conflicts:
        degrees[i] += 1
        degrees[j] += 1
    max_degree = max(degrees) if degrees else 0

    poly_nonwall: Polynomial = {}
    bits: dict[int, tuple[str, ...]] = {}
    choices: dict[int, tuple[int, ...]] = {}
    indicators: dict[tuple[int, int], Polynomial] = {}
    variables: list[str] = []
    max_wall_rises = 0

    for train in instance.trains:
        i = train.train_index
        eligible = tuple(sorted(train.eligible_platforms))
        choices[i] = eligible
        n_choices = len(eligible)
        if n_choices < 2:
            raise ValueError(f"Train {i} has fewer than two eligible platforms")
        max_wall_rises = max(max_wall_rises, (n_choices - 1) // 2)
        bit_names = tuple(f"dw_{i}_d{k}" for k in range(n_choices - 1))
        bits[i] = bit_names
        variables.extend(bit_names)
        for ordinal, p in enumerate(eligible):
            expr = domain_wall_indicator_expr(ordinal, bit_names, n_choices)
            indicators[(i, p)] = expr
            if p != train.nominal_platform:
                poly_accumulate(poly_nonwall, expr, 1.0)

    for i, j in instance.conflicts:
        common = sorted(set(choices[i]).intersection(choices[j]))
        for p in common:
            poly_accumulate(
                poly_nonwall,
                poly_mul(indicators[(i, p)], indicators[(j, p)]),
                lam_conflict,
            )

    if wall_penalty_override is not None:
        lambda_wall = float(wall_penalty_override) * float(wall_multiplier)
        actual_ratio: Optional[float] = lambda_wall / lam_conflict
    elif wall_to_conflict_ratio is not None:
        lambda_wall = float(wall_to_conflict_ratio) * lam_conflict * float(wall_multiplier)
        actual_ratio = float(wall_to_conflict_ratio) * float(wall_multiplier)
    else:
        theoretical_wall = base_conflict * float(max_wall_rises + 1) * float(max_degree) + float(u) + 2.0
        lambda_wall = theoretical_wall * float(wall_multiplier)
        actual_ratio = None
    if not (math.isfinite(lambda_wall) and lambda_wall > 0.0):
        raise ValueError("Wall penalty must be a positive finite number")

    poly = dict(poly_nonwall)
    for i in range(n):
        d = bits[i]
        for k in range(len(d) - 1):
            # Forbidden 0 -> 1 transition: d[k + 1] * (1 - d[k])
            transition = poly_add(pvar(d[k + 1]), poly_mul(pvar(d[k + 1]), pvar(d[k])), -1.0)
            poly_accumulate(poly, transition, lambda_wall)

    Q, offset = poly_to_qubo(poly)
    vars_tuple = tuple(variables)
    diagnostics = compute_qubo_diagnostics(Q, vars_tuple, offset)
    return QUBOModel(
        encoding="domain_wall",
        Q=Q,
        offset=offset,
        variables=vars_tuple,
        feasible_upper_bound=u,
        lambda_conflict=lam_conflict,
        lambda_wall=lambda_wall,
        wall_to_conflict_ratio=actual_ratio,
        max_conflict_degree=max_degree,
        max_wall_rises_per_train=max_wall_rises,
        bits=bits,
        choices=choices,
        penalties={"conflict": lam_conflict, "domain_wall": lambda_wall},
        diagnostics=diagnostics,
    )


def evaluate_qubo(model: QUBOModel, sample: Mapping[str, int]) -> float:
    """Evaluate total QUBO energy offset + x^T Q x for a binary sample."""
    total = float(model.offset)
    for (a, b), coef in model.Q.items():
        total += float(coef) * int(sample.get(a, 0)) * int(sample.get(b, 0))
    return float(total)


def encode_assignment(
    assignment: Mapping[int, int],
    model: QUBOModel,
) -> dict[str, int]:
    """Encode a categorical train->platform mapping into binary QUBO variables."""
    sample = {v: 0 for v in model.variables}
    if model.encoding == "one_hot":
        if model.y is None:
            raise ValueError("One-hot model missing 'y'")
        for i, p in assignment.items():
            sample[model.y[(int(i), int(p))]] = 1
        return sample
    if model.encoding == "domain_wall":
        if model.bits is None or model.choices is None:
            raise ValueError("Domain-wall model missing 'bits' or 'choices'")
        for i, p in assignment.items():
            ordered = model.choices[int(i)]
            ordinal = ordered.index(int(p))
            for k, name in enumerate(model.bits[int(i)]):
                sample[name] = int(k < ordinal)
        return sample
    raise ValueError(f"Unsupported encoding: {model.encoding!r}")


def categorical_energy(
    assignment: Mapping[int, int],
    instance: Instance,
    lambda_conflict: float,
) -> float:
    """Compute move_cost(z) + lambda_conflict * conflict_count(z) for a categorical assignment."""
    conflicts = sum(
        1 for i, j in instance.conflicts if int(assignment[i]) == int(assignment[j])
    )
    return float(instance.move_cost(assignment) + float(lambda_conflict) * conflicts)
