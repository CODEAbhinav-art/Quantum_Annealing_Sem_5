"""Typed dataclasses for the generalized railway platform allocation benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class Train:
    """Single train scheduling record within a synthetic or benchmark instance."""

    train_index: int
    train_id: str
    coaches: int
    is_long: bool
    eligible_platforms: tuple[int, ...]
    witness_platform: int
    dwell_min: int
    delay_min: int
    scheduled_arrival_min: int
    scheduled_departure_min: int
    actual_arrival_min: int
    actual_departure_min: int
    nominal_platform: int


@dataclass(frozen=True)
class Instance:
    """Complete platform-allocation instance with trains and half-open conflict edges."""

    dataset_id: str
    n_trains: int
    difficulty: str
    seed: int
    derived_seed: int
    n_platforms: int
    long_platform_count: int
    long_train_coach_threshold: int
    clearance_min: int
    target_utilization: float
    nominal_witness_probability: float
    trains: tuple[Train, ...]
    conflicts: tuple[tuple[int, int], ...]

    @property
    def witness_assignment(self) -> dict[int, int]:
        """Return the generator's hidden feasible witness mapping."""
        return {t.train_index: t.witness_platform for t in self.trains}

    def move_cost(self, assignment: Mapping[int, int]) -> int:
        """Count trains assigned away from their nominal platform."""
        return sum(
            1
            for t in self.trains
            if int(assignment[t.train_index]) != t.nominal_platform
        )

    def to_dataframe(self) -> Any:
        """Convert train records into a pandas DataFrame matching V10/V11 schema."""
        import pandas as pd

        rows = [
            {
                "train_index": t.train_index,
                "train_id": t.train_id,
                "coaches": t.coaches,
                "is_long": t.is_long,
                "eligible_platforms": list(t.eligible_platforms),
                "witness_platform": t.witness_platform,
                "dwell_min": t.dwell_min,
                "delay_min": t.delay_min,
                "scheduled_arrival_min": t.scheduled_arrival_min,
                "scheduled_departure_min": t.scheduled_departure_min,
                "actual_arrival_min": t.actual_arrival_min,
                "actual_departure_min": t.actual_departure_min,
                "nominal_platform": t.nominal_platform,
                "difficulty": self.difficulty,
                "seed": self.derived_seed,
                "target_utilization": self.target_utilization,
                "nominal_witness_probability": self.nominal_witness_probability,
            }
            for t in self.trains
        ]
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class ValidationResult:
    """Structured feasibility report with independent violation counts by constraint family."""

    cardinality_or_wall_violations: int
    conflict_violations: int
    eligibility_violations: int
    total_violations: int
    is_feasible: bool
    wall_transition_violations: int = 0
    is_decodable: bool = True
    decoded_assignment: Optional[dict[int, int]] = None
    messages: tuple[str, ...] = ()


@dataclass(frozen=True)
class AssignmentResult:
    """Result from a classical assignment solver (Greedy, Branch-and-Bound, MILP, or CP-SAT)."""

    method: str
    status: str
    assignment: Optional[dict[int, int]]
    move_cost: Optional[int]
    is_feasible: bool
    runtime_s: float
    nodes: Optional[int] = None
    branches: Optional[int] = None
    best_bound: Optional[float] = None
    mip_gap: Optional[float] = None
    restarts_attempted: Optional[int] = None
    validation: Optional[ValidationResult] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def objective(self) -> Optional[int]:
        """Alias for move_cost matching MILP/CP-SAT terminology."""
        return self.move_cost


@dataclass(frozen=True)
class QUBODiagnostics:
    """Pre-normalization QUBO size and coefficient dynamic-range diagnostics."""

    n_variables: int
    n_linear_terms: int
    n_quadratic_interactions: int
    interaction_density: float
    max_abs_coefficient: float
    min_abs_nonzero_coefficient: float
    coefficient_dynamic_range: Optional[float]
    offset: float


@dataclass(frozen=True)
class QUBOModel:
    """Encoded QUBO dictionary, variable maps, penalty parameters, and diagnostics."""

    encoding: str
    Q: dict[tuple[str, str], float]
    offset: float
    variables: tuple[str, ...]
    feasible_upper_bound: int
    lambda_conflict: float
    lambda_assign: Optional[float] = None
    lambda_wall: Optional[float] = None
    wall_to_conflict_ratio: Optional[float] = None
    max_conflict_degree: Optional[int] = None
    max_wall_rises_per_train: Optional[int] = None
    y: Optional[dict[tuple[int, int], str]] = None
    bits: Optional[dict[int, tuple[str, ...]]] = None
    choices: Optional[dict[int, tuple[int, ...]]] = None
    penalties: dict[str, float] = field(default_factory=dict)
    diagnostics: Optional[QUBODiagnostics] = None


@dataclass(frozen=True)
class RepairResult:
    """Result of sample-preference-guided deterministic greedy repair."""

    success: bool
    assignment: Optional[dict[int, int]]
    cost: Optional[int]
    changed_vs_top_preference: Optional[int]
    restarts_attempted: int


@dataclass(frozen=True)
class RunRecord:
    """Structured telemetry and constraint-violation summary for a single sampler run."""

    dataset_id: str
    n_trains: int
    difficulty: str
    seed: int
    encoding: str
    algorithm: str
    repeat: int
    sampler_seed: int
    num_reads: int
    num_sweeps: int
    run_status: str
    error: str
    runtime_s: float
    total_reads: int
    valid_reads: int
    raw_feasibility_pct: float
    best_raw_valid_cost: Optional[int]
    mean_cardinality_or_wall_violations_per_read: float
    mean_eligibility_violations_per_read: float
    mean_conflict_violations_per_read: float
    mean_total_violations_per_read: float
    normalization_scale: float
    mean_raw_valid_cost: Optional[float] = None
    best_qubo_energy: Optional[float] = None
    best_assignment: Optional[dict[int, int]] = None
    repair_success_reads: int = 0
    repair_success_pct: Optional[float] = None
    best_repaired_cost: Optional[int] = None
    mean_repaired_cost: Optional[float] = None
    min_total_violations: Optional[int] = None
    unique_solutions: int = 0
    penalty_scale: float = 1.0
    beta_mode: str = "auto"
    wall_to_conflict_ratio: Optional[float] = None
    s_rev: Optional[float] = None
    warm_start_cost: Optional[int] = None
    pct_equal_to_warm_start: Optional[float] = None
    pct_strictly_better_than_warm_start: Optional[float] = None
    phase: str = "MAIN"
    sampler_class: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def unique_bitstrings(self) -> int:
        """Alias for unique_solutions (unique bitstrings or categorical assignments)."""
        return self.unique_solutions

    @property
    def mean_card_or_wall_violations(self) -> float:
        """Alias for mean_cardinality_or_wall_violations_per_read."""
        return self.mean_cardinality_or_wall_violations_per_read

    @property
    def mean_conflict_violations(self) -> float:
        """Alias for mean_conflict_violations_per_read."""
        return self.mean_conflict_violations_per_read

    @property
    def mean_total_violations(self) -> float:
        """Alias for mean_total_violations_per_read."""
        return self.mean_total_violations_per_read
