"""Generalized V10/V11 synthetic railway instance generator and interval helpers."""

from __future__ import annotations

import heapq
from typing import Optional, Sequence

import numpy as np

from .types import Instance, Train

N_PLATFORMS = 6
LONG_PLATFORM_COUNT = 4
LONG_TRAIN_COACH_THRESHOLD = 24
CLEARANCE_MIN = 5
DIFFICULTIES: tuple[str, ...] = ("low", "medium", "high")

DIFFICULTY_CONFIG: dict[str, dict[str, float | int]] = {
    "low": {
        "dwell_min": 12,
        "dwell_max": 20,
        "delay_max_min": 3,
        "target_utilization": 0.55,
        "nominal_witness_probability": 0.80,
    },
    "medium": {
        "dwell_min": 15,
        "dwell_max": 25,
        "delay_max_min": 8,
        "target_utilization": 0.70,
        "nominal_witness_probability": 0.55,
    },
    "high": {
        "dwell_min": 18,
        "dwell_max": 30,
        "delay_max_min": 15,
        "target_utilization": 0.84,
        "nominal_witness_probability": 0.30,
    },
}


def derive_seed(n_trains: int, difficulty: str, base_seed: int) -> int:
    """Compute the deterministic V9.1/V10/V11 derived RNG seed s_d = s_0 + 1009*N + 100003*k."""
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unknown difficulty: {difficulty!r}. Expected one of {DIFFICULTIES}.")
    k = DIFFICULTIES.index(difficulty)
    return int(base_seed) + 1009 * int(n_trains) + 100003 * k


def make_dataset_id(n_trains: int, difficulty: str, seed: int) -> str:
    """Format canonical dataset identifier such as 'N64_LOW_S11'."""
    return f"N{int(n_trains)}_{difficulty.upper()}_S{int(seed)}"


def interval_conflicts(
    trains: Sequence[Train],
    clearance_min: int = CLEARANCE_MIN,
) -> list[tuple[int, int]]:
    """Return sorted conflict edges (i, j) with i < j for overlapping [a_i, d_i + c) intervals.

    Uses an O((N + E) log N) sweep line matching V11's half-open interval semantics:
    endpoints touching at a_j == d_i + clearance_min do not conflict.
    """
    starts = [int(t.actual_arrival_min) for t in trains]
    ends = [int(t.actual_departure_min) + int(clearance_min) for t in trains]
    order = sorted(range(len(trains)), key=lambda idx: (starts[idx], idx))
    expiry_heap: list[tuple[int, int]] = []
    active: set[int] = set()
    edges: list[tuple[int, int]] = []

    for i in order:
        start_i = starts[i]
        while expiry_heap and expiry_heap[0][0] <= start_i:
            _, expired_i = heapq.heappop(expiry_heap)
            active.discard(expired_i)
        for j in active:
            edges.append((i, j) if i < j else (j, i))
        active.add(i)
        heapq.heappush(expiry_heap, (ends[i], i))

    edges.sort()
    return edges


def max_interval_concurrency(
    trains: Sequence[Train],
    clearance_min: int = CLEARANCE_MIN,
    *,
    long_only: bool = False,
) -> int:
    """Compute peak simultaneous occupancy over half-open intervals [a_i, d_i + c)."""
    subset = [t for t in trains if t.is_long] if long_only else list(trains)
    events: list[tuple[int, int]] = []
    for t in subset:
        events.append((int(t.actual_arrival_min), 1))
        events.append((int(t.actual_departure_min) + int(clearance_min), -1))
    # End events (-1) sort before start events (+1) at identical timestamps.
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        if active > peak:
            peak = active
    return peak


def conflict_density(n_trains: int, conflicts: Sequence[tuple[int, int]]) -> float:
    """Return graph edge density |E| / (N*(N-1)/2)."""
    possible = n_trains * (n_trains - 1) / 2
    return len(conflicts) / possible if possible else 0.0


def _build_synthetic_instance(
    *,
    n_trains: int,
    difficulty: str,
    dataset_id: str,
    seed: int,
    derived_seed: int,
    dwell_min: int,
    dwell_max: int,
    delay_max_min: int,
    target_utilization: float,
    nominal_witness_probability: float,
    n_platforms: int,
    long_platform_count: int,
    long_train_coach_threshold: int,
    clearance_min: int,
) -> Instance:
    """Core witness-first synthetic generator parameterized by schedule distribution."""
    if n_trains < 1 or n_platforms < 2:
        raise ValueError("Need at least one train and two platforms")
    if not 1 <= long_platform_count < n_platforms:
        raise ValueError("Need 1 <= long_platform_count < n_platforms for disjoint short-only witness pool")
    if not 0.0 < float(target_utilization) <= 1.0:
        raise ValueError(f"target_utilization must be in (0, 1], got {target_utilization}")

    rng = np.random.default_rng(derived_seed)

    drafts: list[dict[str, object]] = []
    witness_loads = {p: 0 for p in range(n_platforms)}

    for i in range(n_trains):
        coaches = int(rng.integers(10, 31))
        is_long = coaches >= long_train_coach_threshold
        eligible = tuple(range(long_platform_count)) if is_long else tuple(range(n_platforms))
        witness_pool = (
            list(range(long_platform_count))
            if is_long
            else list(range(long_platform_count, n_platforms))
        )
        min_load = min(witness_loads[p] for p in witness_pool)
        balanced_candidates = [p for p in witness_pool if witness_loads[p] == min_load]
        witness_platform = int(rng.choice(balanced_candidates))
        witness_loads[witness_platform] += 1
        dwell = int(rng.integers(dwell_min, dwell_max + 1))
        delay = int(rng.integers(0, delay_max_min + 1))
        drafts.append(
            {
                "train_index": i,
                "train_id": f"T{i + 1:05d}",
                "coaches": coaches,
                "is_long": bool(is_long),
                "eligible_platforms": eligible,
                "witness_platform": witness_platform,
                "dwell_min": dwell,
                "delay_min": delay,
            }
        )

    platform_orders: dict[int, list[int]] = {p: [] for p in range(n_platforms)}
    for item in drafts:
        platform_orders[int(item["witness_platform"])].append(int(item["train_index"]))  # type: ignore[arg-type]
    for p in range(n_platforms):
        rng.shuffle(platform_orders[p])

    times: dict[int, dict[str, int]] = {}
    mean_dwell = (float(dwell_min) + float(dwell_max)) / 2.0
    target_u = float(target_utilization)
    mean_occupied = mean_dwell + int(clearance_min)
    mean_gap = mean_occupied * (1.0 - target_u) / target_u

    for order in platform_orders.values():
        cursor = 60  # Warm-up offset ensures scheduled arrival remains non-negative after delay.
        for i in order:
            gap = max(0, int(round(float(rng.exponential(mean_gap))))) if mean_gap > 0 else 0
            actual_arrival = cursor + gap
            item = drafts[i]
            d_min = int(item["dwell_min"])  # type: ignore[arg-type]
            del_min = int(item["delay_min"])  # type: ignore[arg-type]
            actual_departure = actual_arrival + d_min
            scheduled_arrival = actual_arrival - del_min
            times[i] = {
                "scheduled_arrival_min": scheduled_arrival,
                "scheduled_departure_min": scheduled_arrival + d_min,
                "actual_arrival_min": actual_arrival,
                "actual_departure_min": actual_departure,
            }
            cursor = actual_departure + int(clearance_min)

    nominal_prob = float(nominal_witness_probability)
    trains: list[Train] = []
    for item in drafts:
        idx = int(item["train_index"])  # type: ignore[arg-type]
        eligible = item["eligible_platforms"]  # type: ignore[assignment]
        witness = int(item["witness_platform"])  # type: ignore[arg-type]
        if rng.random() < nominal_prob:
            nominal = witness
        else:
            alternatives = [p for p in eligible if p != witness]
            nominal = int(rng.choice(alternatives)) if alternatives else witness
        t_times = times[idx]
        trains.append(
            Train(
                train_index=idx,
                train_id=str(item["train_id"]),
                coaches=int(item["coaches"]),  # type: ignore[arg-type]
                is_long=bool(item["is_long"]),
                eligible_platforms=eligible,  # type: ignore[arg-type]
                witness_platform=witness,
                dwell_min=int(item["dwell_min"]),  # type: ignore[arg-type]
                delay_min=int(item["delay_min"]),  # type: ignore[arg-type]
                scheduled_arrival_min=t_times["scheduled_arrival_min"],
                scheduled_departure_min=t_times["scheduled_departure_min"],
                actual_arrival_min=t_times["actual_arrival_min"],
                actual_departure_min=t_times["actual_departure_min"],
                nominal_platform=nominal,
            )
        )

    trains_tuple = tuple(trains)
    conflicts = tuple(interval_conflicts(trains_tuple, clearance_min=clearance_min))
    return Instance(
        dataset_id=dataset_id,
        n_trains=n_trains,
        difficulty=difficulty,
        seed=int(seed),
        derived_seed=derived_seed,
        n_platforms=n_platforms,
        long_platform_count=long_platform_count,
        long_train_coach_threshold=long_train_coach_threshold,
        clearance_min=int(clearance_min),
        target_utilization=target_u,
        nominal_witness_probability=nominal_prob,
        trains=trains_tuple,
        conflicts=conflicts,
    )


def generate_instance(
    n_trains: int,
    difficulty: str,
    seed: int,
    *,
    use_derived_seed: bool = True,
    target_utilization: Optional[float] = None,
    n_platforms: int = N_PLATFORMS,
    long_platform_count: int = LONG_PLATFORM_COUNT,
    long_train_coach_threshold: int = LONG_TRAIN_COACH_THRESHOLD,
    clearance_min: int = CLEARANCE_MIN,
) -> Instance:
    """Generate a guaranteed-feasible synthetic railway platform allocation instance.

    Exact port of the V10/V11 generalized generator:
    - 6 platforms by default; long trains (coaches >= 24) require {0, 1, 2, 3},
      short trains may use {0..5}.
    - Hidden witness schedules long trains across {0..3} and short trains across {4, 5}
      with non-overlapping half-open intervals [a_i, d_i + clearance_min).
    - When ``use_derived_seed=True`` (default), uses ``s_d = s_0 + 1009*N + 100003*k``.
    """
    if difficulty not in DIFFICULTY_CONFIG:
        raise ValueError(f"Unknown difficulty: {difficulty!r}")
    cfg = DIFFICULTY_CONFIG[difficulty]
    derived_seed = derive_seed(n_trains, difficulty, seed) if use_derived_seed else int(seed)
    return _build_synthetic_instance(
        n_trains=n_trains,
        difficulty=difficulty,
        dataset_id=make_dataset_id(n_trains, difficulty, seed),
        seed=seed,
        derived_seed=derived_seed,
        dwell_min=int(cfg["dwell_min"]),
        dwell_max=int(cfg["dwell_max"]),
        delay_max_min=int(cfg["delay_max_min"]),
        target_utilization=float(cfg["target_utilization"]) if target_utilization is None else float(target_utilization),
        nominal_witness_probability=float(cfg["nominal_witness_probability"]),
        n_platforms=n_platforms,
        long_platform_count=long_platform_count,
        long_train_coach_threshold=long_train_coach_threshold,
        clearance_min=clearance_min,
    )


def generate_congestion_instance(
    n_trains: int,
    target_utilization: float,
    seed: int,
    *,
    max_delay: int = 10,
    dwell_range: tuple[int, int] = (15, 25),
    nominal_agreement: float = 0.55,
    n_platforms: int = N_PLATFORMS,
    long_platform_count: int = LONG_PLATFORM_COUNT,
    long_train_coach_threshold: int = LONG_TRAIN_COACH_THRESHOLD,
    clearance_min: int = CLEARANCE_MIN,
) -> Instance:
    """Generate a fixed-N congestion-sweep instance at explicit target_utilization."""
    u_pct = int(round(float(target_utilization) * 100))
    derived_seed = int(seed) + 1009 * int(n_trains) + u_pct
    return _build_synthetic_instance(
        n_trains=n_trains,
        difficulty=f"util_{u_pct:02d}",
        dataset_id=f"N{int(n_trains)}_U{u_pct:02d}_S{int(seed)}",
        seed=seed,
        derived_seed=derived_seed,
        dwell_min=int(dwell_range[0]),
        dwell_max=int(dwell_range[1]),
        delay_max_min=int(max_delay),
        target_utilization=float(target_utilization),
        nominal_witness_probability=float(nominal_agreement),
        n_platforms=n_platforms,
        long_platform_count=long_platform_count,
        long_train_coach_threshold=long_train_coach_threshold,
        clearance_min=clearance_min,
    )


def permute_platform_labels(instance: Instance, permutation: Sequence[int]) -> Instance:
    """Relabel platform indices (permutation[old] = new) preserving categorical semantics."""
    if sorted(int(p) for p in permutation) != list(range(instance.n_platforms)):
        raise ValueError(f"Permutation must be a bijection on 0..{instance.n_platforms - 1}")
    relabeled = tuple(
        Train(
            train_index=t.train_index,
            train_id=t.train_id,
            coaches=t.coaches,
            is_long=t.is_long,
            eligible_platforms=tuple(sorted(int(permutation[p]) for p in t.eligible_platforms)),
            witness_platform=int(permutation[t.witness_platform]),
            dwell_min=t.dwell_min,
            delay_min=t.delay_min,
            scheduled_arrival_min=t.scheduled_arrival_min,
            scheduled_departure_min=t.scheduled_departure_min,
            actual_arrival_min=t.actual_arrival_min,
            actual_departure_min=t.actual_departure_min,
            nominal_platform=int(permutation[t.nominal_platform]),
        )
        for t in instance.trains
    )
    return Instance(
        dataset_id=instance.dataset_id,
        n_trains=instance.n_trains,
        difficulty=instance.difficulty,
        seed=instance.seed,
        derived_seed=instance.derived_seed,
        n_platforms=instance.n_platforms,
        long_platform_count=instance.long_platform_count,
        long_train_coach_threshold=instance.long_train_coach_threshold,
        clearance_min=instance.clearance_min,
        target_utilization=instance.target_utilization,
        nominal_witness_probability=instance.nominal_witness_probability,
        trains=relabeled,
        conflicts=instance.conflicts,
    )
