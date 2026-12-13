"""Tests for independent validator interval semantics and structured violation counts."""

from __future__ import annotations

from rail_qubo import (
    Instance,
    Train,
    build_domain_wall_qubo,
    build_one_hot_qubo,
    encode_assignment,
    find_overlapping_pairs,
    intervals_overlap,
    validate_assignment,
    validate_qubo_sample,
)


def _pair_instance(a0: int, d0: int, a1: int, d1: int, clearance_min: int = 0) -> Instance:
    trains = (
        Train(
            train_index=0,
            train_id="T0",
            coaches=26,
            is_long=True,
            eligible_platforms=(0, 1, 2, 3),
            witness_platform=0,
            dwell_min=d0 - a0,
            delay_min=0,
            scheduled_arrival_min=a0,
            scheduled_departure_min=d0,
            actual_arrival_min=a0,
            actual_departure_min=d0,
            nominal_platform=0,
        ),
        Train(
            train_index=1,
            train_id="T1",
            coaches=18,
            is_long=False,
            eligible_platforms=(0, 1, 2, 3, 4, 5),
            witness_platform=4,
            dwell_min=d1 - a1,
            delay_min=0,
            scheduled_arrival_min=a1,
            scheduled_departure_min=d1,
            actual_arrival_min=a1,
            actual_departure_min=d1,
            nominal_platform=0,
        ),
    )
    return Instance(
        dataset_id="PAIR_TEST",
        n_trains=2,
        difficulty="test",
        seed=0,
        derived_seed=0,
        n_platforms=6,
        long_platform_count=4,
        long_train_coach_threshold=24,
        clearance_min=clearance_min,
        target_utilization=0.5,
        nominal_witness_probability=0.5,
        trains=trains,
        conflicts=tuple(find_overlapping_pairs(trains, clearance_min)),
    )


def test_touching_endpoints_are_non_conflicting() -> None:
    assert not intervals_overlap(0, 10, 10, 20, clearance_min=0)
    inst = _pair_instance(0, 10, 10, 20, clearance_min=0)
    assert inst.conflicts == ()

    res = validate_assignment({0: 0, 1: 0}, inst)
    assert res.is_feasible
    assert res.conflict_violations == 0
    assert res.total_violations == 0

    # Also verify with clearance_min=5: [0, 5+5) = [0, 10) and [10, 15+5) = [10, 20)
    inst_c5 = _pair_instance(0, 5, 10, 15, clearance_min=5)
    assert inst_c5.conflicts == ()
    assert validate_assignment({0: 0, 1: 0}, inst_c5).is_feasible


def test_overlapping_intervals_are_conflicting() -> None:
    assert intervals_overlap(0, 10, 9, 20, clearance_min=0)
    inst = _pair_instance(0, 10, 9, 20, clearance_min=0)
    assert inst.conflicts == ((0, 1),)

    res = validate_assignment({0: 0, 1: 0}, inst)
    assert not res.is_feasible
    assert res.conflict_violations == 1
    assert res.cardinality_or_wall_violations == 0
    assert res.eligibility_violations == 0
    assert res.total_violations == 1

    # Also verify with clearance_min=5: [0, 5+5) = [0, 10) and [9, 15+5) = [9, 20)
    inst_c5 = _pair_instance(0, 5, 9, 15, clearance_min=5)
    assert inst_c5.conflicts == ((0, 1),)
    res_c5 = validate_assignment({0: 0, 1: 0}, inst_c5)
    assert not res_c5.is_feasible
    assert res_c5.conflict_violations == 1


def test_validator_independent_overlap_check_ignores_stale_conflicts_field() -> None:
    """Even if Instance.conflicts were empty/stale, validator independently checks intervals."""
    base = _pair_instance(0, 10, 9, 20, clearance_min=0)
    stale_inst = Instance(
        dataset_id=base.dataset_id,
        n_trains=base.n_trains,
        difficulty=base.difficulty,
        seed=base.seed,
        derived_seed=base.derived_seed,
        n_platforms=base.n_platforms,
        long_platform_count=base.long_platform_count,
        long_train_coach_threshold=base.long_train_coach_threshold,
        clearance_min=base.clearance_min,
        target_utilization=base.target_utilization,
        nominal_witness_probability=base.nominal_witness_probability,
        trains=base.trains,
        conflicts=(),  # intentionally empty
    )
    res = validate_assignment({0: 0, 1: 0}, stale_inst)
    assert not res.is_feasible
    assert res.conflict_violations == 1


def test_validator_structured_violation_counts_and_qubo_samples() -> None:
    inst = _pair_instance(0, 10, 9, 20, clearance_min=0)

    # Missing train + ineligible platform for train 0
    bad_assign = validate_assignment({0: 5}, inst)
    assert not bad_assign.is_feasible
    assert bad_assign.cardinality_or_wall_violations == 1
    assert bad_assign.eligibility_violations == 1
    assert bad_assign.conflict_violations == 0
    assert bad_assign.total_violations == 2

    # One-hot simultaneous cardinality + conflict violations
    oh = build_one_hot_qubo(inst, feasible_upper_bound=1)
    oh_sample = encode_assignment({0: 0, 1: 0}, oh)
    oh_sample[oh.y[(0, 1)]] = 1  # train 0 now has {0, 1} active -> cardinality + conflict
    oh_val = validate_qubo_sample(oh_sample, inst, oh)
    assert not oh_val.is_feasible
    assert oh_val.cardinality_or_wall_violations == 1
    assert oh_val.conflict_violations == 1
    assert oh_val.eligibility_violations == 0
    assert oh_val.total_violations == 2

    # Domain-wall monotonicity violation (0 -> 1 rise)
    dw = build_domain_wall_qubo(inst, feasible_upper_bound=1)
    dw_sample = encode_assignment({0: 0, 1: 4}, dw)
    dw_sample[dw.bits[0][0]] = 0
    dw_sample[dw.bits[0][1]] = 1
    dw_val = validate_qubo_sample(dw_sample, inst, dw)
    assert not dw_val.is_feasible
    assert dw_val.cardinality_or_wall_violations == 1
    assert dw_val.wall_transition_violations == 1
    assert dw_val.total_violations >= 1
