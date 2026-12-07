import numpy as np
import pytest

from physical_actors.eval.handoff_actions import amp_test_cases, validation_cases
from physical_actors.tasks.recovery import (
    PHASE_TRAINING_PANEL, STEP_PHASES, TRAIN_TICKS, VALIDATION_TICKS, phase_training_cases,
)


def test_phase_samples_use_control_boundaries():
    pytest.importorskip("torch")
    from physical_actors.eval.handoff_phases import phase_ticks

    dt = 1 / 120
    active = 2
    event = dict(foot=0, touchdown_s=14 * dt, load_start_s=15 * dt)
    clearance = np.zeros((32, 2))
    clearance[4:15, 0] = 0.02
    loads = np.ones_like(clearance)
    loads[4:15, 0] = 0
    loads[15, 0] = 0.15
    contact = loads > 0
    selected = phase_ticks(event, clearance, loads, contact, first_active=active, dt=dt, decimation=2)
    assert selected == dict(swing=9, touchdown=15, load_transfer=23)
    loads[19, 0] = 0.15
    assert "load_transfer" not in phase_ticks(event, clearance, loads, contact,
                                             first_active=active, dt=dt, decimation=2)


def test_phase_bank_requires_all_verified_phases_of_known_training_steps():
    score = dict(outcome="foot_only_recovery", crossed_training_failure_limit=False)
    rows = [dict(source_id="train", phase=phase, verification=score) for phase in STEP_PHASES]
    bank = dict(panel=PHASE_TRAINING_PANEL, split="train", cases=rows)
    assert phase_training_cases(bank, [{"id": "train"}]) == {row["phase"]: [row] for row in rows}
    for bad in (bank | {"split": "test"}, bank | {"cases": rows[:-1]}, bank | {"cases": rows + rows[:1]},
                bank | {"cases": rows[:-1] + [rows[-1] | {"source_id": "unseen"}]},
                bank | {"cases": rows[:-1] + [rows[-1] | {"verification": score | {
                    "crossed_training_failure_limit": True}}]}):
        with pytest.raises(ValueError):
            phase_training_cases(bad, [{"id": "train"}])


def test_amp_validation_kicks_reserve_distinct_starts():
    kicks = validation_cases()
    assert len({tuple(row["kick_world_delta_v_mps"]) for row in kicks}) == len(kicks) == 24
    assert {row["passive_steps"] for row in kicks} == {VALIDATION_TICKS}
    assert VALIDATION_TICKS not in TRAIN_TICKS
    assert VALIDATION_TICKS not in {row["passive_steps"] for row in amp_test_cases()}
