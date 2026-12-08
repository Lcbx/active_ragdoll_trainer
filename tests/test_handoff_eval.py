import numpy as np
import pytest

from physical_actors.eval.handoff import development_cases, frozen_state_error, load_bearing_steps, score_motion
from physical_actors.eval.handoff_actions import (
    VALIDATION_ACTION_OFFSETS, action_batches, action_cases, amp_test_cases, mirrored, training_kick_vectors,
    validation_cases,
)
from physical_actors.eval.tilted_falls import batches as tilted_fall_batches
from physical_actors.tasks.recovery import (
    STEP_TRAINING_PANEL, TRAIN_TICKS, VALIDATION_TICKS, step_training_cases, training_pools,
)


def test_handoff_step_requires_post_takeover_placement_and_sustained_load():
    positions = np.zeros((40, 2, 2))
    clearance = np.zeros((40, 2))
    loads = np.full((40, 2), 0.5)
    clearance[4:23, 0] = 0.025
    loads[4:23, 0] = 0
    loads[23:25, 0] = 0.05
    positions[23:, 0, 1] = -0.15
    contact = loads > 0

    def steps(first_active=12):
        return load_bearing_steps(positions, clearance, loads, contact, first_active, dt=0.01)

    assert steps() == [{"foot": 0, "touchdown_s": pytest.approx(0.12),
                        "load_start_s": pytest.approx(0.14), "travel_m": 0.15}]
    assert not steps(first_active=24)
    loads[30:, 0] = 0.05
    assert not steps()


@pytest.mark.parametrize("failure", ("passive_travel", "slide", "brief_support", "interrupted_support"))
def test_handoff_rejects_nonqualifying_step(failure):
    positions = np.zeros((45, 2, 2))
    clearance = np.zeros((45, 2))
    clearance[6:30, 0] = 0.025
    loads = np.full((45, 2), 0.5)
    loads[6:30, 0] = 0
    loads[30:34, 0] = 0.01
    positions[30:, 0, 0] = 0.15
    if failure == "passive_travel":
        positions[10:, 0, 0] = 0.15
    elif failure == "slide":
        positions[30:34, 0, 0] = 0
    elif failure == "brief_support":
        loads[12:30, 1] = 0
        loads[20, 1] = 0.5
    else:
        loads[15:30:5, 1] = 0
    assert not load_bearing_steps(positions, clearance, loads, loads > 0, first_active=12, dt=0.01)


def test_handoff_recovery_requires_final_support_and_separates_earlier_nonfoot_contact():
    n = 140
    positions = np.zeros((n, 2, 2))
    clearance = np.zeros((n, 2))
    loads_bw = np.full((n, 2), 0.5)
    tilt_up = np.ones(n)
    speed = np.zeros(n)
    energy = np.zeros(n)
    loads = np.zeros((n, 3))

    def score():
        return score_motion((positions, clearance, loads_bw, tilt_up, energy), loads, speed, 8, 0.01, [0, 1], [2])

    assert score()["outcome"] == "foot_only_recovery"
    assert score()["recovery_time_s"] == 1
    loads[10, 2] = 50
    assert score()["outcome"] == "recovered_after_nonfoot_contact"
    assert score()["recovery_time_s"] == pytest.approx(1.03)
    loads_bw[-1] = 0
    assert score()["outcome"] == "timeout"
    loads[-1, 2] = 50
    assert score()["outcome"] == "settled_landing"


def test_development_panel_includes_multiple_takeover_times_and_quiet_control():
    batches = list(development_cases())
    assert [{case["passive_steps"] for case in batch} for batch in batches] == [{2}, {8}, {16}]
    cases = [case for batch in batches for case in batch]
    assert {case["family"] for case in cases} == {"quiet", "off_balance", "action_pose", "air_to_ground"}
    assert sum(case["family"] == "quiet" for case in cases) == 1


def test_held_out_panel_mirrors_actions_and_batches_equal_takeover_times():
    cases = action_cases()
    batches = list(action_batches(cases))
    assert len(cases) == 24
    assert [{(row["drive_steps"], row["passive_steps"]) for row in batch} for batch in batches] == [
        {(24, 2)}, {(24, 8)}, {(40, 2)}, {(40, 8)},
    ]
    for batch in batches:
        assert {row["family"] for row in batch} == {"turn", "reach", "single_support_transition"}
        for right, left in zip(batch[::2], batch[1::2], strict=True):
            assert (right["side"], left["side"]) == ("right", "left")
            assert right["family"] == left["family"]
            assert left["target_offsets_rad"] == mirrored(right["target_offsets_rad"])
    assert mirrored({"chest_z": 0.4, "thigh_l_y": 0.3, "upper_arm_r_x": 0.2}) == {
        "chest_z": -0.4, "thigh_r_y": -0.3, "upper_arm_l_x": 0.2,
    }


def test_amp_confirmation_uses_independent_actions_and_takeover_times():
    cases = amp_test_cases()
    training = action_cases((28, 36))
    assert len(cases) == 24
    assert {row["passive_steps"] for row in cases}.isdisjoint((*TRAIN_TICKS, VALIDATION_TICKS))
    assert {row["drive_steps"] for row in cases}.isdisjoint(row["drive_steps"] for row in training)
    assert {tuple(sorted(row["target_offsets_rad"].items())) for row in cases}.isdisjoint(
        tuple(sorted(row["target_offsets_rad"].items())) for row in training
    )
    for batch in action_batches(cases):
        assert len(batch) == 6
        for right, left in zip(batch[::2], batch[1::2], strict=True):
            assert left["target_offsets_rad"] == mirrored(right["target_offsets_rad"])


def test_validation_action_poses_are_disjoint_from_training_and_confirmation():
    validation = action_cases((26, 38), passive_times=(6, 12), prototypes=VALIDATION_ACTION_OFFSETS)
    others = action_cases((28, 36)) + amp_test_cases()
    assert {row["drive_steps"] for row in validation}.isdisjoint(row["drive_steps"] for row in others)
    assert {tuple(sorted(row["target_offsets_rad"].items())) for row in validation}.isdisjoint(
        tuple(sorted(row["target_offsets_rad"].items())) for row in others)


def test_amp_touchdown_sweep_adds_training_headings_outside_validation():
    def headings(kicks):
        x, y, _ = np.asarray(list(kicks)).T
        return set(np.rint(np.degrees(np.arctan2(x, y))))

    sweep = list(training_kick_vectors(touchdown_sweep=True))
    assert [len(batch) for batch in sweep] == [6] * 4
    added = headings(kick for batch in sweep for kick in batch)
    assert len(added) == 6
    assert added.isdisjoint(headings(kick for batch in training_kick_vectors() for kick in batch))
    assert added.isdisjoint(row["kick_heading_deg"] for row in validation_cases())


@pytest.mark.parametrize("difficulty", ("moderate", "hard"))
def test_tilted_fall_panels_use_separate_start_conditions(difficulty):
    train, val = ([row for batch in tilted_fall_batches(split, difficulty) for row in batch]
                  for split in ("train", "val"))
    assert len(train) == len(val) == 24
    for key in ("initial_tilt_deg", "fall_heading_deg", "passive_steps", "lift_m"):
        assert {row[key] for row in train}.isdisjoint(row[key] for row in val)
    for row in train + val:
        assert row["family"] == "air_to_ground"
        assert np.linalg.norm(row["initial_angular_velocity_rad_s"]) > 0
        assert np.linalg.norm(row["kick_world_delta_v_mps"]) > 0


def test_moving_fall_screen_records_rejected_sources(monkeypatch):
    from physical_actors.eval import tilted_falls

    states = [dict(family=f"action-{i}", handoff_qpos=[i], handoff_dof_velocity=[i]) for i in range(4)]
    batch = [{}, {}]

    def record(_, rows):
        if rows[0]["source_action_index"] == 0:
            raise ValueError("screened start 0 has a collision on the active backend")
        if rows[0]["source_action_index"] == 1:
            raise RuntimeError("invalid handoff after 14 passive ticks at row 0")

    monkeypatch.setattr(tilted_falls, "_record_handoffs", record)
    tilted_falls.record_moving_batch(None, batch, states, 0)
    assert batch[0]["source_action_index"] == 2
    assert batch[0]["rejected_source_action_indices"] == [0, 1]
    assert batch[1]["rejected_source_action_indices"] == []

    monkeypatch.setattr(tilted_falls, "_record_handoffs", lambda *_: (_ for _ in ()).throw(RuntimeError("solver fault")))
    with pytest.raises(RuntimeError, match="solver fault"):
        tilted_falls.record_moving_batch(None, [{}], states, 0)


def test_moving_validation_rejects_training_action_sources(monkeypatch):
    from physical_actors.eval import tilted_falls

    with pytest.raises(ValueError, match="separate validation action panel"):
        tilted_falls.freeze("val", "cpu", moving=True)
    monkeypatch.setattr(tilted_falls, "snapshot", lambda _: (dict(panel="amp_action_validation_44", split="train"), {}))
    with pytest.raises(ValueError, match="separate motor-driven action validation panel"):
        tilted_falls.freeze("val", "cpu", moving=True, action_panel_path="source.json")


@pytest.mark.parametrize("actual", (None, [np.nan, 0.5], [0.0], [0.001, 0.5]))
def test_action_replay_rejects_a_missing_or_changed_takeover_state(actual):
    with pytest.raises(RuntimeError, match="takeover state"):
        frozen_state_error([0.0, 0.5], actual, 1e-5)
    assert frozen_state_error([0.0, 0.5], [1e-6, 0.5], 1e-5) == pytest.approx(1e-6)


def test_recovery_training_excludes_validation_timing_and_airborne_family():
    cases = [row | {"handoff_loaded_feet": 2} for batch in development_cases() for row in batch]
    for row in cases:
        if row["passive_steps"] == 8 and row["frame"] == 20 and row["kick_direction"] in ("left", "forward"):
            row["handoff_loaded_feet"] = 1
    pools = training_pools(cases)
    assert {name: len(rows) for name, rows in pools.items()} == {
        "quiet": 1, "kick": 16, "action_pose": 14, "single_support": 2,
    }
    assert all(row["passive_steps"] != VALIDATION_TICKS and row["family"] != "air_to_ground"
               for rows in pools.values() for row in rows)


def test_disturbed_training_requires_falls_and_excludes_quiet():
    cases = [row | {"handoff_loaded_feet": 2} for batch in development_cases() for row in batch]
    for row in cases:
        if row["family"] == "action_pose" and row["passive_steps"] == 8 and row["frame"] == 20:
            row["handoff_loaded_feet"] = 1
    pools = training_pools(cases, disturbed_only=True)
    assert set(pools) == {"kick", "action_pose", "single_support", "fall"}
    assert all(row["passive_steps"] in TRAIN_TICKS for rows in pools.values() for row in rows)
    with pytest.raises(ValueError, match="every recovery reset pool"):
        training_pools([row for row in cases if row["family"] != "air_to_ground"], disturbed_only=True)


def test_recovery_step_bank_requires_training_only_verified_saves():
    row = dict(id="step-2", passive_steps=2, family="action_pose", parent={"outcome": "timeout"},
               correction={"outcome": "foot_only_recovery", "load_bearing_steps": [{"foot": "foot_l"}]})
    report = dict(panel=STEP_TRAINING_PANEL, split="train", cases=[row])
    assert step_training_cases(report) == [row]
    invalid_rows = ([row, row], [row | dict(passive_steps=VALIDATION_TICKS)],
                    [row | dict(parent={"outcome": "foot_only_recovery"})],
                    [row | dict(correction=row["correction"] | dict(load_bearing_steps=[]))])
    for rows in invalid_rows:
        with pytest.raises(ValueError, match="distinct verified saves"):
            step_training_cases(report | dict(cases=rows))
    with pytest.raises(ValueError, match="training-only"):
        step_training_cases(report | dict(split="test"))
