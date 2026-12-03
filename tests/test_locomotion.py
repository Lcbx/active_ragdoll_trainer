from copy import deepcopy
import sys

import pytest

from physical_actors.eval import locomotion
from physical_actors.eval.locomotion import LOCOMOTION_COLUMNS, score
from physical_actors.eval.standing import check_contract
from physical_actors.tasks.locomotion import (
    STANDING_COMMAND_OBSERVATION, VELOCITY_COMMAND_OBSERVATION, command_contract, heading_velocity, locomotion_terms,
)
from physical_actors.train.standing import ACTOR_CONTRACT_FIELDS, _resume_contract_hashes, _warm_start_command_columns


def test_heading_velocity_uses_actor_right_then_forward():
    torch = pytest.importorskip("torch")
    forward = torch.tensor([[0.0, 0.5, 0.866], [-1.0, 0.0, 0.0]])
    velocity = torch.tensor([[0.1, 0.3, 2.0], [-0.3, 0.1, -2.0]])
    expected = torch.tensor([[0.1, 0.3], [0.1, 0.3]])
    torch.testing.assert_close(heading_velocity(velocity, forward), expected)


def test_locomotion_scores_command_window_and_ignores_post_failure_contacts():
    np = pytest.importorskip("numpy")
    trace = np.zeros((6, 2, len(LOCOMOTION_COLUMNS)))
    forward = LOCOMOTION_COLUMNS.index("pelvis_forward_mps")
    left = LOCOMOTION_COLUMNS.index("left_foot_contact")
    right = LOCOMOTION_COLUMNS.index("right_foot_contact")
    trace[1:4, 0, forward] = 0.3
    trace[1, 0, left] = 1
    trace[2, 0, right] = 1
    trace[2:, 1] = np.nan
    rows = [{"outcome": "survived", "supported_recovery": True},
            {"outcome": "fell", "supported_recovery": False}]
    result = score(trace, rows, first=1, stop=4, speed=0.3)
    assert result["move_sample_fraction"] == pytest.approx(4 / 6)
    assert result["tracking_rmse_mps"] == pytest.approx(0.15)
    assert result["survived"] == result["settled_after_stop"] == 1
    assert result["episodes_with_both_feet_touching_down"] == 1
    assert rows[0]["touchdown_counts"] == [1, 1]
    assert rows[1]["touchdown_counts"] == [0, 0]
    assert not result["pilot_thresholds_met"]


def test_standing_warm_start_accepts_only_the_command_label_change():
    standing = dict.fromkeys(ACTOR_CONTRACT_FIELDS)
    prefix = [["velocity", 9, "root", "m/s", 2.0]]
    standing["obs_actor"] = [*prefix, STANDING_COMMAND_OBSERVATION]
    moving = {**standing, "obs_actor": [*prefix, VELOCITY_COMMAND_OBSERVATION], "locomotion": {}}
    assert _warm_start_command_columns(standing, standing) is None
    assert _warm_start_command_columns(standing, moving) == slice(9, 12)
    with pytest.raises(ValueError, match="actor contract differs"):
        _warm_start_command_columns(standing, {**moving, "joints": ["other"]})
    with pytest.raises(ValueError, match="actor contract differs"):
        _warm_start_command_columns(standing, {**moving, "obs_actor": moving["obs_actor"][::-1]})


def test_touchdown_reward_version_allows_replay_but_changes_resume_hash():
    current = {"task": {"num_envs": 2, "episode_seconds": 10.0}, "locomotion": command_contract(1 / 60, 600)}
    legacy = deepcopy(current)
    legacy["locomotion"]["version"] = 1
    check_contract(current, legacy)
    assert _resume_contract_hashes(current, add_settling_reward=False).isdisjoint(
        _resume_contract_hashes(legacy, add_settling_reward=False)
    )
    legacy["locomotion"]["air_time_max_reward"] = 0.3
    with pytest.raises(ValueError, match="environment differs"):
        check_contract(current, legacy)


def test_touchdown_bonus_caps_sum_of_contact_events():
    torch = pytest.importorskip("torch")
    terms = {"pose": torch.ones(4), "still": torch.ones(4)}
    command = torch.tensor([[0.0, 0.3, 0.0]] * 3 + [[0.0, 0.0, 0.0]])
    updated = locomotion_terms(
        terms, command=command, velocity=command[:, :2], yaw_rate=command[:, 2],
        tilt=torch.zeros(4), pose_error=torch.zeros(4), feet=torch.ones(4, 2, dtype=torch.bool),
        air_time=torch.tensor([[0.4, 0.4], [0.35, 0.0], [0.35, 0.2], [0.4, 0.4]]), dt=1 / 60,
    )
    torch.testing.assert_close(terms["air_time"], torch.tensor([0.15, 0.10, 0.05, 0.0]))
    torch.testing.assert_close(updated, torch.zeros(4, 2))


def test_locomotion_gate_requires_forward_motion_and_command_input():
    np = pytest.importorskip("numpy")
    trace = np.zeros((5, 1, len(LOCOMOTION_COLUMNS)))
    rows = [{"outcome": "survived", "supported_recovery": True}]
    stationary = score(trace, rows, first=1, stop=4, speed=0.15)
    assert stationary["tracking_rmse_mps"] < 0.2
    assert not stationary["pilot_thresholds_met"]
    trace[1:4, 0, LOCOMOTION_COLUMNS.index("pelvis_forward_mps")] = 0.15
    assert score(trace, rows, first=1, stop=4, speed=0.15)["pilot_thresholds_met"]
    assert not score(trace, rows, first=1, stop=4, speed=0.15,
                     actor_receives_command=False)["pilot_thresholds_met"]


def test_cli_rejects_a_shared_report_and_trace_path(tmp_path, monkeypatch, capsys):
    output = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["locomotion", "model.pt", "--output", str(output),
                                     "--trace-output", str(tmp_path / ".." / tmp_path.name / output.name)])
    monkeypatch.setattr(locomotion, "evaluate", lambda *args, **kwargs: pytest.fail("unexpected replay"))
    with pytest.raises(SystemExit) as exc:
        locomotion.main()
    assert exc.value.code == 2
    assert "must be different files" in capsys.readouterr().err
