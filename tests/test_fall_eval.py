from types import SimpleNamespace

import numpy as np
import pytest

from physical_actors.eval.fall import CONTROLLERS, _impact_sequence, _paired_state_errors, _phase, _pilot_gate
from physical_actors.tasks.fall import EVALUATION_SPLITS, PILOT_SPLITS, chest_descent_cost, peak_penalty_terms, reward_weights


def test_fall_phase_reports_pre_contact_velocity_and_complete_load_windows():
    loads = np.zeros((8, 3))
    loads[0, 0] = 50
    loads[1:3, 1] = [100, 50]
    loads[4:, 2] = 20
    velocity_before = np.zeros((8, 3))
    velocity_before[:, 2] = -np.arange(8)
    names = ["foot", "torso", "head"]
    phase = _phase(loads, velocity_before, names, [1, 2], 0.01,
                   calibrated=True, impact_metrics=[1, 2])
    assert phase["first_contact_s"] == pytest.approx({"foot": 0.01, "torso": 0.02, "head": 0.05})
    assert phase["downward_root_speed_before_first_nonfoot_mps"] == 1
    assert phase["peak_floor_load_n"] == dict(foot=50, torso=100, head=20)
    assert phase["first_contact_window_load_ns"] == dict(torso=1.5, head=None)
    uncalibrated = _phase(loads[:1], velocity_before[:1], names, [1, 2], 0.01,
                          calibrated=False, impact_metrics=[1, 2])
    assert uncalibrated["first_nonfoot_contact_s"] is None
    assert "integrated_floor_load_ns" not in uncalibrated


def test_handoff_pairing_errors_are_per_case_and_require_two_finite_states():
    torch = pytest.importorskip("torch")
    qpos = torch.tensor([[0.], [float("nan")], [3.], [1.], [1.], [3.], [-1.], [float("nan")], [3.]])
    velocity = qpos * 0.5
    finite = qpos.isfinite().all(dim=1)
    assert _paired_state_errors(qpos, velocity, finite, 3) == [(2, 1), (None, None), (0, 0)]


def test_impact_sequence_excludes_foot_hits_and_simultaneous_arm_load():
    names = ["foot", "upper_arm_l", "chest", "head"]
    loads = np.array([[2000, 40, 0, 0], [0, 1500, 1000, 1001]])
    before = np.array([[0, -2, -1], [1, 2, -3]])
    impact = _impact_sequence(loads, before, names, [1, 2, 3], 2, 0.01, True)
    assert impact["first_hard_nonfoot_s"] == impact["first_hard_chest_s"] == 0.02
    assert impact["first_hard_nonfoot_links"] == names[1:]
    assert impact["chest_link_velocity_before_first_hard_chest_mps"] == [1, 2, -3]
    assert impact["arm_floor_load_before_first_hard_chest_ns"] == pytest.approx(0.4)
    assert _impact_sequence(loads[:1], before[:1], names, [1, 2, 3], 2, 0.01, True)[
        "first_hard_chest_s"
    ] is None


def test_worst_normalized_peak_charges_only_increases_and_switches_dominant_link():
    torch = pytest.importorskip("torch")
    previous = torch.tensor([[3500., 1800.], [700., 4500.], [7000., 9000.]])
    peaks = torch.tensor([[3500., 3600.], [5600., 5400.], [7000., 9000.]])
    terms = peak_penalty_terms(peaks, previous, "worst_normalized")
    torch.testing.assert_close(terms["worst_normalized_peak"], torch.tensor([0., 0.3, 0.]))
    assert set(terms) == set(reward_weights("worst_normalized")) - {
        "failure", "head_load", "downward_speed", "head_clearance", "settling", "action_rate",
    }
    additive = peak_penalty_terms(peaks, previous, "additive")
    torch.testing.assert_close(additive["head_peak"], torch.zeros(3))
    torch.testing.assert_close(additive["chest_peak"], torch.tensor([0.2, 0.1, 0.]))


def test_chest_descent_ramps_with_height_and_stops_at_first_hard_chest_load():
    torch = pytest.importorskip("torch")
    height = torch.tensor([0.60, 0.425, 0.30, 0.20, 0.20, 0.20, 0.20])
    speed = torch.tensor([-2.5, -2.5, -2.5, -5.0, -0.5, 2.5, -2.5])
    peak = torch.tensor([0., 0., 999., 0., 0., 0., 1000.])
    torch.testing.assert_close(chest_descent_cost(height, speed, peak, 0.01),
                               torch.tensor([0., 0.02, 0.04, 0.1225, 0., 0., 0.]))


def test_fall_confirmation_reuses_held_out_poses_with_fresh_kicks():
    used = list(PILOT_SPLITS.values())
    for name in EVALUATION_SPLITS.keys() - PILOT_SPLITS.keys():
        frames, offset, strengths = EVALUATION_SPLITS[name]
        assert frames == PILOT_SPLITS["test"][0]
        for _, used_offset, used_strengths in used:
            assert offset != used_offset
            assert set(strengths).isdisjoint(used_strengths)
        used.append((frames, offset, strengths))


def test_screened_fall_bank_checks_hash_order_and_mechanical_limits(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    from physical_actors.envs.fall import screened_poses

    env = SimpleNamespace(contract={"joints": [{"name": "hinge"}], "mjcf_sha256": "rig"},
                          joint_qpos=[7], neutral=torch.zeros(1), low=torch.tensor([-1.0]),
                          high=torch.tensor([1.0]))
    path = tmp_path / "walking.npz"
    poses = np.array([[0, 0, 1, 1, 0, 0, 0, -2],
                      [0, 0, 1, 1, 0, 0, 0, 0.4]])

    def save(rig="rig", joint="hinge", eligible=(False, True)):
        np.savez(path, rig_sha256=rig, joint_names=[joint], reset_qpos=poses, reset_eligible=eligible)

    save()
    frames, state = screened_poses(path, env)
    assert frames == [1]
    torch.testing.assert_close(state, torch.tensor(poses[1:], dtype=state.dtype))
    for fields, error in (({"rig": "stale"}, "rig and joint order"), ({"joint": "other"}, "rig and joint order"),
                          ({"eligible": (True, False)}, "mechanical joint limits")):
        save(**fields)
        with pytest.raises(ValueError, match=error):
            screened_poses(path, env)


def test_fall_gate_distinguishes_protected_landings_from_recovery_and_requires_calibration():
    from copy import deepcopy

    frames = [set(split[0]) for split in PILOT_SPLITS.values()]
    assert sum(map(len, frames)) == len(set.union(*frames))
    protected = dict(outcome="ok", landed=True, settled=True, standing_recovery=False,
                     passive={"first_nonfoot_contact_s": None},
                     post_handoff={"peak_floor_load_n": {"head": 4000, "chest": 5000},
                                   "first_contact_s": {"head": 0.1},
                                   "first_contact_window_load_ns": {"head": 45}})
    recovered = dict(outcome="ok", landed=False, settled=True, standing_recovery=True)
    high_chest = deepcopy(protected)
    high_chest["post_handoff"]["peak_floor_load_n"]["chest"] = 9500
    incomplete = deepcopy(protected)
    incomplete["post_handoff"]["first_contact_window_load_ns"]["head"] = None

    def gate(trials, calibrated=True):
        rows = [dict(kick_direction="forward", kick_delta_v_mps=1.0,
                     controllers={mode: deepcopy(trial) for mode in CONTROLLERS}) for trial in trials]
        return _pilot_gate(rows, calibrated)["cells"][0]["controllers"]["policy"]

    assert gate([protected] * 4 + [high_chest] + [recovered])["passed"]
    assert not gate([protected] * 3 + [incomplete] + [recovered])["passed"]
    assert not gate([protected], calibrated=False)["passed"]
