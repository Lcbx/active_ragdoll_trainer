import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")

from physical_actors.actors.settling_residual import SettlingGate, corrected_actions
from physical_actors.eval.handoff_post_step import touchdown_boundary
from physical_actors.train.recovery_residual import training_kicks


@pytest.mark.parametrize(("touchdown_tick", "boundary"), [(4, 2), (5, 3), (6, 3)])
def test_touchdown_state_starts_on_a_control_boundary(touchdown_tick, boundary):
    dt = 1 / 120
    step = {"touchdown_s": touchdown_tick * dt, "load_start_s": (touchdown_tick + 3) * dt}
    assert touchdown_boundary(step, dt, decimation=2) == boundary


def test_correction_is_bounded_and_gated_by_speed_and_foot_contact():
    contract = {"obs_actor": [
        ["foot_contact", 2, "ground", "flag", 1.0],
        ["root_linear_velocity", 3, "root", "m/s", 2.0],
    ]}
    obs = {"actor": torch.tensor([[1., 1., 0.22, 0., 0.], [0., 0., 1., 0., 0.],
                                  [1., 0., 0.47, 0., 0.], [0., 1., 1., 0., 0.]])}
    gate = SettlingGate(contract)(obs)
    torch.testing.assert_close(gate, torch.tensor([0., 0., 0.5, 1.]))
    base = torch.tensor([[0.7, -0.1, 0.2]]).repeat(4, 1)
    actions = corrected_actions(base, torch.tensor([[2., -2.]]).repeat(4, 1), [0, 2], gate)
    torch.testing.assert_close(actions, torch.tensor([[0.7, -0.1, 0.2], [0.7, -0.1, 0.2],
                                                      [0.925, -0.1, -0.025], [1., -0.1, -0.25]]))


def test_training_kicks_reject_validation_timing():
    bank = {"panel": "motor_action_recovery_train_v1", "split": "train", "backend": "cpu",
            "cases": [{"family": "off_balance", "passive_steps": 16}]}
    with pytest.raises(ValueError, match="training timings"):
        training_kicks(bank)
