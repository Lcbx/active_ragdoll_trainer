import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")

from physical_actors.eval.handoff_post_step import load_boundary
from physical_actors.eval.handoff_witness import phase_targets
from physical_actors.train.recovery_imitation import target_actions


def test_target_actions_reproduce_asymmetric_wide_targets_and_plateaus():
    def decode(actions):
        scale = torch.where(actions < 0, 0.1, 0.3)
        wide = torch.where(actions < 0, -0.5, 0.2)
        return (actions * scale).clamp(-0.08, 0.25) + (actions.abs() - 0.75).clamp_min(0) * wide

    original = torch.tensor([[-1.0, -0.88, -0.75, -0.2, 0.0, 0.25, 0.75, 0.9, 1.0]])
    targets = decode(original)
    recovered = target_actions(decode, targets)
    torch.testing.assert_close(recovered, original, atol=2e-6, rtol=0)

    bounded = lambda actions: (actions * 0.3).clamp(-0.10, 0.15)
    recovered = target_actions(bounded, bounded(original))
    torch.testing.assert_close(bounded(recovered), bounded(original), atol=2e-6, rtol=0)
    with pytest.raises(AssertionError):
        target_actions(bounded, torch.tensor([0.3]))


def test_phase_targets_use_each_source_tick_and_leave_expired_rows_unchanged():
    base = torch.tensor([[0.1, 0.2], [0.1, 0.2], [0.1, 0.2]])
    corrections = torch.tensor([[[0.1], [0.2], [0.3]], [[-0.1], [-0.2], [-0.3]]])
    bounds = torch.tensor([[-0.05, -1.0], [1.0, 1.0]])
    targets, active = phase_targets(base, corrections, torch.tensor([0, 1, 4]), bounds, [0])
    torch.testing.assert_close(targets, torch.tensor([[0.2, 0.2], [-0.05, 0.2], [0.1, 0.2]]))
    assert active.tolist() == [True, True, False]


@pytest.mark.parametrize(("first_load_tick", "expected_boundary"), [(10, 11), (11, 11), (12, 12)])
def test_post_step_switch_waits_for_the_full_load_window(first_load_tick, expected_boundary):
    dt = 1 / 120
    step = {"touchdown_s": 5 * dt, "load_start_s": first_load_tick * dt}
    assert load_boundary(step, dt, decimation=2) == expected_boundary
