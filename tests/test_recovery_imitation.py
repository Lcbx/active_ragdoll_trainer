import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")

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
