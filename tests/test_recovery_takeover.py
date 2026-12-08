from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from physical_actors.train import recovery_takeover as takeover


def hold(foot=None):
    return dict(outcome="foot_only_recovery", crossed_training_failure_limit=False,
                load_bearing_steps=[dict(foot=foot)] if foot else [])


def test_takeover_labels_use_executed_history_and_leave_quiet_actions_alone(monkeypatch):
    cases = [dict(id=i, start=dict(family=family), takeover=dict(knots=[[0.4]] * takeover.KNOTS, score=score))
             for i, (family, score) in enumerate(
                 (("off_balance", hold("right")), ("action_pose", hold("left")), ("off_balance", hold())))]
    env = SimpleNamespace(contract={}, neutral=torch.zeros(1), dt=0.1)
    monkeypatch.setattr(takeover, "motor_indices", lambda _: [0])
    monkeypatch.setattr(takeover, "interpolated_corrections", lambda knots, dt: knots[:, :2].transpose(0, 1))

    def fake_rollout(env, policy, rows, trials, *, seconds):
        previous = torch.zeros(4, 2)
        for _ in range(3):
            obs = TensorDict(dict(actor=previous, recovery=torch.zeros(4, 1), limbs=torch.zeros(4, 1),
                                  critic_extra=torch.zeros(4, 1)), batch_size=[4])
            previous = policy(obs).clamp(-1, 1)
        return [case["takeover"]["score"] for case in cases] + [hold()], []

    def parent(obs):
        return 0.8 + obs["actor"] * 0.1

    monkeypatch.setattr(takeover, "rollout", fake_rollout)
    _, pools = takeover.demonstration(env, parent, parent, cases, [], 0.3)
    for obs, actions in pools[:3]:
        assert set(obs.keys()) == {"actor", "recovery", "limbs"}
        torch.testing.assert_close(obs["actor"], torch.tensor([[0., 0.], [1., 0.8]]))
        torch.testing.assert_close(actions, torch.tensor([[1., 0.8], [1., 0.88]]))
    torch.testing.assert_close(pools[3][1][:, 0], torch.full((3,), 0.9))
    torch.testing.assert_close(pools[4][1][:, 0], torch.tensor([0.8, 0.88, 0.888]))


def test_timing_report_cannot_add_a_start_outside_the_training_bank():
    start = dict(passive_steps=2, family="off_balance")
    bank = dict(split="train", panel=takeover.MOTOR_DEVELOPMENT_PANEL, cases=[start])
    case = dict(id=0, start=start.copy(), takeover=dict(score=hold()))
    report = dict(split="train", parent=dict(sha256="parent"), bank=dict(sha256="bank"), cases=[case],
                  search=dict(verify_backend="cpu", knots=takeover.KNOTS, prefix_s=takeover.PREFIX_S,
                              max_action_delta=takeover.MAX_ACTION_DELTA))
    assert takeover.training_examples(report, bank, "bank", "parent") == [case]
    start["family"] = case["start"]["family"] = "air_to_ground"
    assert takeover.training_examples(report, bank, "bank", "parent") == [case]
    case["start"]["passive_steps"] = 16
    with pytest.raises(ValueError, match="outside the training"):
        takeover.training_examples(report, bank, "bank", "parent")
