from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from physical_actors.train import recovery_relabel as relabel


def test_branch_selection_uses_failed_rollouts_and_eligible_boundaries():
    failed = dict(outcome="timeout", crossed_training_failure_limit=False)
    held = dict(outcome="foot_only_recovery", crossed_training_failure_limit=False)
    assert relabel.branch_points(held, [1, 2, 3], 3, None, 0.05) == []
    assert relabel.branch_points(failed, [1], None, None, 0.05) == []
    assert relabel.branch_points(failed, [1, 2, 3, 4], 3, 4, 0.05) == [
        ("before_transfer", 1), ("touchdown", 4),
    ]
    assert relabel.branch_points(failed, [1, 2], None, 3, 0.025) == [("before_transfer", 2)]


def test_relabel_preserves_learner_prefix_and_records_executed_actions(monkeypatch):
    class Progress:
        def __init__(self, _dt, _feet, _nonfeet, count):
            self.swung = self.landed = self.nonfoot_seen = np.zeros(count, dtype=bool)

        def update(self, _frames):
            return self.landed

    previous = torch.zeros(1, 2)
    env = SimpleNamespace(dt=0.1, cfg=SimpleNamespace(physics_dt=0.1), feet=[0], nonfeet=[1],
                          device="cpu", num_envs=1, contract={}, previous_action=previous, weight_n=10,
                          robot=SimpleNamespace(get_qpos=lambda: previous + 1,
                                                get_dofs_velocity=lambda: previous + 2))
    monkeypatch.setattr(relabel, "StepProgress", Progress)
    monkeypatch.setattr(relabel, "motor_indices", lambda _: [0])
    monkeypatch.setattr(relabel, "interpolated_corrections", lambda knots, _: knots.transpose(0, 1))

    def run(_env, policy, _rows, _trials, *, observe_control, observe_trace, seconds):
        previous.zero_()
        for step in range(5):
            observe_control(step, [], torch.zeros(1, 2, 3), torch.zeros(1, 2, dtype=torch.bool),
                            torch.zeros(1, dtype=torch.bool))
            obs = TensorDict(dict(actor=previous, recovery=torch.zeros(1, 1), limbs=torch.zeros(1, 1)),
                             batch_size=[1])
            previous.copy_(policy(obs))
        zeros = np.zeros((5, 1))
        observe_trace([zeros] * 5, np.zeros((5, 1, 2)), zeros)
        return [dict(outcome="timeout", crossed_training_failure_limit=False, load_bearing_steps=[])], []

    monkeypatch.setattr(relabel, "rollout", run)
    baseline, corrected, examples = {}, {}, []
    rows = [dict(index=0, branch_control=2)]
    actor = lambda obs: 0.8 + 0.1 * obs["actor"]
    relabel.replay(env, actor, rows, [], seconds=0.5, capture=baseline)
    relabel.replay(env, actor, rows, [], seconds=0.5, capture=corrected, examples=examples,
                   knots=torch.tensor([[[0.4], [0.2]]]))
    relabel.verify_prefix(rows, baseline, corrected)
    assert len(examples) == 2
    torch.testing.assert_close(examples[0][0]["actor"], torch.tensor([[0.88, 0.88]]))
    torch.testing.assert_close(examples[0][1], torch.tensor([[1., 0.888]]))
    torch.testing.assert_close(examples[1][0]["actor"], examples[0][1])
    with pytest.raises(AssertionError):
        relabel.verify_prefix([dict(index=0, branch_control=3)], baseline, corrected)
