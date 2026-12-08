from types import SimpleNamespace

import numpy as np
import torch

from physical_actors.eval import recovery_timing


def test_paired_replay_only_corrects_at_the_selected_control_boundary(monkeypatch):
    env = SimpleNamespace(cfg=SimpleNamespace(physics_dt=1 / 120), dt=1 / 60, feet=[0, 1],
                          nonfeet=[2], device="cpu", contract={})
    rows = [{} for _ in range(4)]
    shape = (4, 2)
    positions = np.zeros((*shape, 2))
    clearance = np.tile([0.03, 0.0], (len(rows), 1))
    load = np.tile([0.0, 0.5], (len(rows), 1))
    force = np.tile([0.0, 100.0, 0.0], (len(rows), 1))
    frames = [(positions.copy(), clearance, load, np.ones(4), np.zeros(4), force.copy(), np.zeros(4))]
    for tick in range(1, 15):
        if tick == 9:
            force[1, 2] = 100
        if tick == 10:
            force[1, 2] = 0
        if tick == 11:
            # First touchdown is between control boundaries and has no sustained own load yet.
            positions[:3, 0, 0] = 0.15
            force[:3, 0] = 100
        frames.append((positions.copy(), clearance, load, np.ones(4), np.zeros(4), force.copy(), np.zeros(4)))
    taken = []

    def fake_rollout(env, policy, rows, trials, *, seconds, observe_control, observe_trace):
        for step in range(7):
            failed = torch.tensor([False, False, step >= 6, False])
            observe_control(step, frames[: 2 * step + 1], None, None, failed)
            taken.append(policy(None))
        motion = list(map(np.stack, zip(*frames, strict=True)))
        observe_trace(motion[:5], *motion[5:])
        return [dict(outcome="timeout", crossed_training_failure_limit=False, load_bearing_steps=[]) for _ in rows], []

    monkeypatch.setattr(recovery_timing, "rollout", fake_rollout)
    monkeypatch.setattr(recovery_timing, "motor_indices", lambda contract: [0])
    knots = torch.full((len(rows), recovery_timing.KNOTS, 1), 0.25)

    def standing(_):
        return torch.zeros(len(rows), 2)

    scores = recovery_timing.replay(env, standing, rows, [], "touchdown", knots)
    assert [score["first_eligible_touchdown_control"] for score in scores] == [6, None, None, None]
    assert scores[0]["stage"] == "touchdown_without_load"
    assert scores[3]["stage"] == "swing_without_relocated_touchdown"
    assert torch.count_nonzero(torch.stack(taken[:6])) == 0
    torch.testing.assert_close(taken[6][:, 0], torch.tensor([0.25, 0.0, 0.0, 0.0]))
    assert torch.count_nonzero(taken[6][:, 1]) == 0

    taken.clear()
    recovery_timing.replay(env, standing, rows, [], "takeover", knots)
    torch.testing.assert_close(taken[0][:, 0], torch.full((len(rows),), 0.25))
    assert torch.count_nonzero(taken[0][:, 1]) == 0
