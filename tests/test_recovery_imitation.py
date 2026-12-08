import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")

from physical_actors.eval.handoff_post_step import load_boundary
from physical_actors.eval.handoff_witness import phase_targets
from physical_actors.train.recovery_imitation import handoff_contacts, target_actions


def test_handoff_contacts_preserve_averaged_forces_and_transient_body_contact():
    from types import SimpleNamespace

    env = SimpleNamespace(neutral=torch.zeros(1), num_envs=2, n_links=3, device="cpu",
                          feet=[1, 2], weight_n=100.0, cfg=SimpleNamespace(contact_threshold_n=5.0))
    rows = [dict(handoff_mean_ground_forces_n=[[1, 2, 3], [0, 0, 50], [0, 0, 0]],
                 handoff_body_contacts=[True, True, False]),
            dict(handoff_foot_load_bw=[0.6, 0.0])]
    forces, contacts = handoff_contacts(env, rows)
    torch.testing.assert_close(forces[0], torch.tensor(rows[0]["handoff_mean_ground_forces_n"], dtype=torch.float))
    assert contacts.tolist() == [[True, True, False], [False, True, False]]
    assert forces[1, 1, 2].item() == pytest.approx(60)
    with pytest.raises(ValueError, match="both mean ground forces"):
        handoff_contacts(env, [dict(handoff_mean_ground_forces_n=[[0, 0, 0]] * 3)])
    with pytest.raises(ValueError, match="invalid handoff"):
        handoff_contacts(env, [dict(handoff_mean_ground_forces_n=[[0, 0, 0]] * 3,
                                    handoff_body_contacts=[1, 0, 0])])


def test_frozen_recovery_summary_distinguishes_failure_and_stepping():
    from physical_actors.eval.frozen_recovery import summarize

    scores = [dict(outcome="foot_only_recovery", crossed_training_failure_limit=False, load_bearing_steps=[{}]),
              dict(outcome="foot_only_recovery", crossed_training_failure_limit=True, load_bearing_steps=[]),
              dict(outcome="settled_landing", crossed_training_failure_limit=True, load_bearing_steps=[])]
    summary = summarize(scores)
    assert (summary["holds"], summary["step_holds"], summary["crossed_failure"]) == (1, 1, 2)
    assert summary["outcomes"] == {"foot_only_recovery": 2, "settled_landing": 1}


def test_recovery_reset_restores_only_selected_full_contact_state(monkeypatch):
    from types import SimpleNamespace
    from physical_actors.envs import recovery

    robot = SimpleNamespace(set_qpos=lambda *args, **kwargs: None,
                            set_dofs_velocity=lambda *args, **kwargs: None)
    env = SimpleNamespace(robot=robot, reset_weights=torch.tensor([1.]),
                          reset_rng=torch.Generator().manual_seed(1), reset_poses=torch.zeros(1, 2),
                          reset_velocity=torch.zeros(1, 2), episode_length_buf=torch.ones(2),
                          hold_ticks=torch.ones(2), previous_action=torch.ones(2, 1),
                          reset_forces=torch.tensor([[[1., 2., 3.], [0., 0., 50.]]]),
                          reset_contacts=torch.tensor([[True, True]]))
    monkeypatch.setattr(recovery, "enable_motors", lambda *_: None)
    forces = torch.full((2, 2, 3), -1.)
    contacts = torch.zeros(2, 2, dtype=torch.bool)
    recovery.RecoveryEnv._reset_handoffs(env, torch.tensor([1]), forces, contacts)
    torch.testing.assert_close(forces[1], env.reset_forces[0])
    assert contacts.tolist() == [[False, False], [True, True]]
    assert (forces[0] == -1).all() and env.previous_action[:, 0].tolist() == [1, 0]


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
