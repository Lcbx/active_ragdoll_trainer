import os

import pytest

from physical_actors.tasks.standing import REWARD_WEIGHTS, StandingConfig, standing_terms


def test_standing_rewards_favor_supported_upright_pose():
    torch = pytest.importorskip("torch")
    zeros = torch.zeros((2, 3))
    terms = standing_terms(
        tilt=torch.tensor([0.0, 1.57]), height_error=torch.tensor([0.0, -0.8]),
        pose_error=torch.tensor([0.0, 1.0]), root_velocity=zeros, root_angular_velocity=zeros,
        support=torch.tensor([1.0, 0.0]), illegal_contacts=torch.tensor([0, 4]),
        foot_speed=zeros[:, :2], foot_contact=torch.tensor([[True, True], [False, False]]),
        action_change=zeros, torque_fraction=zeros, joint_velocity=zeros, range_fraction=zeros,
        failed=torch.tensor([False, True]),
    )
    rewards = sum(weight * terms[name] for name, weight in REWARD_WEIGHTS.items())
    assert rewards.tolist() == pytest.approx([3.5, -13.0])


def test_standing_timeout_and_failure_reset_only_finished_environments(monkeypatch, tmp_path):
    if "NUMBA_CACHE_DIR" not in os.environ:
        monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    if "QD_OFFLINE_CACHE_FILE_PATH" not in os.environ:
        monkeypatch.setenv("QD_OFFLINE_CACHE_FILE_PATH", str(tmp_path / "qd"))
    gs = pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    import torch

    from physical_actors.envs.standing import StandingEnv

    gs.init(backend=gs.cpu, seed=42, logging_level="warning")
    try:
        env = StandingEnv(StandingConfig(num_envs=3, episode_seconds=0.1))
        initial_obs = env.get_observations()
        assert initial_obs["actor"].shape == (3, 92)
        assert initial_obs["critic_extra"].shape == (3, 23)
        assert initial_obs["actor"][:, -2:].sum().item() == 0
        actions = torch.full_like(env.previous_action, 0.2)
        first_obs, _, first_done, _ = env.step(actions)
        first_snapshot = first_obs.clone()
        assert not first_done.any()
        # Both envs reach the limit, but the tipped torso makes env 1 a failure.
        qpos = env.robot.get_qpos()[1:2].clone()
        qpos[:, 3:7] = torch.tensor([[0., 0., 1., 0.]])
        env.robot.set_qpos(qpos, envs_idx=[1], zero_velocity=True)
        env.episode_length_buf[:2] = env.max_episode_length - 1
        new_obs, rewards, done, extras = env.step(actions)
        assert done.tolist() == [True, True, False]
        assert extras["time_outs"].tolist() == [True, False, False]
        assert env.episode_length_buf.tolist() == [0, 0, 2]
        assert rewards[0] > rewards[1] + 8
        assert torch.equal(env.previous_action[:2], torch.zeros_like(actions[:2]))
        assert torch.equal(env.previous_action[2], actions[2])
        assert torch.count_nonzero(env.robot.get_dofs_velocity()[:2]) == 0
        assert torch.allclose(env.robot.get_dofs_position(env.dofs)[:2], env.neutral.expand(2, -1))
        assert torch.count_nonzero(new_obs["actor"][:2, -2:]) == 0
        assert torch.equal(first_obs["actor"], first_snapshot["actor"])
        assert torch.equal(first_obs["critic_extra"], first_snapshot["critic_extra"])
        # The surviving environment has had time to land under gravity.
        for _ in range(2):
            new_obs, _, _, _ = env.step(torch.zeros_like(actions))
        assert new_obs["actor"][2, -2:].tolist() == [1.0, 1.0]
    finally:
        gs.destroy()
