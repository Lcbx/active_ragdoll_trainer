import math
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


@pytest.fixture
def genesis_cpu(monkeypatch, tmp_path):
    if "NUMBA_CACHE_DIR" not in os.environ:
        monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    if "QD_OFFLINE_CACHE_FILE_PATH" not in os.environ:
        monkeypatch.setenv("QD_OFFLINE_CACHE_FILE_PATH", str(tmp_path / "qd"))
    gs = pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    gs.init(backend=gs.cpu, seed=42, logging_level="warning")
    try:
        yield
    finally:
        gs.destroy()


def test_perturbed_reset_clearance_and_domain_isolation(genesis_cpu, monkeypatch):
    import torch

    from physical_actors.envs.standing import StandingEnv
    from physical_actors.tasks.standing import START_STAGES

    cfg = StandingConfig(num_envs=8, episode_seconds=20, perturbed_starts=True,
                         domain_randomization=True, observation_noise=True)
    env = StandingEnv(cfg)
    ids = torch.tensor([1, 3, 7], device=env.device)
    other = torch.tensor([0, 2, 4, 5, 6], device=env.device)
    assert env.contract["contract_version"] == 2
    assert env.get_observations()["actor"].shape == (8, 92)
    assert env.get_observations()["critic_extra"].shape == (8, 29)
    env.domain[:, -1] = torch.arange(env.num_envs, device=env.device) % 2
    control = env.robot.control_dofs_position
    commands = []

    def record_targets(target, dofs, envs_idx=None):
        if envs_idx is None:
            commands.append(target.clone())
        control(target, dofs, envs_idx=envs_idx)

    monkeypatch.setattr(env.robot, "control_dofs_position", record_targets)
    actions = torch.full_like(env.previous_action, 0.5)
    env.step(actions)
    env.step(-actions)
    delayed = env.domain[:, -1:] == 1
    torch.testing.assert_close(commands[0], env._position_targets(torch.where(delayed, 0., actions)))
    torch.testing.assert_close(commands[1], env._position_targets(torch.where(delayed, actions, -actions)))
    before_qpos = env.robot.get_qpos().clone()
    before_vel = env.robot.get_dofs_velocity().clone()
    before_domain = env.domain.clone()
    before_gain = env.robot.get_dofs_kp(env.dofs).clone()
    for stage, (offset, tilt_deg) in enumerate(START_STAGES):
        env.start_stage = stage
        env._reset(ids, yaw=torch.tensor([0.0, 1.0, -2.0], device=env.device))
        qpos = env.robot.get_qpos()
        q = qpos[ids][:, env.joint_qpos]
        tilt = (1 - 2 * qpos[ids, 4:6].square().sum(dim=1)).clamp(-1, 1).acos().rad2deg()
        assert torch.all(tilt <= tilt_deg + 1e-3)
        assert torch.all((q - env.neutral).abs() <= offset + 1e-6)
        assert torch.all((q > env.low) & (q < env.high))
        assert torch.all(env.robot.get_AABB(allow_fast_approx=True)[ids, 0, 2] >= cfg.reset_clearance_m - 1e-5)
        vel = env.robot.get_dofs_velocity()
        assert torch.all(vel[ids][:, env.root_dofs].reshape(-1, 2, 3).norm(dim=2) <= 0.300001)
        assert torch.count_nonzero(vel[ids][:, env.dofs]) == 0
        assert torch.count_nonzero(env.previous_action[ids]) == 0
        assert torch.equal(qpos[other], before_qpos[other])
        assert torch.equal(vel[other], before_vel[other])
        assert torch.equal(env.domain[other], before_domain[other])
        assert torch.equal(env.robot.get_dofs_kp(env.dofs)[other], before_gain[other])
        torch.testing.assert_close(env.robot.get_mass(), env.mass_kg * env.domain[:, 1])
        torch.testing.assert_close(env.robot.get_dofs_kp(env.dofs), env.domain[:, 2:3] * env.kp)
        torch.testing.assert_close(env.robot.get_dofs_kv(env.dofs), env.domain[:, 3:4] * env.kd)
        lower, upper = env.robot.get_dofs_force_range(env.dofs)
        torch.testing.assert_close(upper, env.domain[:, 4:5] * env.caps)
        torch.testing.assert_close(lower, -upper)
        env.robot.detect_collision()
        assert not env.robot.get_contacts(is_padded=True)["valid_mask"][ids].any()


@pytest.mark.parametrize("directional", [False, True])
def test_standing_timeout_and_failure_reset_only_finished_environments(genesis_cpu, directional):
    import torch

    from physical_actors.envs.standing import StandingEnv

    env = StandingEnv(StandingConfig(num_envs=3, episode_seconds=0.1,
                                     directional_action_scale=directional))
    joint_names = [joint["name"] for joint in env.contract["joints"]]
    knee = joint_names.index("shin_l_x")
    elbow = joint_names.index("lower_arm_l_x")
    targets = env._position_targets(torch.tensor([[-1.], [0.], [1.]]).expand(3, env.num_actions))
    assert torch.equal(targets[1], env.neutral)
    assert targets[:, knee].tolist() == pytest.approx([-0.4 if directional else -0.045, 0, 0.045])
    assert targets[:, elbow].tolist() == pytest.approx([-0.05, 0, 0.4 if directional else 0.05])
    assert (targets >= env.low + env.cfg.action_margin_rad).all()
    assert (targets <= env.high - env.cfg.action_margin_rad).all()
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
    new_obs, rewards, done, extras = env.step(actions, collect_metrics=True)
    assert done.tolist() == [True, True, False]
    assert extras["time_outs"].tolist() == [True, False, False]
    assert env.episode_length_buf.tolist() == [0, 0, 2]
    assert rewards[0] > rewards[1] + 8
    assert torch.equal(env.previous_action[:2], torch.zeros_like(actions[:2]))
    assert torch.equal(env.previous_action[2], actions[2])
    assert torch.count_nonzero(env.robot.get_dofs_velocity()[:2]) == 0
    assert torch.allclose(env.robot.get_dofs_position(env.dofs)[:2], env.neutral.expand(2, -1))
    assert torch.count_nonzero(new_obs["actor"][:2, -2:]) == 0
    assert extras["standing_metrics"]["tilt_deg"][1].item() > 90
    assert new_obs["actor"][1, 5].item() == pytest.approx(-1)
    assert torch.equal(first_obs["actor"], first_snapshot["actor"])
    assert torch.equal(first_obs["critic_extra"], first_snapshot["critic_extra"])
    # The surviving environment has had time to land under gravity.
    for _ in range(2):
        new_obs, _, _, _ = env.step(torch.zeros_like(actions))
    assert new_obs["actor"][2, -2:].tolist() == [1.0, 1.0]


def test_standing_reward_sanity_in_simulation(genesis_cpu, monkeypatch):
    import torch

    from physical_actors.envs.standing import StandingEnv
    from physical_actors.eval.standing import _ankle_feedback

    # Upright feedback, transformed equivalent, zero torque, random, lying, immediate fall.
    env = StandingEnv(StandingConfig(num_envs=6), initial_yaw=[0., 0.7, 0., 0., 0., 0.])
    pose = env.robot.get_qpos()
    pose[1, :2] = torch.tensor([0.7, -0.4])
    pose[4, 2] = 0.16
    pose[4, 3:7] = torch.tensor([math.sqrt(0.5), math.sqrt(0.5), 0., 0.])
    pose[5, 3:7] = torch.tensor([math.cos(0.7), math.sin(0.7), 0., 0.])
    env.robot.set_qpos(pose, zero_velocity=True)
    control_positions = env.robot.control_dofs_position

    def control_with_zero_torque_case(target, dofs, envs_idx=None):
        control_positions(target, dofs, envs_idx=envs_idx)
        if envs_idx is None:
            env.robot.control_dofs_force(torch.zeros(1, env.num_actions), dofs, envs_idx=[2])

    monkeypatch.setattr(env.robot, "control_dofs_position", control_with_zero_torque_case)
    generator = torch.Generator().manual_seed(7)
    policy = _ankle_feedback(env)
    active = torch.ones(env.num_envs, dtype=torch.bool)
    returns = torch.zeros(env.num_envs)
    obs = env.get_observations()
    for _ in range(env.max_episode_length):
        actions = policy(obs)
        actions[2:] = 0
        actions[3] = torch.rand(env.num_actions, generator=generator) * 2 - 1
        obs, reward, done, extras = env.step(actions)
        assert torch.isfinite(reward).all()
        assert extras["log"]["/end/simulation_fault"] == 0
        returns += torch.where(active, reward, 0)
        active &= ~done
    maximum = env.max_episode_length * sum(weight for weight in REWARD_WEIGHTS.values() if weight > 0)
    assert returns[0] > 0.95 * maximum
    assert returns[1].item() == pytest.approx(returns[0].item(), rel=0.002)
    assert (returns[2:4] < returns[0]).all()
    assert returns[4] < 0.25 * maximum
    assert returns[5] < returns[0]
