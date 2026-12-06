import json
import math
import os

import pytest

from physical_actors.tasks.standing import REWARD_WEIGHTS, PushSchedule, StandingConfig, standing_terms


def test_standing_rewards_favor_supported_upright_pose():
    torch = pytest.importorskip("torch")
    zeros = torch.zeros((2, 3))
    root_velocity = torch.tensor([[0.0, 0.0, 0.5], [0.3, 0.4, -0.5]])
    terms = standing_terms(
        tilt=torch.tensor([0.0, 1.57]), height_error=torch.tensor([0.0, -0.8]),
        pose_error=torch.tensor([0.0, 1.0]), root_velocity=root_velocity, root_angular_velocity=zeros,
        support=torch.tensor([1.0, 0.0]), illegal_contacts=torch.tensor([0, 4]),
        foot_speed=zeros[:, :2], foot_contact=torch.tensor([[True, True], [False, False]]),
        action_change=zeros, torque_fraction=zeros, joint_velocity=zeros, range_fraction=zeros,
        failed=torch.tensor([False, True]), penalize_horizontal_speed=True,
    )
    rewards = sum(weight * terms[name] for name, weight in REWARD_WEIGHTS.items())
    assert rewards.tolist() == pytest.approx([3.5, -13.0])
    assert terms["pelvis_horizontal_speed"].tolist() == pytest.approx([0.0, 0.5])


def test_settling_reward_depends_on_horizontal_speed_tilt_and_support():
    torch = pytest.importorskip("torch")
    zeros = torch.zeros((4, 3))
    terms = standing_terms(
        tilt=torch.tensor([0.0, 0.0, 0.0, 0.3]), height_error=zeros[:, 0], pose_error=zeros[:, 0],
        root_velocity=torch.tensor([[0.0, 0.0, 0.5], [0.09, 0.12, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        root_angular_velocity=zeros, support=torch.tensor([1.5, 1.0, 0.0, 1.0]), illegal_contacts=zeros[:, 0],
        foot_speed=zeros[:, :2], foot_contact=zeros[:, :2], action_change=zeros, torque_fraction=zeros,
        joint_velocity=zeros, range_fraction=zeros, failed=zeros[:, 0], reward_settling=True,
    )
    assert terms["settling"].tolist() == pytest.approx([1.0, 0.5, 0.0, math.exp(-1)])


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


def test_recovery_reset_restores_velocity_and_distinguishes_timeout(genesis_cpu):
    import torch

    from physical_actors.envs.recovery import RecoveryEnv
    from physical_actors.envs.standing import StandingEnv

    cfg = StandingConfig(num_envs=2)
    base = StandingEnv(cfg)
    velocity = torch.zeros_like(base.robot.get_dofs_velocity()[0])
    velocity[base.root_dofs[1]] = 0.2
    case = dict(passive_steps=8, handoff_qpos=base.reset_qpos.tolist(), handoff_dof_velocity=velocity.tolist(),
                handoff_foot_load_bw=[0.6, 0.0], handoff_loaded_feet=1)
    rows = [case | dict(family=family, handoff_loaded_feet=feet)
            for family, feet in (("quiet", 2), ("off_balance", 2), ("action_pose", 2), ("action_pose", 1))]
    report = dict(panel="moving_handoff_development_v2", rig_sha256=base.contract["mjcf_sha256"],
                  joints=[j["name"] for j in base.contract["joints"]], physics_dt_s=cfg.physics_dt,
                  feet=[base.links.names[i] for i in base.feet], cases=rows)
    env = RecoveryEnv(cfg, report, seed=3)
    torch.testing.assert_close(env.robot.get_dofs_velocity(), velocity.expand(2, -1))
    env.previous_action[:] = 0.2
    env.hold_ticks[:] = 5
    forces = torch.zeros((2, env.n_links, 3), device=env.device)
    contact = torch.zeros_like(forces[..., 2], dtype=torch.bool)
    env._reset_handoffs(torch.tensor([0], device=env.device), forces, contact)
    assert env.hold_ticks.tolist() == [0, 5]
    assert env.previous_action[0].count_nonzero() == 0
    torch.testing.assert_close(env.previous_action[1], torch.full_like(env.neutral, 0.2))
    assert contact[:, env.feet].tolist() == [[True, False], [False, False]]
    env.episode_length_buf[1] = env.max_episode_length - 1
    actions = torch.zeros_like(env.previous_action)
    actions[0] = torch.nan
    obs, rewards, done, extras = env.step(actions)
    assert done.tolist() == [True, True]
    assert extras["time_outs"].tolist() == [False, True]
    assert rewards.isfinite().all() and obs["actor"].isfinite().all()
    assert env.episode_length_buf.tolist() == [0, 0]


def test_wide_leg_targets_preserve_center_and_open_witness_bounds(genesis_cpu):
    import torch

    from physical_actors.envs.standing import StandingEnv
    from physical_actors.eval.handoff_witness import target_limits

    env = StandingEnv(StandingConfig(num_envs=1), wide_leg_targets=True)
    original, wide, _ = target_limits(env)
    actions = torch.linspace(-1, 1, 17, device=env.device)[:, None].expand(-1, env.num_actions)
    decoded = env._position_targets(actions)
    torch.testing.assert_close(decoded[[0, -1]], wide)
    central = actions[2:-2]
    assert torch.equal(decoded[2:-2], env._position_targets(central, wide_leg_targets=False))
    assert (decoded.diff(dim=0) >= 0).all()
    names = [joint["name"] for joint in env.contract["joints"]]
    for side in ("l", "r"):
        knee = next(i for i, name in enumerate(names) if name.startswith(f"shin_{side}_"))
        assert (env.neutral[knee] - wide[0, knee]).item() == pytest.approx(0.40)
        assert wide[1, knee] == original[1, knee]
    assert torch.equal(wide[:, [i for i in range(env.num_actions) if i not in env.leg_joints]],
                       original[:, [i for i in range(env.num_actions) if i not in env.leg_joints]])
    assert env.contract["wide_leg_targets"]["limits_rad"] == wide.tolist()


def test_recovery_observations_preserve_warm_start_and_allow_paired_policies(genesis_cpu):
    from importlib.metadata import version

    import torch
    from genesis.utils.geom import transform_by_quat
    from rsl_rl.models import MLPModel

    from physical_actors.checkpoints import Checkpoint
    from physical_actors.envs.standing import StandingEnv
    from physical_actors.eval.standing import standing_actor
    from physical_actors.train.recovery import _extend_actor_state
    from physical_actors.train.standing import ppo_config

    env = StandingEnv(StandingConfig(num_envs=2), recovery_observations=True, limb_observations=True)
    forces = env.neutral.new_zeros((2, env.n_links, 3))
    forces[:, env.feet, 2] = env.neutral.new_tensor([0.6, -0.1]) * env.weight_n
    contact = forces[..., 2] > 0
    contact[1, env.torso] = True
    qpos = env.reset_qpos.expand(2, -1).clone()
    qpos[1, 2] += 0.1
    qpos[1, 3:7] = env.neutral.new_tensor([math.cos(0.2), 0, math.sin(0.2), 0])
    env.robot.set_qpos(qpos)
    obs = env.observations = env._observations(forces, contact)
    flags, loads, heights, up = obs["recovery"].split((env.n_links, len(env.feet), 2, 3), dim=1)
    torch.testing.assert_close(flags, contact.float())
    torch.testing.assert_close(loads, env.neutral.new_tensor([[0.6, 0], [0.6, 0]]))
    torch.testing.assert_close(heights, env.robot.get_links_pos([env.root, env.torso])[..., 2])
    assert not torch.allclose(up[0], up[1])
    chest_quat = env.robot.get_links_quat([env.torso])[:, 0]
    torch.testing.assert_close(transform_by_quat(up, chest_quat), -env.gravity_dir.expand_as(up))

    original_ppo = ppo_config(24)
    model_cfg = {key: value for key, value in original_ppo["actor"].items() if key != "class_name"}
    original = MLPModel(obs, original_ppo["obs_groups"], "actor", env.num_actions, **model_cfg)
    original.update_normalization(obs)
    versions = {name: version(name) for name in ("genesis-world", "rsl-rl-lib")}
    for extension in ((), ("recovery",), ("limbs",), ("recovery", "limbs")):
        ppo = ppo_config(24)
        ppo["obs_groups"]["actor"].extend(extension)
        contract = env.contract.copy()
        for group in {"recovery", "limbs"} - set(extension):
            del contract[f"obs_{group}"]
        model = MLPModel(obs, ppo["obs_groups"], "actor", env.num_actions, **model_cfg)
        model.load_state_dict(_extend_actor_state(model, original.state_dict()), strict=True)
        state = dict(identity=dict(versions=versions, ppo=ppo), actor_state_dict=model.state_dict())
        loaded = standing_actor(env, Checkpoint(None, state, contract), versions, scenario_override=False)
        torch.testing.assert_close(loaded(obs), original(obs), atol=1e-6, rtol=1e-5)
        assert loaded.obs_normalizer.count == original.obs_normalizer.count


def test_limb_observations_preserve_yaw_and_measure_distal_velocity(genesis_cpu):
    import torch
    from genesis.utils.geom import transform_quat_by_quat

    from physical_actors.envs.standing import StandingEnv

    env = StandingEnv(StandingConfig(num_envs=4), limb_observations=True)
    points = env.contract["obs_limbs"]["points"]
    assert [point["link"] for point in points] == ["foot_l", "foot_r", "lower_arm_l", "lower_arm_r"]
    qpos = env.reset_qpos.expand(4, -1).clone()
    cos = math.sqrt(0.5)
    turn = env.neutral.new_tensor([cos, 0, 0, cos])
    qpos[1, 3:7] = turn
    qpos[2, 3:7] = env.neutral.new_tensor([cos, cos, 0, 0])  # +Y points nearly straight up.
    qpos[3, 3:7] = transform_quat_by_quat(qpos[2, 3:7], turn)
    hinge = [j["name"] for j in env.contract["joints"]].index("lower_arm_l_x")
    velocities = torch.zeros_like(env.robot.get_dofs_velocity())
    velocities[:, env.dofs[hinge]] = 2.
    env.robot.set_qpos(qpos)
    env.robot.set_dofs_velocity(velocities)
    forces = env.neutral.new_zeros((4, env.n_links, 3))
    contact = forces[..., 2].bool()
    features = env._observations(forces, contact)["limbs"].reshape(4, 2, 4, 3)
    torch.testing.assert_close(features[0], features[1], atol=2e-6, rtol=0)
    torch.testing.assert_close(features[2], features[3], atol=2e-6, rtol=0)
    assert features.isfinite().all()
    centers, _ = env.foot_geometry()
    pelvis = env.robot.get_links_pos([env.root])
    torch.testing.assert_close(features[::2, 0, :2], (centers - pelvis)[::2], atol=2e-6, rtol=0)
    torch.testing.assert_close(features[0, 1, 2], env.neutral.new_tensor([0, 0.47, 0]), atol=2e-6, rtol=0)
    torch.testing.assert_close(features[2, 1, 2], env.neutral.new_tensor([0, 0, 0.47]), atol=2e-6, rtol=0)
    assert features[0, 1, [0, 1, 3]].count_nonzero() == 0


@pytest.mark.parametrize("wide_leg,wide_ankle", [(True, False), (False, True), (True, True)])
def test_get_up_wide_targets_match_recorded_directional_scales(genesis_cpu, monkeypatch, wide_leg, wide_ankle):
    import torch

    from physical_actors.envs import get_up

    monkeypatch.setattr(get_up, "load_bank", lambda *_args, **_kwargs: ([], [], []))
    cfg = StandingConfig(num_envs=1, directional_action_scale=True)
    env = get_up.GetUpEnv(cfg, None, split="val", seed=3, wide_leg_targets=wide_leg, wide_ankle_targets=wide_ankle)

    names = [joint["name"] for joint in env.contract["joints"]]
    leg = [names.index(name) for name in ("thigh_l_x", "thigh_r_x", "shin_l_x", "shin_r_x")] if wide_leg else []
    ankle = [names.index(name) for name in ("foot_l_x", "foot_r_x")] if wide_ankle else []
    positive = leg + ankle
    ones = torch.ones_like(env.previous_action)
    low, high = env._position_targets(-ones)[0], env._position_targets(ones)[0]
    model_low = env.low + cfg.action_margin_rad
    model_high = env.high - cfg.action_margin_rad
    expected_negative = ((env.neutral - env.low) / 2).clamp(max=0.4)
    expected_positive = ((env.high - env.neutral) / 2).clamp(max=0.4)
    expected_negative[leg] = (env.neutral - model_low)[leg]
    expected_positive[positive] = (model_high - env.neutral)[positive]
    torch.testing.assert_close(low, (env.neutral - expected_negative).clamp_min(model_low))
    torch.testing.assert_close(high, (env.neutral + expected_positive).clamp_max(model_high))
    torch.testing.assert_close(env.negative_scale, expected_negative)
    torch.testing.assert_close(env.positive_scale, expected_positive)
    assert env.contract["get_up"].get("wide_leg_targets") == (True if wide_leg else None)
    assert env.contract["get_up"].get("wide_ankle_targets") == (True if wide_ankle else None)
    assert env.contract["action"]["negative_scale_rad"] == env.negative_scale.tolist()
    assert env.contract["action"]["positive_scale_rad"] == env.positive_scale.tolist()


def test_pushes_use_realized_masses_and_reset_only_selected_slots(genesis_cpu, monkeypatch):
    import torch

    from physical_actors.envs import standing

    cfg = StandingConfig(num_envs=4, perturbed_starts=True, domain_randomization=True, episode_seconds=2,
                         push_schedule=PushSchedule((0.05, 0.05), (0.2, 0.2), 0.0))
    env = standing.StandingEnv(cfg, pose_bank_seed=12)
    assert env.contract["task"]["push_schedule"]["impulse_per_mass_mps"] == (0.2, 0.2)
    assert "heading_deg" not in env.contract["task"]["push_schedule"]
    root_speed = env.robot.get_dofs_velocity(env.root_dofs).reshape(4, 2, 3).norm(dim=2)
    assert (root_speed > 0).all()
    assert env.next_push_step.tolist() == [3] * 4
    calls = []
    apply = standing.apply_link_forces

    def capture(robot, forces, ids):
        calls.append((forces.clone(), ids.clone()))
        apply(robot, forces, ids)

    monkeypatch.setattr(standing, "apply_link_forces", capture)
    env.episode_length_buf[:] = torch.tensor([3, 0, 3, 0], device=env.device)
    realized_mass = env.robot.get_links_mass().reshape(env.num_envs, env.n_links)
    expected_impulse = env.push_impulse_per_mass[[0, 2]] * realized_mass[[0, 2]].sum(dim=1, keepdim=True)
    env.step(torch.zeros_like(env.previous_action))
    assert len(calls) == 1
    assert calls[0][1].tolist() == [0, 2]
    torch.testing.assert_close(calls[0][0].sum(dim=1) * cfg.physics_dt, expected_impulse)
    assert env.next_push_step.tolist() == [-1, 3, -1, 3]
    assert env.pushes_applied == 2
    retained = env.push_impulse_per_mass[1:].clone()
    env._reset(torch.tensor([0], device=env.device))
    assert env.next_push_step.tolist() == [3, 3, -1, 3]
    torch.testing.assert_close(env.push_impulse_per_mass[1:], retained, rtol=0, atol=0)


@pytest.mark.parametrize(("peak_reward", "peak_term", "chest_descent"), [
    ("additive", "head_peak", False), ("worst_normalized", "worst_normalized_peak", False),
    ("additive", "head_peak", True),
])
def test_fall_training_handoff_preserves_state_and_resets_independently(
    genesis_cpu, monkeypatch, peak_reward, peak_term, chest_descent
):
    import torch

    from physical_actors.envs import fall
    from physical_actors.tasks.fall import PILOT_SPLITS

    def poses(_, env):
        frames = list(PILOT_SPLITS["train"][0])
        bank = env.reset_qpos.repeat(len(frames), 1)
        bank[:, 2] += 0.02
        return frames, bank

    monkeypatch.setattr(fall, "screened_poses", poses)
    if chest_descent:
        monkeypatch.setattr(fall, "chest_descent_cost", lambda height, *_: torch.ones_like(height))
    env = fall.FallEnv(StandingConfig(num_envs=2, episode_seconds=0.1), None, seed=3,
                       peak_reward=peak_reward, chest_descent=chest_descent)
    env.passive_left[:] = env.passive_left.new_tensor([2, 4])
    actions = torch.full_like(env.previous_action, 0.3)
    handoffs = []
    enable = fall.enable_motors

    def capture(env, ids):
        qpos = env.robot.get_qpos().clone()
        velocity = env.robot.get_dofs_velocity().clone()
        enable(env, ids)
        assert torch.equal(env.robot.get_qpos(), qpos)
        assert torch.equal(env.robot.get_dofs_velocity(), velocity)
        handoffs.extend(ids.tolist())

    monkeypatch.setattr(fall, "enable_motors", capture)
    _, rewards, done, extras = env.step(actions)
    assert f"/reward/{peak_term}" in extras["log"]
    assert ("/reward/chest_descent" in extras["log"]) == chest_descent
    assert rewards.tolist() == [0, 0]
    assert not done.any()
    assert handoffs == [0]
    assert env.previous_action.count_nonzero() == 0
    assert env.robot.get_dofs_control_force(env.dofs)[1].count_nonzero() == 0
    assert env.kick_delta_v.count_nonzero() == 0
    _, _, _, extras = env.step(actions)
    if chest_descent:
        assert extras["log"]["/reward/chest_descent"].item() == -1
    assert handoffs == [0, 1]
    assert env.episode_length_buf.tolist() == [1, 0]
    env.episode_length_buf[0] = env.max_episode_length - 1
    env.peaks[:, 1] = 1000
    _, _, done, extras = env.step(actions)
    assert done.tolist() == extras["time_outs"].tolist() == [True, False]
    assert env.episode_length_buf.tolist() == [0, 1]
    assert env.robot.get_dofs_velocity()[0].count_nonzero() == 0
    assert env.kick_delta_v[0].count_nonzero() > 0
    assert env.previous_action[0].count_nonzero() == 0
    assert env.peaks[0].count_nonzero() == 0
    assert env.peaks[1, 1] >= 1000
    torch.testing.assert_close(env.previous_action[1], actions[1])
    env.passive_left[0] = 4
    env.step(actions)
    assert env.robot.get_dofs_control_force(env.dofs)[0].count_nonzero() == 0
    assert env.kick_delta_v.count_nonzero() == 0
    assert env.passive_left.tolist() == [2, 0]
    env.landed.fill_(True)
    env.reset_all()
    torch.testing.assert_close(env.robot.get_qpos(), env.fall_poses[:2])
    assert env.robot.get_dofs_velocity().count_nonzero() == 0
    assert env.previous_action.count_nonzero() == 0
    assert env.episode_length_buf.count_nonzero() == 0
    assert env.landed.count_nonzero() == env.peaks.count_nonzero() == 0
    assert torch.isin(env.passive_left, env.passive_options).all()
    assert env.kick_delta_v.norm(dim=1).gt(0).all()
    forces = actions.new_zeros((env.num_envs, env.n_links, 3))
    expected = env._observations(forces, torch.zeros_like(forces[..., 0], dtype=torch.bool))
    for name, value in env.get_observations().items():
        torch.testing.assert_close(value, expected[name])
    env.passive_left.fill_(4)
    _, rewards, done, _ = env.step(actions)
    assert rewards.tolist() == [0, 0]
    assert not done.any()
    assert env.robot.get_dofs_control_force(env.dofs).count_nonzero() == 0


def test_get_up_actor_observes_ground_contacts_in_checkpoint_order(genesis_cpu, monkeypatch):
    import torch

    from physical_actors.envs import get_up

    monkeypatch.setattr(get_up, "load_bank", lambda *args, **kwargs: ([], [], []))
    env = get_up.GetUpEnv(StandingConfig(num_envs=2), None, split="val", seed=1)
    env.reset_trials([0, 1], upright=True)
    names = env.contract["links"]
    expected = env.neutral.new_zeros((env.num_envs, len(names)))
    expected[0, names.index("lower_arm_l")] = 1
    expected[1, names.index("chest")] = 1
    forces = expected.new_zeros((*expected.shape, 3))
    forces[..., 2] = expected * (env.cfg.contact_threshold_n + 1)
    monkeypatch.setattr(env, "_ground_forces", lambda: forces)

    obs, _, _, _ = env.step(torch.zeros_like(env.previous_action), auto_reset=False)
    assert env.contract["get_up"]["version"] == 2
    assert env.contract["obs_actor"][-1] == ["link_ground_contact", len(names), "ground", "flag", 1.0]
    assert all(term[0] != "link_ground_contact" for term in env.contract["obs_critic_extra"])
    torch.testing.assert_close(obs["actor"][:, -len(names):], expected)


def test_fall_replay_keeps_finite_trials_after_nonfinite_handoff(genesis_cpu, monkeypatch, tmp_path):
    from contextlib import contextmanager
    from hashlib import sha256

    import numpy as np
    import torch

    from physical_actors.checkpoints import encode_contract
    from physical_actors.envs.standing import StandingEnv
    from physical_actors.eval import fall as replay

    env = StandingEnv(StandingConfig(num_envs=6))
    checkpoint = tmp_path / "model.pt"
    encoded = encode_contract(env.contract)
    (tmp_path / "contract.json").write_bytes(encoded)
    torch.save({"identity": {"contract_sha256": sha256(encoded).hexdigest()}}, checkpoint)
    reference = tmp_path / "walking.npz"
    poses = env.reset_qpos.repeat(2, 1).cpu().numpy()

    def save_bank(path, reset_qpos):
        np.savez(path, rig_sha256=env.contract["mjcf_sha256"],
                 joint_names=[joint["name"] for joint in env.contract["joints"]],
                 reset_qpos=reset_qpos, reset_eligible=[True, True])

    save_bank(reference, poses)

    def calibrate(*, backend, dt):
        replacement = reference.with_name("replacement.npz")
        moved = poses.copy()
        moved[:, 0] += 1
        save_bank(replacement, moved)
        replacement.replace(reference)
        return dict(backend=backend, genesis_world="test", physics_dt_s=dt, substeps=1, passed=True)

    monkeypatch.setattr(replay, "calibrate", calibrate)
    monkeypatch.setattr(replay, "DIRECTIONS", {"forward": (0, 1, 0)})
    tick = 0
    step = env.scene.step

    def advance():
        nonlocal tick
        step()
        tick += 1

    def inject(get_state, row, nonfinite):
        def state(*args, **kwargs):
            values = get_state(*args, **kwargs)
            if tick == 2 and not args and not kwargs:
                values = values.clone()
                values[row, 0] = nonfinite
            return values

        return state

    monkeypatch.setattr(env.scene, "step", advance)
    monkeypatch.setattr(env.robot, "get_qpos", inject(env.robot.get_qpos, 0, float("nan")))
    monkeypatch.setattr(env.robot, "get_dofs_velocity", inject(env.robot.get_dofs_velocity, 5, float("inf")))
    control = env.robot.control_dofs_position

    def check_targets(target, dofs, *, envs_idx):
        assert 5 not in envs_idx.tolist()
        assert target.isfinite().all()
        control(target, dofs, envs_idx=envs_idx)

    monkeypatch.setattr(env.robot, "control_dofs_position", check_targets)

    def policy(obs):
        assert len(obs) == 1
        return env.neutral.new_zeros((len(obs), env.num_actions))

    @contextmanager
    def session(*args, **kwargs):
        yield env, policy, checkpoint.name, {"genesis-world": "test"}, 0

    monkeypatch.setattr(replay, "standing_session", session)
    report = replay.evaluate(
        checkpoint, reference, backend="cpu", frames=[0, 1], strengths=[0.8], passive_intervals=[2], seconds=1,
    )
    assert report["reference"] == str(reference)
    assert [case["reset_qpos"] for case in report["cases"]] == poses.tolist()
    first, second = report["cases"]
    assert first["handoff_qpos"] is first["handoff_dof_velocity"] is None
    assert second["handoff_qpos"] is not None
    assert first["max_paired_qpos_error"] == second["max_paired_dof_velocity_error"] == 0
    assert [trial["outcome"] for trial in first["controllers"].values()] == ["simulator_fault", "ok", "ok"]
    assert [trial["outcome"] for trial in second["controllers"].values()] == ["ok", "ok", "simulator_fault"]
    assert [r["simulator_faults"] for r in report["summary"].values()] == [1, 0, 1]
    json.dumps(report, allow_nan=False)


def test_zero_fall_residual_matches_neutral_pd(genesis_cpu):
    import numpy as np
    import torch

    from physical_actors.envs.fall import fall_position_targets
    from physical_actors.envs.standing import StandingEnv
    from physical_actors.eval.fall import _simulate

    env = StandingEnv(StandingConfig(num_envs=3))
    radius = 0.15
    actions = env.neutral.new_tensor([-1., 0., 1.])[:, None].expand(-1, env.num_actions)
    targets = fall_position_targets(env, actions, radius)
    torch.testing.assert_close(targets[1], env.neutral, rtol=0, atol=0)
    assert (targets[0] <= env.neutral).all() and (targets[2] >= env.neutral).all()
    assert (targets[0] < env.neutral).any() and (targets[2] > env.neutral).any()
    assert (targets - env.neutral).abs().max() <= radius + 1e-7
    assert (targets >= env.low + env.cfg.action_margin_rad).all()
    assert (targets <= env.high - env.cfg.action_margin_rad).all()

    def zero(obs):
        return env.neutral.new_zeros((len(obs), env.num_actions))

    with torch.inference_mode():
        loads, velocities, head, invalid, fault, *_, supported = _simulate(
            env, zero, env.reset_qpos[None], env.neutral.new_tensor([[0.8, 0, 0]]),
            passive_steps=4, steps=120, neutral_residual_rad=radius,
        )
    assert not (invalid | fault).any()
    for metric in (loads, velocities, head, supported):
        np.testing.assert_array_equal(metric[:, 1], metric[:, 2])


def test_single_actor_fall_replay_matches_batched_policy(genesis_cpu):
    import numpy as np
    import torch

    from physical_actors.envs.standing import StandingEnv
    from physical_actors.eval.fall import _simulate, fall_steps, reset_fall
    from physical_actors.eval.outcomes import finish_replay
    from physical_actors.view.scenarios import TrialPlayer

    paired = StandingEnv(StandingConfig(num_envs=3))
    pose = paired.reset_qpos[None]
    kick = pose.new_tensor([[0.8, 0, 0]])
    delay, horizon = 4, 120

    def policy(obs):
        return pose.new_full((len(obs), paired.num_actions), 0.1)

    with torch.inference_mode():
        loads, _, _, _, faults, handoff, *_ = _simulate(paired, policy, pose, kick, delay, horizon)
        expected = paired.robot.get_qpos()[2:3].clone()
        assert not faults.any()

    single = StandingEnv(StandingConfig(num_envs=1))

    def start(_):
        reset_fall(single, pose, kick, 1)
        return fall_steps(single, policy, pose, kick, delay, horizon, controller="policy")

    player = TrialPlayer(single, start, lambda *_: "fall", 0, dt=single.cfg.physics_dt, trial_count=1)
    for _ in range(delay):
        player.single_step()
    torch.testing.assert_close(single.robot.get_qpos()[0], pose.new_tensor(handoff[0]), atol=1e-6, rtol=0)
    for _ in range(horizon):
        player.single_step()
    assert player.steps == delay + horizon and player.result is not None
    torch.testing.assert_close(single.robot.get_qpos(), expected, atol=1e-6, rtol=0)
    player.restart()
    assert player.steps == 0 and not player.playing
    torch.testing.assert_close(single.robot.get_qpos(), pose, atol=0, rtol=0)

    def adjust(group, targets):
        torch.testing.assert_close(group, torch.arange(2, device=group.device))
        return torch.stack((targets[0], paired.neutral))

    traced = StandingEnv(StandingConfig(num_envs=2))
    with torch.inference_mode():
        reset_fall(traced, pose.repeat(2, 1), kick.repeat(2, 1), 1)
        trace = finish_replay(fall_steps(
            traced, policy, pose.repeat(2, 1), kick.repeat(2, 1), delay, horizon,
            controller="policy", return_trace=True, adjust_policy_targets=adjust,
        ))
    np.testing.assert_array_equal(trace[0], loads[:, [2, 1]])


def test_fall_leg_gain_ablation_scales_only_leg_motors_in_selected_slots(genesis_cpu):
    import numpy as np
    import torch

    from physical_actors.envs.standing import StandingEnv
    from physical_actors.eval.fall import _simulate

    env = StandingEnv(StandingConfig(num_envs=6), batch_dofs_info=True)
    legs = [i for i, joint in enumerate(env.contract["joints"])
            if joint["body"] in {f"{link}_{side}" for link in ("thigh", "shin", "foot") for side in ("l", "r")}]
    assert len(legs) == 12

    def zero(obs):
        return env.neutral.new_zeros((len(obs), env.num_actions))

    scales = env.neutral.new_ones((6, env.num_actions))
    scales[3, legs] = 0
    scales[4, legs] = 0.5
    initial_caps = env.robot.get_dofs_force_range(env.dofs)
    for passive_steps, kick, lateral_scale in ((2, [0.8, 0, 0], 0.5), (4, [0, 0.8, 0], 1.0)):
        scales[5, legs] = lateral_scale
        with torch.inference_mode():
            loads, velocities, _, invalid, faults, _, _, pairing, applied, _ = _simulate(
                env, zero, env.reset_qpos[None], env.neutral.new_tensor([kick]),
                passive_steps, steps=20, leg_gain_scales=(0, 0.5), lateral_leg_gain=0.5,
            )
        assert pairing == [(0, 0)]
        assert applied == [lateral_scale]
        assert not (invalid | faults).any()
        for get_gain, nominal in ((env.robot.get_dofs_kp, env.kp), (env.robot.get_dofs_kv, env.kd)):
            torch.testing.assert_close(get_gain(env.dofs), scales * nominal, rtol=0, atol=0)
        for actual, nominal in zip(env.robot.get_dofs_force_range(env.dofs), initial_caps, strict=True):
            torch.testing.assert_close(actual, nominal, rtol=0, atol=0)
        np.testing.assert_array_equal(loads[:passive_steps, 1], loads[:passive_steps, 3])
        assert not np.array_equal(velocities[passive_steps + 1:, 1], velocities[passive_steps + 1:, 3])
        selected = 4 if lateral_scale == 0.5 else 1
        np.testing.assert_array_equal(velocities[:, 5], velocities[:, selected])


def test_push_heading_rotates_with_each_reset_yaw(genesis_cpu):
    from math import pi

    import torch

    from physical_actors.envs.standing import StandingEnv

    schedule = PushSchedule(impulse_per_mass_mps=(0.2, 0.2), heading_deg=(180, 180))
    env = StandingEnv(StandingConfig(num_envs=2, push_schedule=schedule), initial_yaw=[0, pi / 2])
    expected = env.previous_action.new_tensor([[0, -0.2, 0], [0.2, 0, 0]])
    torch.testing.assert_close(env.push_impulse_per_mass, expected, rtol=0, atol=1e-7)
    assert env.contract["task"]["push_schedule"]["heading_deg"] == (180, 180)


@pytest.mark.parametrize("heading", [(225, 135), (0, 361), (float("nan"), 180)])
def test_push_heading_requires_a_finite_ordered_sector(heading):
    with pytest.raises(ValueError, match="push headings"):
        PushSchedule(heading_deg=heading).control_steps(1 / 60, 600)


def test_forward_command_updates_at_control_boundary_and_resets_only_selected_slot(genesis_cpu, monkeypatch):
    import torch

    from physical_actors.envs.standing import StandingEnv, locomotion

    env = StandingEnv(StandingConfig(num_envs=2, forward_commands=True))
    env.move_steps[:] = env.move_steps.new_tensor([[1, 2], [1, 4]])
    env.forward_speed[:] = 0.3
    applied_commands = []
    reward_terms = locomotion.locomotion_terms

    def capture(terms, *, command, **kwargs):
        applied_commands.append(command.clone())
        return reward_terms(terms, command=command, **kwargs)

    monkeypatch.setattr(locomotion, "locomotion_terms", capture)
    zero = torch.zeros_like(env.previous_action)
    obs, _, _, _ = env.step(zero)
    assert obs["actor"][:, 10].tolist() == pytest.approx([0.3, 0.3])
    assert not applied_commands[0].any()
    obs, _, _, _ = env.step(zero)
    assert obs["actor"][:, 10].tolist() == pytest.approx([0.0, 0.3])
    assert applied_commands[1][:, 1].tolist() == pytest.approx([0.3, 0.3])
    env.foot_air_time[:] = 0.25
    env._reset(env.move_steps.new_tensor([0]))
    assert env.foot_air_time.tolist() == [[0.0, 0.0], [0.25, 0.25]]
    assert env.commands[:, 1].tolist() == pytest.approx([0.0, 0.3])
    assert env.move_steps[1].tolist() == [1, 4]


def test_push_schedule_requires_post_push_time():
    with pytest.raises(ValueError, match="full recovery window"):
        PushSchedule(time_s=(1, 2)).control_steps(0.1, 29)


def test_push_schedule_contains_only_control_boundaries_inside_its_window():
    dt = 1 / 60
    with pytest.raises(ValueError, match="contain a control boundary"):
        PushSchedule(time_s=(3.001, 3.010)).control_steps(dt, 300)
    assert PushSchedule(time_s=(3.001, 3.040)).control_steps(dt, 242) == (181, 182)
    assert PushSchedule(time_s=(3.0, 3.0)).control_steps(dt, 240) == (180, 180)
    for step in (123, 125):
        boundary = step * dt
        assert PushSchedule(time_s=(boundary, boundary)).control_steps(dt, 240) == (step, step)


def test_nominal_push_training_resumes_schedule_and_reports_deliveries(monkeypatch, tmp_path):
    pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    torch = pytest.importorskip("torch")
    for variable, directory in (("NUMBA_CACHE_DIR", "numba"), ("QD_OFFLINE_CACHE_FILE_PATH", "qd")):
        if variable not in os.environ:
            monkeypatch.setenv(variable, str(tmp_path / directory))

    from physical_actors.envs.standing import StandingEnv
    from physical_actors.train.standing import train

    rng_at_schedule = []
    schedule_pushes = StandingEnv._schedule_pushes

    def capture(env, ids, half_yaw):
        rng_at_schedule.append(env.push_rng.get_state())
        schedule_pushes(env, ids, half_yaw)

    monkeypatch.setattr(StandingEnv, "_schedule_pushes", capture)
    cfg = StandingConfig(num_envs=2, episode_seconds=2,
                         push_schedule=PushSchedule((0.05, 0.1), (0.1, 0.2), 0.0))
    options = dict(env_cfg=cfg, backend="cpu", iterations=1, steps=8)
    fresh = train(tmp_path / "fresh", seed=12, **options)
    fresh_rng = rng_at_schedule[0]
    saved_rng = torch.load(fresh, weights_only=True, map_location="cpu")["rng"]["push"]
    rng_at_schedule.clear()
    resumed = train(tmp_path / "resumed", resume=fresh, **options)
    assert rng_at_schedule[0].equal(fresh_rng)
    assert rng_at_schedule[1].equal(saved_rng)
    for checkpoint in (fresh, resumed):
        outcome = json.loads((checkpoint.parent / "outcome.json").read_text(encoding="utf-8"))
        assert outcome["final_checkpoint"] == checkpoint.name
        assert outcome["pushes_applied"] == 2
        assert outcome["completed_env_steps"] == 16


def test_sustained_settling_bonus_ramps_and_subset_reset_clears_it(genesis_cpu, monkeypatch):
    import torch

    from physical_actors.envs.standing import StandingEnv

    env = StandingEnv(StandingConfig(num_envs=2, settling_reward_weight=0.5, sustained_settling=True))
    assert env.contract["task"]["sustained_settling"] is True
    assert env.contract["task"]["settling_speed_mps"] == 0.1
    assert env.contract["task"]["settling_tilt_deg"] == 5.0
    assert env.contract["task"]["settling_window_s"] == 1.0
    assert env.settling_window_steps == 60
    forces = torch.zeros((env.num_envs, env.n_links, 3), device=env.device)
    forces[:, env.feet[0], 2] = 2 * env.weight_n
    velocity = torch.zeros((env.num_envs, 3, 3), device=env.device)
    quat = forces.new_tensor([1., 0., 0., 0.]).expand(env.num_envs, 1, 4)
    get_quat = env.robot.get_links_quat
    get_vel = env.robot.get_links_vel
    monkeypatch.setattr(env, "_ground_forces", lambda: forces)
    monkeypatch.setattr(env.robot, "get_links_quat", lambda links: quat if links == [env.torso] else get_quat(links))
    monkeypatch.setattr(env.robot, "get_links_vel", lambda links: velocity if len(links) == 3 else get_vel(links))
    action = torch.zeros_like(env.previous_action)

    _, _, _, extras = env.step(action)
    assert env.quiet_steps.tolist() == [1, 1]
    assert extras["log"]["/reward/settling"].item() == pytest.approx(0.25 + 0.25 / 60)

    env.quiet_steps.fill_(59)
    _, _, _, extras = env.step(action)
    assert extras["log"]["/reward/settling"].item() == pytest.approx(0.5)
    assert extras["log"]["/settling/full_quiet_window_fraction"].item() == 1.0

    velocity[0, 0, 0] = 0.1
    env.step(action)
    assert env.quiet_steps.tolist() == [0, 60]
    velocity.zero_()
    env.step(action)
    env._reset(torch.tensor([1], device=env.device))
    assert env.quiet_steps.tolist() == [1, 0]

    env.episode_length_buf[1] = env.max_episode_length - 1
    obs, _, done, extras = env.step(action, collect_trace=True)
    assert done.tolist() == [False, True]
    assert extras["standing_trace"]["left_foot_contact"].tolist() == [True, True]
    assert extras["standing_trace"]["training_quiet"].tolist() == [True, True]
    assert obs["actor"][1, -len(env.feet):].sum().item() == 0


def test_perturbed_reset_clearance_and_domain_isolation(genesis_cpu, monkeypatch):
    import torch

    from physical_actors.envs.standing import StandingEnv
    from physical_actors.tasks.standing import START_STAGES

    cfg = StandingConfig(num_envs=8, episode_seconds=20, perturbed_starts=True,
                         domain_randomization=True, observation_noise=True, horizontal_speed_penalty=2.0,
                         settling_reward_weight=0.5)
    env = StandingEnv(cfg)
    ids = torch.tensor([1, 3, 7], device=env.device)
    other = torch.tensor([0, 2, 4, 5, 6], device=env.device)
    assert env.contract["contract_version"] == 2
    assert env.contract["task"]["horizontal_speed_penalty"] == 2.0
    assert env.contract["reward_weights"]["pelvis_horizontal_speed"] == -2.0
    assert env.contract["task"]["settling_reward_weight"] == 0.5
    assert "nominal_start_fraction" not in env.contract["task"]
    assert "settling_window_s" not in env.contract["task"]
    assert env.contract["reward_weights"]["settling"] == 0.5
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
    _, _, _, extras = env.step(actions, collect_metrics=True)
    torch.testing.assert_close(extras["log"]["/reward/pelvis_horizontal_speed"],
                               -2.0 * extras["standing_metrics"]["pelvis_horizontal_speed_mps"].mean())
    assert 0 <= extras["log"]["/reward/settling"] <= 0.5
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


def test_mixed_starts_keep_nominal_pose_and_zero_velocity_with_randomized_domain(genesis_cpu):
    import torch

    from physical_actors.envs.standing import StandingEnv

    cfg = StandingConfig(num_envs=2, perturbed_starts=True, domain_randomization=True, nominal_start_fraction=0.25)
    seeds = [1_000_000, 1_000_004]
    env = StandingEnv(cfg, initial_yaw=[0.7, -0.4], trial_seeds=seeds, trial_count=2)
    assert env.contract["task"]["nominal_start_fraction"] == 0.25
    pose = env.robot.get_qpos().clone()
    velocity = env.robot.get_dofs_velocity().clone()
    domain = env.domain.clone()
    expected = env.reset_qpos.clone()
    expected[3:7] = expected.new_tensor([math.cos(0.2), 0, 0, -math.sin(0.2)])
    torch.testing.assert_close(pose[1], expected)
    assert torch.count_nonzero(velocity[1]) == 0
    assert torch.count_nonzero(velocity[0, env.root_dofs]) > 0
    assert not torch.equal(pose[0, env.joint_qpos], env.neutral)
    assert domain[1, 1].item() != 1

    env.previous_action.fill_(0.4)
    env._reset(torch.tensor([0], device=env.device), yaw=torch.tensor([-0.4], device=env.device),
               trial_seeds=[seeds[1]])
    torch.testing.assert_close(env.robot.get_qpos(), expected.expand_as(pose))
    assert torch.count_nonzero(env.robot.get_dofs_velocity()) == 0
    torch.testing.assert_close(env.domain, domain[1].expand_as(domain))
    assert torch.count_nonzero(env.previous_action[0]) == 0
    assert torch.all(env.previous_action[1] == 0.4)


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
    qpos[:, 0] = 4
    env.robot.set_qpos(qpos, envs_idx=[1], zero_velocity=True)
    env.episode_length_buf[:2] = env.max_episode_length - 1
    new_obs, rewards, done, extras = env.step(actions, collect_metrics=True, collect_foot_positions=True)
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
    assert (extras["foot_xy"][1, :, 0] > 3).all()
    assert (env.robot.get_links_pos(env.feet)[1, :, 0].abs() < 1).all()
    assert torch.equal(first_obs["actor"], first_snapshot["actor"])
    assert torch.equal(first_obs["critic_extra"], first_snapshot["critic_extra"])
    # The surviving environment has had time to land under gravity.
    for _ in range(2):
        new_obs, _, _, _ = env.step(torch.zeros_like(actions))
    assert new_obs["actor"][2, -2:].tolist() == [1.0, 1.0]


def test_sampled_replay_reports_nan_standard_deviation_as_invalid_action(genesis_cpu):
    import torch
    from rsl_rl.models import MLPModel

    from physical_actors.envs.standing import StandingEnv
    from physical_actors.eval.standing import _rollout, _sampled_policy, scenarios

    env = StandingEnv(StandingConfig(num_envs=2, episode_seconds=0.05))
    obs = env.get_observations()
    actor = MLPModel(obs, {"actor": ["actor"]}, "actor", env.num_actions, hidden_dims=[4],
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.6}).eval()
    with torch.no_grad():
        actor.distribution.std_param[0] = torch.nan
        assert actor(obs).isfinite().all()
    policy = _sampled_policy(actor, env.device, seed=31)
    rows = _rollout(env, policy, scenarios("val", 2))
    assert [row["outcome"] for row in rows] == ["invalid_action", "invalid_action"]
    assert [row["measured_steps"] for row in rows] == [0, 0]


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
