from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
import os
from types import SimpleNamespace

import pytest

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.checkpoints import encode_contract
from physical_actors.eval.standing import (
    FOOT_POSITION_COLUMNS, METRICS, TRACE_COLUMNS, _rollout, _sampled_policy, check_contract, scenarios,
)
from physical_actors.tasks.standing import LEGACY_SETTLING_RAMP
from physical_actors.train import standing as training
from physical_actors.train.standing import _rescale_action_std, _resolve_seed, _resume_contract_hashes


def test_standing_stage_validation_accepts_eighty_percent_and_rejects_integrity_failures(monkeypatch):
    counts = {"simulation_fault": 0, "invalid_action": 0}
    standing = {"survival_fraction": 0.80, "counts": counts,
                "episode_means": {"tilt_deg": 1.0, "saturated_fraction": 0.0}}
    kick = {"recovery_fraction": 0.80, "counts": counts.copy()}
    monkeypatch.setattr(training, "_validation_report",
                        lambda checkpoint, backend, duration, scenario: kick if scenario == "kick" else standing)
    assert training._validate(None, "cpu", 10)
    assert training._validate(None, "cpu", 20, perturbed=True)
    kick["recovery_fraction"] = 0.799
    assert not training._validate(None, "cpu", 20, perturbed=True)
    kick["recovery_fraction"] = 0.80
    kick["counts"]["invalid_action"] = 1
    assert not training._validate(None, "cpu", 20, perturbed=True)
    standing["survival_fraction"] = 0.799
    assert not training._validate(None, "cpu", 10)


def test_validation_and_test_use_fixed_disjoint_scenarios():
    validation = scenarios("val", 12)
    test = scenarios("test", 12)
    assert validation[:4] == scenarios("val", 4)
    assert set(dict(validation)).isdisjoint(dict(test))
    assert set(dict(validation).values()).isdisjoint(dict(test).values())


def test_varied_trials_match_across_evaluation_batch_sizes(monkeypatch, tmp_path):
    import physical_actors.eval.standing as evaluation

    pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    torch = pytest.importorskip("torch")
    for variable, directory in (("NUMBA_CACHE_DIR", "numba"), ("QD_OFFLINE_CACHE_FILE_PATH", "qd")):
        if variable not in os.environ:
            monkeypatch.setenv(variable, str(tmp_path / directory))
    observations = []
    rollout = evaluation._rollout

    def capture(env, *args, **kwargs):
        observations.append(env.get_observations()["actor"].clone())
        return rollout(env, *args, **kwargs)

    monkeypatch.setattr(evaluation, "_rollout", capture)
    short = evaluation.evaluate(scenario="varied", episodes=4, episode_seconds=0.02)
    long = evaluation.evaluate(scenario="varied", episodes=8, episode_seconds=0.02)
    assert short["trial_sampling"] == long["trial_sampling"] == "per_trial_v2"
    for left, right in zip(short["episodes"], long["episodes"][:4], strict=True):
        for key in ("seed", "start_yaw_rad", "initial_qpos", "initial_dof_velocity", "domain"):
            assert left[key] == right[key]
    torch.testing.assert_close(observations[0], observations[1][:4], rtol=0, atol=0)


def test_p1b_resume_seed_comes_from_checkpoint_or_legacy_run(tmp_path):
    checkpoint = tmp_path / "model_50.pt"
    identity = {"contract_sha256": "example"}
    legacy = {"identity": identity}
    current = {"identity": {**identity, "pose_bank_seed": 29}}
    assert _resolve_seed(None, True, checkpoint, current) == 29
    with pytest.raises(ValueError, match="original pose-bank seed 29"):
        _resolve_seed(0, True, checkpoint, current)
    with pytest.raises(ValueError, match="original run.json"):
        _resolve_seed(None, True, checkpoint, legacy)
    run = tmp_path / "run.json"
    run.write_text(json.dumps({**identity, "seed": 29}), encoding="utf-8")
    assert _resolve_seed(None, True, checkpoint, legacy) == 29
    run.write_text(json.dumps({"contract_sha256": "different", "seed": 29}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        _resolve_seed(None, True, checkpoint, legacy)


def test_resume_action_std_scales_effective_values_and_preserves_gradients():
    torch = pytest.importorskip("torch")
    distributions = pytest.importorskip("rsl_rl.modules.distribution")
    gaussian = distributions.GaussianDistribution(2, init_std=0.6, std_range=(1e-6, 2.0))
    parameter = gaussian.std_param
    with torch.no_grad():
        parameter[1] = 3.0
    saved = parameter.detach().clone()
    with pytest.raises(ValueError, match="scaled action standard deviations"):
        _rescale_action_std(gaussian, 1e-7)
    assert torch.equal(parameter, saved)

    _rescale_action_std(gaussian, 0.5)
    assert gaussian.std_param is parameter
    gaussian.update(torch.zeros(1, 2))
    torch.testing.assert_close(gaussian.std, torch.tensor([[0.3, 1.0]]))
    gaussian.std.sum().backward()
    torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))


def test_evaluation_can_change_batch_size_and_duration_but_not_joint_order():
    recorded = {"task": {"num_envs": 64, "episode_seconds": 0.25}, "joints": [{"name": "a"}, {"name": "b"}]}
    current = deepcopy(recorded)
    current["task"].update(num_envs=1000, episode_seconds=10)
    check_contract(current, recorded)
    current["joints"].reverse()
    with pytest.raises(ValueError, match="checkpoint"):
        check_contract(current, recorded)


def test_amp_contract_accepts_early_directional_checkpoints():
    current = {
        "actor": AMP_RIG,
        "action": {"mode": "directional_offset_from_neutral", "positive_scale_rad": [0.4]},
        "task": {"num_envs": 64, "episode_seconds": 10, "directional_action_scale": True},
    }
    recorded = deepcopy(current)
    recorded["task"]["directional_action_scale"] = False
    check_contract(current, recorded)
    assert _resume_contract_hashes(current, add_settling_reward=False) == {
        sha256(encode_contract(item)).hexdigest() for item in (current, recorded)
    }
    recorded["action"]["positive_scale_rad"] = [0.2]
    with pytest.raises(ValueError, match="checkpoint"):
        check_contract(current, recorded)


def test_push_schedule_is_part_of_resume_but_evaluation_controls_pushes():
    current = {"task": {"num_envs": 64, "episode_seconds": 20}}
    recorded = {"task": {**current["task"], "push_schedule": {"time_s": [3.0, 8.0]}}}
    check_contract(current, recorded)
    assert _resume_contract_hashes(current, add_settling_reward=False).isdisjoint(
        _resume_contract_hashes(recorded, add_settling_reward=False)
    )
    saved = {"identity": {"push_seed": 29}}
    assert _resolve_seed(None, False, None, saved, pushed=True) == 29
    with pytest.raises(ValueError, match="original run seed"):
        _resolve_seed(0, False, None, saved, pushed=True)


def test_scenario_override_preserves_actor_action_contract():
    nominal = {"contract_version": 1, "task": {"num_envs": 64, "episode_seconds": 20},
               "obs_critic_extra": [], "noise": False, "action": {"mode": "symmetric"}}
    varied = deepcopy(nominal)
    varied.update(contract_version=2, noise={"contact_flip_probability": 0.01},
                  obs_critic_extra=[["friction", 1, "environment", "unitless", 1]])
    varied["task"].update(perturbed_starts=True, observation_noise=True, domain_randomization=True,
                          nominal_start_fraction=0.25)
    check_contract(nominal, varied, scenario_override=True)
    with pytest.raises(ValueError, match="checkpoint"):
        check_contract(nominal, varied)
    varied["action"]["mode"] = "directional"
    with pytest.raises(ValueError, match="checkpoint"):
        check_contract(nominal, varied, scenario_override=True)


@pytest.mark.parametrize("kick", [False, True])
def test_rollout_excludes_steps_after_first_termination(monkeypatch, tmp_path, kick):
    import physical_actors.eval.standing as evaluation

    torch = pytest.importorskip("torch")
    if kick:
        if "NUMBA_CACHE_DIR" not in os.environ:
            monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
        pytest.importorskip("genesis")
        monkeypatch.setattr(evaluation, "KICK_TIME_S", 0.5)

    class StubEnv:
        device = "cpu"
        num_envs = 2
        n_links = 1
        max_episode_length = 3
        dt = 0.5
        cfg = SimpleNamespace(physics_dt=0.5)
        robot = SimpleNamespace(links=(), get_links_mass=lambda: torch.ones(2))
        previous_action = torch.zeros((2, 1))
        step_index = 0

        def get_observations(self):
            return None

        def step(self, _actions, *, collect_metrics):
            assert collect_metrics
            self.step_index += 1
            timeout = torch.tensor([False, self.step_index == 3])
            sample = {key: torch.tensor([float(self.step_index), 1.0]) for key in METRICS}
            sample.update(simulation_fault=torch.zeros(2, dtype=torch.bool),
                          pelvis_xy_m=torch.zeros((2, 2)),
                          pelvis_horizontal_speed_mps=torch.tensor([1.0, (0.8, 0.12, 0.05)[self.step_index - 1]]),
                          invalid_action=torch.zeros(2, dtype=torch.bool))
            return None, None, torch.tensor([True, bool(timeout[1])]), {
                "time_outs": timeout, "standing_metrics": sample,
            }

    failed, survived = _rollout(StubEnv(), None, scenarios("val", 2), kick=kick)
    assert (failed["outcome"], failed["duration_seconds"], failed["tilt_deg"], failed["foot_slip_m"]) == (
        "fell", 0.5, 1.0, 1.0,
    )
    assert (survived["outcome"], survived["duration_seconds"], survived["tilt_deg"], survived["foot_slip_m"]) == (
        "survived", 1.5, 1.0, 3.0,
    )
    if kick:
        assert failed["final_window_peak_pelvis_horizontal_speed_mps"] is None
        assert survived["final_window_peak_tilt_deg"] == 1.0
        assert survived["final_window_peak_pelvis_horizontal_speed_mps"] == pytest.approx(0.12)
        assert not survived["recovered"]


@pytest.mark.parametrize("final_contact", [True, False])
def test_kick_settling_tracks_only_consecutive_post_kick_samples(monkeypatch, tmp_path, final_contact):
    import physical_actors.eval.standing as evaluation

    torch = pytest.importorskip("torch")
    if "NUMBA_CACHE_DIR" not in os.environ:
        monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    pytest.importorskip("genesis")
    monkeypatch.setattr(evaluation, "KICK_TIME_S", 0.5)

    class StubEnv:
        device = "cpu"
        num_envs = 3
        n_links = 1
        max_episode_length = 8
        dt = 0.5
        cfg = SimpleNamespace(physics_dt=0.5)
        robot = SimpleNamespace(links=(), get_links_mass=lambda: torch.ones(3))
        previous_action = torch.zeros((3, 1))
        step_index = 0

        def get_observations(self):
            return None

        def step(self, _actions, *, collect_metrics, collect_trace):
            assert collect_metrics
            assert collect_trace
            self.step_index += 1
            timeout = torch.full((3,), self.step_index == 8)
            done = timeout | torch.tensor([False, self.step_index == 4, False])
            sample = {key: torch.zeros(3) for key in METRICS}
            sample.update(simulation_fault=torch.zeros(3, dtype=torch.bool),
                          invalid_action=torch.zeros(3, dtype=torch.bool),
                          pelvis_xy_m=torch.zeros((3, 2)),
                          tilt_deg=torch.tensor([0., 0., 5. if self.step_index >= 3 else 0.]),
                          pelvis_horizontal_speed_mps=torch.tensor([0.1 if self.step_index == 3 else 0., 0., 0.]))
            trace = {"left_foot_contact": torch.tensor([self.step_index != 7 or final_contact, True, True]),
                     "right_foot_contact": torch.zeros(3, dtype=torch.bool)}
            return None, None, done, {"time_outs": timeout, "standing_metrics": sample, "standing_trace": trace}

    sustained, fell, never = _rollout(StubEnv(), None, scenarios("val", 3), kick=True, track_settling=True,
                                      track_support=True)
    assert sustained["first_settled_seconds_after_kick"] == 2.0
    assert sustained["longest_quiet_streak_seconds"] == sustained["final_quiet_streak_seconds"] == 2.5
    assert sustained["recovered"]
    assert sustained["supported_recovery"] is final_contact
    assert not fell["supported_recovery"] and not never["supported_recovery"]
    assert fell["first_settled_seconds_after_kick"] == fell["longest_quiet_streak_seconds"] == 1.0
    assert fell["final_quiet_streak_seconds"] == 0.0
    assert never["first_settled_seconds_after_kick"] is None
    assert never["longest_quiet_streak_seconds"] == 0.5


@pytest.mark.parametrize("track_settling", [False, True])
def test_kick_rejects_horizon_with_too_few_post_kick_control_steps(track_settling):
    pytest.importorskip("torch")
    dt = 0.043
    env = SimpleNamespace(dt=dt, max_episode_length=ceil(3.001 / dt))
    with pytest.raises(ValueError, match="full post-kick recovery window"):
        _rollout(env, None, scenarios("val", 1), kick=True, track_settling=track_settling)


def test_resume_hashes_record_all_sustained_settling_parameters():
    from hashlib import sha256
    from physical_actors.train.standing import _resume_contract_hashes

    plain = {"task": {}, "reward_weights": {}}
    legacy = {"task": {"settling_reward_weight": 0.5, "sustained_settling": True},
              "reward_weights": {"settling": 0.5}}
    current = {**legacy, "task": {**legacy["task"], **LEGACY_SETTLING_RAMP}}

    def digest(contract):
        return sha256((json.dumps(contract, indent=2, sort_keys=True) + "\n").encode()).hexdigest()

    assert _resume_contract_hashes(current, add_settling_reward=False) == {digest(current), digest(legacy)}
    assert _resume_contract_hashes(current, add_settling_reward=True) == {digest(plain)}
    for field in LEGACY_SETTLING_RAMP:
        changed = {**current, "task": {**current["task"], field: 2 * current["task"][field]}}
        assert _resume_contract_hashes(changed, add_settling_reward=False) == {digest(changed)}
        with pytest.raises(ValueError, match="standing contract"):
            check_contract({**current, "task": {"num_envs": 1, "episode_seconds": 20, **current["task"]}},
                           {**changed, "task": {"num_envs": 1, "episode_seconds": 20, **changed["task"]}})


def test_sampled_policy_uses_checkpoint_gaussian_and_ignores_reset_rng():
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("rsl_rl.models")
    tensordict = pytest.importorskip("tensordict")
    obs = tensordict.TensorDict({"actor": torch.zeros(2, 3)}, batch_size=[2])
    actor = models.MLPModel(obs, {"actor": ["actor"]}, "actor", 2, hidden_dims=[4],
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.75}).eval()
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        expected = [actor(obs, stochastic_output=True) for _ in range(3)]
        torch.manual_seed(99)
        global_state = torch.get_rng_state()
        sample = _sampled_policy(actor, "cpu", 31)
        half_scale = _sampled_policy(actor, "cpu", 31, std_scale=0.5)
        mean = actor(obs)
        assert torch.equal(sample(obs), expected[0])
        assert torch.equal(torch.get_rng_state(), global_state)
        torch.testing.assert_close(half_scale(obs) - mean, 0.5 * (expected[0] - mean))
        for reset_draws, actions in zip((17, 5), expected[1:]):
            torch.rand(reset_draws)
            assert torch.equal(sample(obs), actions)


@pytest.mark.parametrize("include_falls", [True, False])
def test_trace_keeps_terminal_state_and_masks_resets(include_falls):
    torch = pytest.importorskip("torch")

    class StubEnv:
        device = "cpu"
        num_envs = 2
        max_episode_length = 2
        dt = 0.5
        root = 0
        robot = SimpleNamespace(get_links_pos=lambda _links: torch.ones((2, 1, 3)))
        previous_action = torch.zeros((2, 2))
        step_index = 0

        def get_observations(self):
            return None

        def step(self, actions, *, collect_metrics, collect_trace, collect_foot_positions):
            assert collect_metrics and collect_trace and collect_foot_positions
            self.step_index += 1
            assert torch.equal(actions[0], torch.tensor([1.5, 0.0]) if self.step_index == 1 else torch.zeros(2))
            sample = {key: torch.zeros(2) for key in METRICS}
            sample.update(pelvis_xy_m=torch.tensor([[4., 5.], [1., 1.]]),
                          pelvis_horizontal_speed_mps=torch.zeros(2),
                          simulation_fault=torch.zeros(2, dtype=torch.bool),
                          invalid_action=torch.zeros(2, dtype=torch.bool))
            detail = {key: torch.zeros(2) for key in TRACE_COLUMNS if key not in sample}
            detail["failed_tilt"] = torch.tensor([True, False])
            timeout = torch.tensor([False, self.step_index == 2])
            return None, None, torch.tensor([True, bool(timeout[1])]), {
                "time_outs": timeout, "standing_metrics": sample, "standing_trace": detail,
                "foot_xy": torch.full((2, 2, 2), float(self.step_index)),
            }

    def policy(_obs):
        return torch.tensor([[1.5, 0.0], [0.0, 0.0]])

    columns = TRACE_COLUMNS + FOOT_POSITION_COLUMNS
    trace = torch.full((2, 2, len(columns)), torch.nan)
    rows = _rollout(StubEnv(), policy, scenarios("val", 2), trace=trace, trace_columns=columns,
                    trace_feet=True, trace_include_falls=include_falls)
    assert [row["outcome"] for row in rows] == ["fell", "survived"]
    if include_falls:
        for column, expected in (("pelvis_displacement_m", 5.0), ("action_clipped_fraction", 0.5), ("failed_tilt", 1.0)):
            assert trace[0, 0, columns.index(column)] == expected
        assert trace[0, 0, -len(FOOT_POSITION_COLUMNS):].tolist() == [1.0] * len(FOOT_POSITION_COLUMNS)
    else:
        assert trace[0, 0].isnan().all()
    assert trace[1, 0].isnan().all()
    assert trace[:, 1].isfinite().all()
    assert trace[1, 1, -len(FOOT_POSITION_COLUMNS):].tolist() == [2.0] * len(FOOT_POSITION_COLUMNS)


def test_failed_checkpoint_save_leaves_previous_state_and_cleans_temp_file(tmp_path, monkeypatch):
    from hashlib import sha256

    torch = pytest.importorskip("torch")
    from physical_actors.checkpoints import encode_contract, load_checkpoint, save_state

    checkpoint = tmp_path / "model.pt"
    contract_path = tmp_path / "contract.json"
    encoded = encode_contract({"actor": "humanoid_v0"})
    contract_path.write_bytes(encoded)
    state = {"iter": 1, "identity": {"contract_sha256": sha256(encoded).hexdigest()}}
    save_state(checkpoint, state)

    def fail(_state, path):
        path.write_bytes(b"partial")
        raise OSError("checkpoint write failed")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="checkpoint write failed"):
        save_state(checkpoint, {**state, "iter": 2})
    assert set(tmp_path.iterdir()) == {checkpoint, contract_path}
    loaded = load_checkpoint(checkpoint)
    assert loaded.state == state
    assert loaded.contract == {"actor": "humanoid_v0"}
    contract_path.write_bytes(encoded + b"\n")
    with pytest.raises(ValueError, match="do not match"):
        load_checkpoint(checkpoint)
