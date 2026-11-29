from copy import deepcopy
import json
import os

import pytest

from physical_actors.eval.standing import METRICS, _rollout, check_contract, scenarios
from physical_actors.train.standing import _resolve_seed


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


def test_evaluation_can_change_batch_size_and_duration_but_not_joint_order():
    recorded = {"task": {"num_envs": 64, "episode_seconds": 0.25}, "joints": [{"name": "a"}, {"name": "b"}]}
    current = deepcopy(recorded)
    current["task"].update(num_envs=1000, episode_seconds=10)
    check_contract(current, recorded)
    current["joints"].reverse()
    with pytest.raises(ValueError, match="checkpoint"):
        check_contract(current, recorded)


def test_scenario_override_preserves_actor_action_contract():
    nominal = {"contract_version": 1, "task": {"num_envs": 64, "episode_seconds": 20},
               "obs_critic_extra": [], "noise": False, "action": {"mode": "symmetric"}}
    varied = deepcopy(nominal)
    varied.update(contract_version=2, noise={"contact_flip_probability": 0.01},
                  obs_critic_extra=[["friction", 1, "environment", "unitless", 1]])
    varied["task"].update(perturbed_starts=True, observation_noise=True, domain_randomization=True)
    check_contract(nominal, varied, scenario_override=True)
    with pytest.raises(ValueError, match="checkpoint"):
        check_contract(nominal, varied)
    varied["action"]["mode"] = "directional"
    with pytest.raises(ValueError, match="checkpoint"):
        check_contract(nominal, varied, scenario_override=True)


def test_rollout_excludes_steps_after_first_termination():
    torch = pytest.importorskip("torch")

    class StubEnv:
        device = "cpu"
        num_envs = 2
        max_episode_length = 2
        dt = 0.5
        previous_action = torch.zeros((2, 1))
        step_index = 0

        def get_observations(self):
            return None

        def step(self, _actions, *, collect_metrics):
            assert collect_metrics
            self.step_index += 1
            timeout = torch.tensor([False, self.step_index == 2])
            sample = {key: torch.tensor([float(self.step_index), 1.0]) for key in METRICS}
            sample.update(simulation_fault=torch.zeros(2, dtype=torch.bool),
                          pelvis_xy_m=torch.zeros((2, 2)),
                          invalid_action=torch.zeros(2, dtype=torch.bool))
            return None, None, torch.tensor([True, bool(timeout[1])]), {
                "time_outs": timeout, "standing_metrics": sample,
            }

    failed, survived = _rollout(StubEnv(), None, scenarios("val", 2))
    assert (failed["outcome"], failed["duration_seconds"], failed["tilt_deg"], failed["foot_slip_m"]) == (
        "fell", 0.5, 1.0, 1.0,
    )
    assert (survived["outcome"], survived["duration_seconds"], survived["tilt_deg"], survived["foot_slip_m"]) == (
        "survived", 1.0, 1.0, 2.0,
    )
