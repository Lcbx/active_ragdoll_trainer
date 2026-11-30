import argparse
import json
import os

import pytest

from physical_actors.eval.standing import evaluate, scenarios, standing_session, standing_trial
from physical_actors.view.scene import ScenePlayer, _launch_inputs


def test_scene_launch_selects_report_trial(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "split": "val",
        "scenario": "kick",
        "policy": "build/standing/model.pt",
        "task": {"episode_seconds": 20.0},
        "action_sample_seed": 12,
        "action_std_scale": 0.5,
        "episodes": [
            {"seed": 1_000_000, "start_yaw_rad": 0.0},
            {"seed": 1_000_001, "start_yaw_rad": 0.25},
        ],
    }), encoding="utf-8")
    args = argparse.Namespace(checkpoint=None, ankle_feedback=False, scenario=None, episode_seconds=None,
                              report=report, seed=1_000_001)
    trial, checkpoint, ankle, scenario, duration, sample_seed, scale, source, start_stage, noise_trial = _launch_inputs(args)
    assert trial == (1_000_001, 0.25)
    assert checkpoint.as_posix() == "build/standing/model.pt" and not ankle
    assert (scenario, duration, sample_seed, scale) == ("kick", 20.0, 12, 0.5)
    assert start_stage is None
    assert noise_trial == (1_000_000, 1)
    assert source == "from val report (1 env)"
    args.seed = 1_000_002
    with pytest.raises(ValueError, match="selected trial seed"):
        _launch_inputs(args)


@pytest.mark.parametrize(("scenario", "duration"), [("varied", 0.06), ("kick", 3.04)])
def test_scene_player_matches_evaluation_and_restarts(monkeypatch, tmp_path, scenario, duration):
    pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    torch = pytest.importorskip("torch")
    for variable, directory in (("NUMBA_CACHE_DIR", "numba"), ("QD_OFFLINE_CACHE_FILE_PATH", "qd")):
        if variable not in os.environ:
            monkeypatch.setenv(variable, str(tmp_path / directory))

    seed = 1_000_000
    expected = evaluate(scenario=scenario, episodes=1, episode_seconds=duration)["episodes"][0]
    with standing_session([standing_trial(seed)], checkpoint=None, ankle_feedback=False, episode_seconds=duration,
                          backend="cpu", scenario=scenario) as (env, policy, *_):
        player = ScenePlayer(env, policy, seed, scenario=scenario)
        assert not player.playing
        initial = env.robot.get_qpos().clone()
        obs = env.get_observations()["actor"].clone()
        player.toggle_play()
        player.single_step()
        assert not player.playing
        assert player.steps == env.episode_length_buf.item() == 1
        player.restart()
        assert player.steps == 0
        torch.testing.assert_close(env.robot.get_qpos(), initial, rtol=0, atol=0)
        torch.testing.assert_close(env.get_observations()["actor"], obs, rtol=0, atol=0)
        for _ in range(env.max_episode_length):
            player.single_step()
        assert player.result == {key: expected[key] for key in player.result}
        assert player.steps == env.episode_length_buf.item() == expected["measured_steps"]
        terminal = env.robot.get_qpos().clone()
        assert not terminal.equal(initial)
        player.toggle_play()
        player.single_step()
        assert not player.playing
        assert env.robot.get_qpos().equal(terminal)
        player.new_trial()
        assert player.seed == seed + 1 and player.steps == 0 and player.result is None


def test_scene_player_preserves_selected_report_rows_observation_noise(monkeypatch, tmp_path):
    pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    torch = pytest.importorskip("torch")
    for variable, directory in (("NUMBA_CACHE_DIR", "numba"), ("QD_OFFLINE_CACHE_FILE_PATH", "qd")):
        if variable not in os.environ:
            monkeypatch.setenv(variable, str(tmp_path / directory))

    trials = scenarios("val", 3)
    options = dict(checkpoint=None, ankle_feedback=False, episode_seconds=0.1, backend="cpu", scenario="varied")
    row = 2

    def noise_draw(env):
        actor = torch.zeros_like(env.get_observations()["actor"])
        return env._with_observation_noise({"actor": actor})["actor"]

    with standing_session(trials, **options) as (env, _, *_):
        expected = env.get_observations()["actor"][row].clone()
        expected_draws = torch.stack([noise_draw(env)[row] for _ in range(3)])

    trial = trials[row]
    noise_trial = trials[0][0], row
    with standing_session([trial], observation_noise_trial=noise_trial, **options) as (env, policy, *_):
        player = ScenePlayer(env, policy, trial[0], scenario="varied", yaw=trial[1],
                             observation_noise_trial=noise_trial)
        for _ in range(2):
            torch.testing.assert_close(env.get_observations()["actor"][0], expected)
            draws = torch.stack([noise_draw(env)[0] for _ in range(3)])
            torch.testing.assert_close(draws, expected_draws, rtol=0, atol=0)
            player.restart()
        player.new_trial()
        assert env.noise_rows == slice(0, 1)
        assert env.noise_rng.initial_seed() == player.seed + 1
