import argparse
from contextlib import nullcontext
import json
import os
import sys
from types import SimpleNamespace

import pytest

from physical_actors.eval.standing import evaluate, scenarios, standing_session, standing_trial
from physical_actors.view import scene
from physical_actors.view import scenarios as playback
from physical_actors.view.scene import ScenePlayer, _launch_inputs


def test_report_task_recognizes_paired_handoff_reports():
    assert playback.report_task({"cases": [], "post_handoff_seconds": 7, "checkpoints": {}}) == "handoff"
    assert playback.report_task({"cases": [], "post_handoff_seconds": 7}) == "fall"
    assert playback._fall_leg_gain("soft-legs", None, {"soft_leg_gain": 0.25}) == 0.25


@pytest.mark.parametrize(("argv", "task"), [
    (["--task", "push", "--scenario", "off-balance", "--direction", "back"], "push"),
    (["--task", "locomotion", "--scenario", "zero-command"], "locomotion"),
    (["--task", "step-stop", "--scenario", "zero-cue", "--steps", "2"], "step-stop"),
    (["--task", "get-up", "--scenario", "supine", "--index", "0"], "get-up"),
    ([], "fall"),
])
def test_scene_dispatches_task_and_legacy_fall_report(monkeypatch, tmp_path, argv, task):
    if not argv:
        report = tmp_path / "fall.json"
        report.write_text(json.dumps({"cases": [], "post_handoff_seconds": 6}), encoding="utf-8")
        argv = ["--report", str(report), "--checkpoint", "relocated.pt"]
    monkeypatch.setattr("sys.argv", ["scene", *argv])
    launched = []
    monkeypatch.setattr(scene, "_play", lambda args, report, inputs: launched.append(args.task))
    scene.main()
    assert launched == [task]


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


def test_fall_report_uses_embedded_poses_and_labels_selected_gain(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from physical_actors import checkpoints

    pose = [0, 0, 0.8, 1, 0, 0, 0, 0]
    kick = [-1.4, 0, 0]
    missing = tmp_path / "walking.npz"
    report = dict(reference=str(missing), checkpoint="model.pt", rig_sha256="rig", physics_dt_s=1 / 120,
                  post_handoff_seconds=6, cases=[dict(frame=1, kick_direction="left", kick_delta_v_mps=1.4,
                                                      passive_steps=6, reset_qpos=pose, kick_world_delta_v_mps=kick)],
                  leg_gain_ablation={"gain_scales": {"low": 0.25, "high": 0.75}})
    args = SimpleNamespace(reference=None, controller="soft-legs", leg_gain=None, checkpoint=None,
                           frame=None, direction=None, strength=None, passive_steps=None, pilot_split=None,
                           episode_seconds=None, index=None, backend="cpu")
    env = SimpleNamespace(cfg=SimpleNamespace(forward_commands=False, physics_dt=1 / 120),
                          contract={"solver_substeps": 1, "mjcf_sha256": "rig"},
                          neutral=torch.zeros(1), reset_qpos=torch.zeros(8), dt=1 / 60,
                          low=torch.tensor([-1.0]), high=torch.tensor([1.0]))
    monkeypatch.setitem(sys.modules, "physical_actors.envs.fall", SimpleNamespace(screened_poses=None))
    monkeypatch.setattr(checkpoints, "load_checkpoint", lambda _: SimpleNamespace(contract={}))
    monkeypatch.setattr(playback, "standing_session", lambda *_args, **_kwargs: nullcontext((env, None, "model.pt")))
    resets = []
    monkeypatch.setattr(playback.fall, "reset_fall", lambda _, p, k, n: resets.append((p, k, n)))
    gains = []

    def replay(*_args, leg_gain_scales, **_kwargs):
        gains.extend(leg_gain_scales)
        return iter(())

    labels = []
    monkeypatch.setattr(playback.fall, "fall_steps", replay)
    with pytest.raises(ValueError, match=r"--leg-gain.*0\.25, 0\.75"):
        playback.play_fall(args, report, None, None)
    args.leg_gain = 0.75
    playback.play_fall(args, report, None, lambda _, __, label, ___: labels.append(label))
    p, k, n = resets[0]
    torch.testing.assert_close(p, torch.tensor([pose]))
    torch.testing.assert_close(k, torch.tensor([kick]))
    assert n == 1 and gains == [0.75] and labels == ["soft-legs (leg gain 0.75)"]
    args.reference = missing
    with pytest.raises(FileNotFoundError):
        playback.play_fall(args, report, None, None)


def test_handoff_viewer_replays_action_prefix(monkeypatch):
    torch = pytest.importorskip("torch")
    from physical_actors import checkpoints
    from physical_actors.eval.handoff_actions import prefix

    pose = [0, 0, 0.8, 1, 0, 0, 0, 0]
    case = dict(family="reach", drive_steps=20, target_offsets_rad={}, passive_steps=2,
                reset_qpos=pose, kick_world_delta_v_mps=[0, 0, 0])
    report = dict(checkpoints={"policy": {"path": "model.pt"}}, rig_sha256="rig", physics_dt_s=1 / 120,
                  post_handoff_seconds=6, settle_steps=12, ramp_steps=40, cases=[case])
    args = SimpleNamespace(task="handoff", reference=None, controller="policy", leg_gain=None, checkpoint=None,
                           frame=None, direction=None, strength=None, passive_steps=None, pilot_split=None,
                           episode_seconds=None, index=None, backend="cpu")
    env = SimpleNamespace(cfg=SimpleNamespace(forward_commands=False, physics_dt=1 / 120),
                          contract={"solver_substeps": 1, "mjcf_sha256": "rig"},
                          neutral=torch.zeros(1), reset_qpos=torch.zeros(8), dt=1 / 60,
                          low=torch.tensor([-1.0]), high=torch.tensor([1.0]))
    monkeypatch.setattr(checkpoints, "load_checkpoint", lambda _: SimpleNamespace(contract={}))
    monkeypatch.setattr(playback, "standing_session", lambda *_args, **_kwargs: nullcontext((env, None, "model")))
    monkeypatch.setattr(playback.fall, "reset_fall", lambda *_args: None)
    prepared = []
    monkeypatch.setattr(playback.fall, "fall_steps", lambda *_args, **kwargs: prepared.append(kwargs["prepare_passive"]) or iter(()))
    playback.play_fall(args, report, None, lambda *_args: None)
    assert prepared[0].func is prefix and prepared[0].keywords["cases"] == [case]


def test_locomotion_viewer_accepts_standing_baseline(monkeypatch):
    pytest.importorskip("torch")
    replayed = []
    env = SimpleNamespace(cfg=SimpleNamespace(forward_commands=False), dt=1 / 60, max_episode_length=600,
                          restart_trial=lambda *trial: replayed.append(trial))
    monkeypatch.setattr(playback, "standing_session", lambda *_args, **_kwargs: nullcontext((env, None, "standing.pt")))
    args = SimpleNamespace(task="locomotion", checkpoint="standing.pt", scenario="forward", split="val", seed=None,
                           start_stage=None, episode_seconds=None, speed=0.3, backend="cpu")
    labels = []
    playback.play_command_task(args, None, lambda player, *_: labels.append(player.status()))
    assert replayed == [standing_trial(1_000_000)]
    assert "standing baseline (no command)" in labels[0]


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
