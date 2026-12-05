import numpy as np
import pytest

from physical_actors.eval.get_up import select_rows
from physical_actors.refs.get_up import load_resets, screen
from physical_actors.tasks.get_up import standing_gate, torso_progress, update_hold
from physical_actors.tasks.standing import StandingConfig


def test_standing_hold_requires_consecutive_supported_samples():
    torch = pytest.importorskip("torch")
    zero = torch.zeros(5)
    feet = torch.tensor([[True, True]] * 4 + [[True, False]])
    contact = torch.tensor([False, True, False, False, False])
    tilt = zero.clone()
    tilt[2] = 0.2
    height_error = zero.clone()
    height_error[3] = 0.2
    good = standing_gate(tilt, height_error, zero, feet, contact)
    assert good.tolist() == [True, False, False, False, False]

    streak = torch.zeros(5, dtype=torch.long)
    for standing in (good, good, ~good, good, good):
        streak, success = update_hold(streak, standing, 3)
        assert not success.any()
    streak, success = update_hold(streak, good, 3)
    assert success.tolist() == good.tolist()
    assert streak.tolist() == [3, 0, 0, 0, 0]
    streak, success = update_hold(streak, good, 3)
    assert streak.tolist() == [3, 0, 0, 0, 0]
    assert not success.any()


def test_torso_progress_is_bounded_and_loses_reward_when_actor_falls_back():
    torch = pytest.importorskip("torch")
    start = torch.tensor([0.3, 0.4, 0.5])
    nominal = 0.9
    standing = torso_progress(torch.tensor([0.92, 0.92, 0.92]), start, nominal)
    fallen = torso_progress(start - 0.1, start, nominal)
    torch.testing.assert_close(standing, torch.ones_like(start))
    torch.testing.assert_close(fallen, torch.zeros_like(start))
    assert ((fallen - standing) < 0).all()


def test_paired_trial_sampling_balances_postures_and_keeps_walking_sources():
    postures = np.repeat(np.arange(3), 5)
    frames = np.array([3, -1, -1, -1, -1] * 3)
    rows = select_rows(postures, frames, 4, 907)
    assert rows == select_rows(postures, frames, 4, 907)
    assert len(set(rows)) == 12
    assert np.bincount(postures[rows]).tolist() == [4, 4, 4]
    assert sum(frames[rows] >= 0) == 3


def test_clip_reset_loader_rejects_wrong_joint_order_and_invalid_poses(tmp_path):
    path = tmp_path / "resets.npz"
    joints = [{"name": "left", "limits": [-1, 1]}, {"name": "right", "limits": [-1, 1]}]
    contract = {"mjcf_sha256": "active", "joints": joints}
    poses = np.tile([0., 0, 0.9, 1, 0, 0, 0, 0, 0], (2, 1))

    def save(names, frames):
        np.savez(path, poses=poses, frames=frames, rig_sha256="active", joint_names=names)

    names = ["left", "right"]
    save(names, [98, 102])
    np.testing.assert_array_equal(load_resets(path, contract), poses)
    save(names[::-1], [98, 102])
    with pytest.raises(ValueError, match="rig or ordering"):
        load_resets(path, contract)
    save(names, [102, 98])
    with pytest.raises(ValueError, match="invalid get-up clip"):
        load_resets(path, contract)
    poses[0, -1] = 2
    save(names, [98, 102])
    with pytest.raises(ValueError, match="invalid get-up clip"):
        load_resets(path, contract)


def test_clip_curriculum_rejects_budgets_that_can_skip_a_phase(tmp_path):
    pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")
    from physical_actors.envs.get_up import GetUpEnv

    cfg = StandingConfig(episode_seconds=12)
    for steps in (480, 2159):
        with pytest.raises(ValueError, match=r"2160 control steps \(720 per phase\)"):
            GetUpEnv(cfg, tmp_path, split="train", seed=1, clip_resets=tmp_path / "resets.npz",
                     curriculum_steps=steps)


def test_screen_refuses_to_replace_an_existing_archive(tmp_path):
    output = tmp_path / "screen"
    output.mkdir()
    archive = output / "resets.npz"
    report = output / "screen.json"
    archive.write_bytes(b"existing archive")
    report.write_text("existing report", encoding="utf-8")

    with pytest.raises(FileExistsError):
        screen(tmp_path / "unused-source.json", output, backend="cpu")
    assert archive.read_bytes() == b"existing archive"
    assert report.read_text(encoding="utf-8") == "existing report"
