from contextlib import nullcontext
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from physical_actors.refs.fallen import POSTURES, _drop_sources, _fall_sources, load_bank, posture_codes


def test_fallen_posture_requires_matching_chest_and_pelvis():
    torch = pytest.importorskip("torch")
    axes = torch.tensor([[0., -1., 0.], [0., 1., 0.], [1., 0., 0.], [-1., 0., 0.], [0., 0., 1.]])
    assert posture_codes(axes, axes).tolist() == [0, 1, 2, 2, -1]
    assert posture_codes(axes, axes.roll(2, 0)).tolist() == [-1] * 5


def test_walking_sources_pair_controls_within_each_split_and_keep_frames_disjoint():
    torch = pytest.importorskip("torch")
    bank = torch.arange(36).reshape(-1, 1).float()
    seen = set()
    for split in ("train", "val", "test"):
        poses, kicks, frames, handoff, gain = _fall_sources(list(range(36)), bank, split)
        assert not seen.intersection(frames)
        seen.update(frames)
        assert torch.equal(poses[::2], poses[1::2])
        assert torch.equal(kicks[::2], kicks[1::2])
        assert np.array_equal(handoff[::2], handoff[1::2])
        assert (gain[::2] == 0).all() and (gain[1::2] == 0.75).all()


def test_drop_sampling_aims_at_the_posture_with_an_unfilled_quota():
    torch = pytest.importorskip("torch")
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    env = SimpleNamespace(reset_qpos=torch.zeros(8), low=torch.tensor([-1.0]),
                          high=torch.tensor([1.0]), num_actions=1)
    rng = np.random.default_rng(42)
    for missing, axis, sign in (([1, 0, 0], 1, -1), ([0, 1, 0], 1, 1), ([0, 0, 1], 0, None)):
        poses, _ = _drop_sources(env, rng, 64, missing)
        components = rotation.from_quat(poses[:, [4, 5, 6, 3]].numpy()).as_matrix()[:, 2, axis]
        assert ((components * sign if sign is not None else np.abs(components)) > 0.8).all()


def test_fallen_loader_checks_split_integrity_and_rig(tmp_path):
    qpos = np.tile([0, 0, 0.2, 1, 0, 0, 0, 0], (3, 1))
    path = tmp_path / "val.npz"
    np.savez(path, qpos=qpos, posture=np.arange(3), walking_frame=[4, -1, -1])
    metadata = {"schema": 1, "rig_sha256": "active", "joint_names": ["hinge"], "postures": POSTURES,
                "splits": {"val": {"sha256": sha256(path.read_bytes()).hexdigest(),
                                   "counts": dict.fromkeys(POSTURES, 1), "walking_falls": 1, "relaxed_drops": 2}}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(metadata), encoding="utf-8")
    original_digest = sha256(manifest.read_bytes()).hexdigest()
    contract = {"mjcf_sha256": "active", "joints": [{"name": "hinge", "limits": [-1, 1]}]}
    poses, codes = load_bank(tmp_path, "val", contract)
    np.testing.assert_array_equal(poses, qpos)
    np.testing.assert_array_equal(codes, [0, 1, 2])
    _, _, frames = load_bank(tmp_path, "val", contract, include_sources=True, expected_manifest_sha256=original_digest)
    np.testing.assert_array_equal(frames, [4, -1, -1])
    with pytest.raises(ValueError, match="active rig"):
        load_bank(tmp_path, "val", {**contract, "mjcf_sha256": "other"})
    replacement = qpos.copy()
    replacement[:, 2] += 0.1
    np.savez(path, qpos=replacement, posture=np.arange(3), walking_frame=[4, -1, -1])
    metadata["splits"]["val"]["sha256"] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(metadata), encoding="utf-8")
    np.testing.assert_array_equal(load_bank(tmp_path, "val", contract)[0], replacement)
    with pytest.raises(ValueError, match="bank manifest does not match the report"):
        load_bank(tmp_path, "val", contract, expected_manifest_sha256=original_digest)
    np.savez(path, qpos=qpos[:1], posture=np.zeros(1, dtype=int))
    with pytest.raises(ValueError, match="manifest"):
        load_bank(tmp_path, "val", contract)


def test_fallen_bank_failure_leaves_destination_available_for_retry(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from physical_actors.refs import fallen

    reference = tmp_path / "walking.npz"
    reference.touch()
    output = tmp_path / "settled"
    env = SimpleNamespace(
        contract={"mjcf_sha256": "rig", "joints": []}, dofs=[], kp=torch.empty(0), kd=torch.empty(0),
        robot=SimpleNamespace(set_dofs_kp=lambda *_: None, set_dofs_kv=lambda *_: None),
        cfg=SimpleNamespace(physics_dt=1 / 120),
    )
    monkeypatch.setitem(sys.modules, "physical_actors.envs.standing", SimpleNamespace(StandingEnv=lambda *_, **__: env))
    monkeypatch.setitem(sys.modules, "physical_actors.envs.fall", SimpleNamespace(screened_poses=lambda *_: ([], None)))
    monkeypatch.setattr(fallen, "genesis_session", lambda _: nullcontext(SimpleNamespace(backend=SimpleNamespace(name="cpu"))))
    monkeypatch.setattr(fallen, "FallenScreen", lambda env: env)
    monkeypatch.setattr(fallen, "version", lambda _: "test")
    fail = True

    def generate_split(_screen, _frames, _bank, split, _quota, _rng, _seen, staged):
        assert not output.exists()
        if fail and split == "val":
            raise RuntimeError("interrupted split")
        (staged / f"{split}.npz").touch()
        return {"counts": dict.fromkeys(POSTURES, 1)}

    monkeypatch.setattr(fallen, "_generate_split", generate_split)
    quotas = dict.fromkeys(fallen.QUOTAS, 1)
    with pytest.raises(RuntimeError, match="interrupted split"):
        fallen.generate(reference, output, batch=2, quotas=quotas)
    assert set(tmp_path.iterdir()) == {reference}

    fail = False
    fallen.generate(reference, output, batch=2, quotas=quotas)
    assert {path.name for path in output.iterdir()} == {"train.npz", "val.npz", "test.npz", "manifest.json"}
    with pytest.raises(FileExistsError):
        fallen.generate(reference, output, batch=2, quotas=quotas)
