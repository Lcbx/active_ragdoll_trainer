import numpy as np
import pytest

from physical_actors.actors.humanoid.assets import DEFAULT_RESOURCES
from physical_actors.actors.humanoid.rig import export_mjcf, humanoid_v0
from physical_actors.refs.humanoid import ASSET_TO_ACTOR, _foot_report, fit_walking


def test_walk_fit_preserves_baked_motion_inside_physical_limits():
    pytest.importorskip("scipy")
    bodies = humanoid_v0()
    _, joints = export_mjcf(bodies)
    xyz, _, q, _, _, _, clip = fit_walking(
        DEFAULT_RESOURCES / "dummy_rigged.glb", DEFAULT_RESOURCES / "dummy_animations.npz", joints, bodies,
    )
    low, high = np.array([joint["limits"] for joint in joints]).T
    assert q.shape == (36, 26)
    assert clip["fps"] == 30
    assert np.isfinite(q).all() and (q >= low).all() and (q <= high).all()
    np.testing.assert_array_equal(ASSET_TO_ACTOR @ np.array([0, 1, 0]), [0, 0, 1])
    np.testing.assert_array_equal(ASSET_TO_ACTOR @ np.array([0, 0, 1]), [0, 1, 0])
    assert np.linalg.det(ASSET_TO_ACTOR) == pytest.approx(1)
    with np.load(DEFAULT_RESOURCES / "dummy_animations.npz", allow_pickle=False) as archive:
        hips = archive["Walking_hips"].astype(float)
    np.testing.assert_allclose(xyz - xyz[0], 0.1 * (hips - hips[0]) @ ASSET_TO_ACTOR.T, atol=1e-10)


def test_slip_proxy_measures_same_sole_corner_on_consecutive_samples():
    corners = np.zeros((3, 2, 8, 3))
    corners[..., 2] = 0.1
    corners[0:2, 0, 0, 2] = 0
    corners[1, 0, 0, 0] = 0.03
    corners[2, 0, 2, 2] = 0
    corners[2, 0, 2, 0] = 1
    corners[:, 1, 1, 2] = 0  # An upper corner does not define a sole contact.
    report = _foot_report(corners, 30)
    assert report["foot_l"]["near_floor_frames"] == [0, 1, 2]
    assert report["foot_l"]["near_floor_intervals"] == [0]
    assert report["foot_l"]["median_slip_proxy_mps"] == pytest.approx(0.9)
    assert report["foot_r"]["median_slip_proxy_mps"] is None


def test_walking_output_does_not_replace_existing_artifacts(tmp_path):
    from physical_actors.refs.humanoid import validate_walking

    existing = tmp_path / "walking.npz"
    existing.write_bytes(b"existing reference")
    with pytest.raises(FileExistsError):
        validate_walking(tmp_path)
    assert existing.read_bytes() == b"existing reference"
