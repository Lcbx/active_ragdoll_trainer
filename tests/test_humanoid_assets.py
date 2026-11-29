import struct

import numpy as np
import pytest

from physical_actors.actors.humanoid.assets import DEFAULT_RESOURCES, inspect_assets, read_glb_json, skin_hierarchy


def test_dummy_assets_match():
    report = inspect_assets(DEFAULT_RESOURCES / "dummy_rigged.glb", DEFAULT_RESOURCES / "dummy_animations.npz")
    assert report["joint_count"] == 52
    assert report["joints"][0]["name"] == "bone_0"
    assert report["joints"][0]["parent"] == -1
    assert report["clips"]["Walking"]["frames"] == 36
    assert report["clips"]["Walking"]["fps"] == 30


def test_rejects_mismatched_animation_order(tmp_path):
    source = DEFAULT_RESOURCES / "dummy_animations.npz"
    with np.load(source) as archive:
        data = {key: archive[key] for key in archive.files}
    data["joints"] = data["joints"][::-1]
    path = tmp_path / "wrong.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match="ordering"):
        inspect_assets(DEFAULT_RESOURCES / "dummy_rigged.glb", path)


def test_skin_parent_indices_follow_skin_order():
    gltf = {"nodes": [{"name": "child"}, {"name": "root", "children": [0]}], "skins": [{"joints": [1, 0]}]}
    assert [joint["parent"] for joint in skin_hierarchy(gltf)] == [-1, 0]


def test_skin_wrappers_and_intervening_non_joint():
    gltf = {"nodes": [{"children": [1]}, {"children": [2]},
                      {"name": "root", "children": [3]}, {"name": "child"}],
            "skins": [{"joints": [2, 3]}]}
    assert [joint["parent"] for joint in skin_hierarchy(gltf)] == [-1, 0]
    gltf["nodes"][2]["children"] = [4]
    gltf["nodes"].append({"children": [3]})
    with pytest.raises(ValueError, match="between skin joints"):
        skin_hierarchy(gltf)


@pytest.mark.parametrize("suffix", ["rotation", "hips", "fps"])
def test_rejects_incomplete_clip(tmp_path, suffix):
    with np.load(DEFAULT_RESOURCES / "dummy_animations.npz") as archive:
        data = {key: archive[key] for key in archive.files if key != f"Walking_{suffix}"}
    path = tmp_path / "incomplete.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match=f"incomplete clip Walking: missing Walking_{suffix}"):
        inspect_assets(DEFAULT_RESOURCES / "dummy_rigged.glb", path)


def test_rejects_truncated_glb(tmp_path):
    path = tmp_path / "short.glb"
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 32) + struct.pack("<II", 12, 0x4E4F534A) + b"{}")
    with pytest.raises(ValueError, match="truncated"):
        read_glb_json(path)
