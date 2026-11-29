"""Inspect the dummy glTF skin and its baked animation archive.

The glTF transforms and clip rotations use local coordinates; quaternions are
stored as x, y, z, w. Lengths are in asset units unless a scale is supplied.
"""

import argparse
import json
from pathlib import Path
import struct

import numpy as np


DEFAULT_RESOURCES = Path(__file__).resolve().parents[3] / "scenes" / "resources"
DEFAULT_SCALE = 0.1


def read_glb_json(path):
    """Read the JSON chunk of a glTF 2 binary without loading mesh textures."""
    with Path(path).open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12:
            raise ValueError("truncated GLB header")
        magic, version, length = struct.unpack("<4sII", header)
        if magic != b"glTF" or version != 2:
            raise ValueError("expected glTF 2 binary")
        chunk_header = stream.read(8)
        if len(chunk_header) != 8:
            raise ValueError("missing GLB JSON chunk")
        size, kind = struct.unpack("<II", chunk_header)
        if kind != 0x4E4F534A or size > length - 20:
            raise ValueError("invalid GLB JSON chunk")
        data = stream.read(size)
        if len(data) != size:
            raise ValueError("truncated GLB JSON chunk")
    return json.loads(data)


def skin_hierarchy(gltf, skin_index=0):
    """Return joint names, parent indices and local bind TRS in skin order."""
    nodes = gltf["nodes"]
    joints = gltf["skins"][skin_index]["joints"]
    if len(set(joints)) != len(joints):
        raise ValueError("skin has duplicate joint nodes")
    joint_lookup = {node: index for index, node in enumerate(joints)}
    node_parents = {}
    for index, node in enumerate(nodes):
        for child in node.get("children", []):
            if child in node_parents:
                raise ValueError("node has multiple parents")
            node_parents[child] = index
    parents = []
    for node in joints:
        parent = node_parents.get(node)
        ancestor = parent
        visited = {node}
        while ancestor is not None:
            if ancestor in visited:
                raise ValueError("cycle in node hierarchy")
            visited.add(ancestor)
            if ancestor in joint_lookup:
                if ancestor != parent:
                    raise ValueError("non-joint node between skin joints is unsupported")
                break
            ancestor = node_parents.get(ancestor)
        parents.append(joint_lookup.get(parent, -1))
    entries = []
    for node_id, parent in zip(joints, parents):
        node = nodes[node_id]
        if "matrix" in node:
            raise ValueError("matrix-form joint transforms are unsupported")
        entries.append({"name": node.get("name", ""), "node": node_id, "parent": parent,
                        "translation": node.get("translation", [0, 0, 0]),
                        "rotation_xyzw": node.get("rotation", [0, 0, 0, 1]),
                        "scale": node.get("scale", [1, 1, 1])})
    if len({entry["name"] for entry in entries}) != len(entries):
        raise ValueError("joint names must be unique")
    return entries


def inspect_assets(glb_path, animation_path, *, scale=DEFAULT_SCALE):
    """Validate correspondence and return a JSON-serializable asset report."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    gltf = read_glb_json(glb_path)
    joints = skin_hierarchy(gltf)
    with np.load(animation_path, allow_pickle=False) as data:
        names = data["joints"].tolist()
        if names != [joint["name"] for joint in joints]:
            raise ValueError("animation joint names or ordering do not match the skin")
        clips = {}
        suffixes = ("_rotation", "_hips", "_fps")
        clip_names = sorted({key[:-len(suffix)] for key in data.files for suffix in suffixes if key.endswith(suffix)})
        for name in clip_names:
            missing = [name + suffix for suffix in suffixes if name + suffix not in data]
            if missing:
                raise ValueError(f"incomplete clip {name}: missing {', '.join(missing)}")
            rotation = np.asarray(data[name + "_rotation"])
            hips = np.asarray(data[name + "_hips"])
            fps = float(data[name + "_fps"])
            if rotation.ndim != 3 or rotation.shape[1:] != (len(joints), 4) or len(rotation) < 2 or hips.shape != (len(rotation), 3):
                raise ValueError(f"invalid clip shapes: {name}")
            if not np.isfinite(rotation).all() or not np.isfinite(hips).all() or not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"non-finite data or invalid fps: {name}")
            norms = np.linalg.norm(rotation, axis=-1)
            if np.any(np.abs(norms - 1) > 0.01):
                raise ValueError(f"invalid quaternion norms: {name}")
            clips[name] = {"frames": len(rotation), "fps": fps, "duration_seconds": (len(rotation) - 1) / fps,
                           "root_first_scaled": (hips[0] * scale).tolist(),
                           "root_last_scaled": (hips[-1] * scale).tolist(),
                           "root_min_scaled": (hips.min(axis=0) * scale).tolist(),
                           "root_max_scaled": (hips.max(axis=0) * scale).tolist(),
                           "max_quaternion_norm_error": float(np.max(np.abs(norms - 1)))}
    return {"asset_version": gltf.get("asset", {}).get("version"), "scale": scale,
            "joint_count": len(joints), "joints": joints, "clips": clips}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glb", type=Path, default=DEFAULT_RESOURCES / "dummy_rigged.glb")
    parser.add_argument("--animations", type=Path, default=DEFAULT_RESOURCES / "dummy_animations.npz")
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    args = parser.parse_args()
    print(json.dumps(inspect_assets(args.glb, args.animations, scale=args.scale), indent=2))


if __name__ == "__main__":
    main()
