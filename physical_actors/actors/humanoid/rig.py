"""Provisional 13-body humanoid and an MJCF exporter for Genesis.

Coordinates are metres with +Z up, +Y forward and +X to the actor's right. The visual dummy uses +Y up;
its bone names here identify corresponding regions, not a validated skinning map.
All joint angles are radians, with zero as the straight neutral pose.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class Joint:
    name: str
    axis: tuple[float, float, float]
    limits: tuple[float, float]
    kp: float
    kd: float
    torque_cap: float
    action_scale: float
    neutral: float = 0.0


@dataclass(frozen=True)
class Body:
    name: str
    parent: str | None
    position: tuple[float, float, float]
    shape: str
    size: tuple[float, ...]
    offset: tuple[float, float, float]
    mass: float
    visual_bone: str
    joints: tuple[Joint, ...] = ()


def _joints(name, axes, limits, kp, cap):
    return tuple(Joint(f"{name}_{axis}", vector, bounds, kp, kp / 30, cap,
                       min(0.4, -bounds[0] / 2, bounds[1] / 2))
                 for axis, vector, bounds in zip("xyz", axes, limits))


X = (1, 0, 0)
Y = (0, 1, 0)
Z = (0, 0, 1)


def humanoid_v0():
    """Return an illustrative human-scale, 26-hinge actor definition."""
    bodies = [
        Body("pelvis", None, (0, 0, 0.99), "box", (0.15, 0.10, 0.10), (0, 0, 0), 14, "bone_0"),
        Body("chest", "pelvis", (0, 0, 0.30), "capsule", (0.13, 0.12), (0, 0, 0), 22, "bone_3", _joints("chest", (X, Y, Z), ((-0.7, 0.5), (-0.44, 0.44), (-0.52, 0.52)), 180, 150)),
        Body("head", "chest", (0, 0, 0.32), "sphere", (0.11,), (0, 0, 0.08), 5, "bone_5", _joints("head", (X, Y, Z), ((-0.79, 0.79),) * 3, 30, 30)),
    ]
    for side, sign, visual in (("l", -1, ("bone_7", "bone_8", "bone_44", "bone_45", "bone_46")),
                               ("r", 1, ("bone_26", "bone_27", "bone_48", "bone_49", "bone_50"))):
        upper, lower, thigh, shin, foot = (f"{part}_{side}" for part in ("upper_arm", "lower_arm", "thigh", "shin", "foot"))
        bodies.extend([
            Body(upper, "chest", (sign * 0.21, 0, 0.24), "capsule", (0.055, 0.095), (0, 0, -0.15), 2, visual[0], _joints(upper, (X, Y, Z), ((-1.5, 1.5), (-1.2, 1.2), (-1.5, 1.5)), 70, 60)),
            Body(lower, upper, (0, 0, -0.30), "capsule", (0.045, 0.095), (0, 0, -0.14), 1.5, visual[1], _joints(lower, (X,), ((-0.1, 2.4),), 50, 50)),
            Body(thigh, "pelvis", (sign * 0.10, 0, -0.06), "capsule", (0.075, 0.145), (0, 0, -0.22), 7, visual[2], _joints(thigh, (X, Y, Z), ((-1.5, 1.0), (-0.6, 0.6), (-0.79, 0.79)), 250, 200)),
            Body(shin, thigh, (0, 0, -0.44), "capsule", (0.055, 0.14), (0, 0, -0.195), 3, visual[3], _joints(shin, (X,), ((-2.35, 0.09),), 300, 250)),
            Body(foot, shin, (0, 0, -0.39), "box", (0.07, 0.13, 0.05), (0, 0.055, -0.05), 1, visual[4], _joints(foot, (X, Y), ((-0.6, 0.6), (-0.44, 0.44)), 80, 90)),
        ])
    return tuple(bodies)


def _numbers(values):
    return " ".join(f"{value:.9g}" for value in values)


def export_mjcf(bodies):
    """Build a free-root MJCF and ordered motor metadata; no simulator import."""
    if not bodies or bodies[0].parent is not None:
        raise ValueError("first body must be the root")
    root = ET.Element("mujoco", model="humanoid_v0")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=str(1 / 120), gravity="0 0 -9.81")
    world = ET.SubElement(root, "worldbody")
    parents = {}
    joints = []
    for body in bodies:
        if body.name in parents or (body.parent is None and parents) or (body.parent is not None and body.parent not in parents):
            raise ValueError("bodies must have unique names, one root and parent-before-child ordering")
        element = ET.SubElement(world if body.parent is None else parents[body.parent], "body", name=body.name, pos=_numbers(body.position))
        parents[body.name] = element
        if body.parent is None:
            if body.joints:
                raise ValueError("root must not have actuated hinges")
            ET.SubElement(element, "freejoint", name="root")
        for joint in body.joints:
            if joint.name in {item["name"] for item in joints}:
                raise ValueError("joint names must be unique")
            ET.SubElement(element, "joint", name=joint.name, type="hinge", axis=_numbers(joint.axis), limited="true", range=_numbers(joint.limits))
            joints.append({"name": joint.name, "body": body.name, "axis": joint.axis, "limits": joint.limits,
                           "neutral": joint.neutral, "kp": joint.kp, "kd": joint.kd,
                           "torque_cap": joint.torque_cap, "action_scale": joint.action_scale})
        ET.SubElement(element, "geom", name=f"{body.name}_geom", type=body.shape, size=_numbers(body.size), pos=_numbers(body.offset), mass=str(body.mass), friction="0.8 0.005 0.0001")
    by_name = {joint["name"]: joint for joint in joints}
    joints = [by_name[element.get("name")] for element in root.findall(".//joint")]
    return ET.tostring(root, encoding="unicode"), joints


def write_rig(directory, rig="humanoid_v0"):
    """Write MJCF and its matching ordered metadata into an output directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    from .amp import AMP_RIG, amp_mjcf

    if rig == AMP_RIG:
        xml, metadata = amp_mjcf()
    elif rig == "humanoid_v0":
        bodies = humanoid_v0()
        xml, joints = export_mjcf(bodies)
        metadata = {"version": 0, "frame": "+Z up, +Y forward, +X right", "mass_kg": sum(body.mass for body in bodies),
                "visual_bones": {body.name: body.visual_bone for body in bodies},
                "semantics": {"root": "pelvis", "torso": "chest", "head": "head", "feet": ["foot_l", "foot_r"]},
                "joints": joints}
    else:
        raise ValueError(f"unknown humanoid rig: {rig}")
    (directory / "humanoid.xml").write_text(xml + "\n", encoding="utf-8")
    (directory / "humanoid.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rig", choices=("mimickit_amp", "humanoid_v0"), default="mimickit_amp")
    args = parser.parse_args()
    result = write_rig(args.output, args.rig)
    print(f"Wrote {len(result['joints'])} hinges and {result['mass_kg']:g} kg to {args.output}")
