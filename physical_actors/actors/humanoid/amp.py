"""Adapt the vendored MimicKit humanoid to the project's Genesis motor contract."""

from math import dist, pi, prod
from pathlib import Path
import xml.etree.ElementTree as ET

from .rig import _numbers


AMP_RIG = "mimickit_amp"
SOURCE = Path(__file__).with_name("mimickit") / "humanoid.xml"


def _actor_frame(vector):
    x, y, z = vector
    return -y, x, z


def _floats(element, key):
    return tuple(map(float, element.attrib[key].split()))


def _geometry(geom):
    for key in ("pos", "fromto"):
        if key in geom.attrib:
            values = _floats(geom, key)
            geom.set(key, _numbers(v for i in range(0, len(values), 3) for v in _actor_frame(values[i:i+3])))
    size = _floats(geom, "size")
    if geom.get("type") == "box":
        size = (size[1], size[0], size[2])
        geom.set("size", _numbers(size))
        volume = 8 * prod(size)
    else:
        radius = size[0]
        volume = 4 * pi * radius**3 / 3
        if geom.get("type") == "capsule":
            endpoints = _floats(geom, "fromto")
            volume += pi * radius**2 * dist(endpoints[:3], endpoints[3:])
    return volume * float(geom.attrib["density"])


def _joint(joint, body, side):
    axis = _actor_frame(_floats(joint, "axis"))
    component = next(i for i, n in enumerate(axis) if n)
    elbow = body.startswith("lower_arm_")
    # Elbow flexion is positive on both sides. Other coordinates follow actor XYZ.
    sign = (-1 if side == "l" else 1) if elbow else axis[component]
    name = f"{body}_{'x' if elbow else 'xyz'[component]}"
    axis = tuple(sign * n for n in axis)
    low, high = sorted(sign * n for n in _floats(joint, "range"))
    neutral = 0.
    if name.startswith("upper_arm_") and name.endswith("_y"):
        neutral = -pi / 2 if side == "l" else pi / 2
    elif name.startswith(("thigh_", "foot_")) and name.endswith("_x"):
        neutral = 0.05
    elif name.startswith("shin_"):
        neutral = -0.10
    elif elbow:
        neutral = 0.12
    kp = float(joint.attrib.pop("stiffness"))
    kd = float(joint.attrib.pop("damping"))
    _, cap = map(float, joint.attrib.pop("actuatorfrcrange").split())
    joint.attrib.update(name=name, axis=_numbers(axis), range=_numbers((low, high)))
    return dict(name=name, body=body, axis=axis, limits=(low, high), neutral=neutral,
                kp=kp, kd=kd, torque_cap=cap, action_scale=min(0.4, max(neutral - low, high - neutral) / 2))


def amp_mjcf():
    """Return a free-root MJCF and metadata in XML actuator traversal order."""
    root = ET.parse(SOURCE).getroot()
    root.set("model", AMP_RIG)
    root.insert(1, ET.Element("option", timestep=str(1 / 120), gravity="0 0 -9.81"))
    root.remove(root.find("actuator"))
    metadata = dict(version=1, frame="+Z up, +Y forward, +X right", mass_kg=0., joints=[],
                    semantics=dict(root="pelvis", torso="chest", head="head", feet=["foot_l", "foot_r"]),
                    soles={}, forearm_tips={})
    for body in root.iter("body"):
        name = body.attrib["name"]
        prefix, _, part = name.partition("_")
        side = {"right": "r", "left": "l"}.get(prefix)
        name = f"{part}_{side}" if side else {"torso": "chest"}.get(name, name)
        position = _actor_frame(_floats(body, "pos"))
        if name == "pelvis":
            position = (0., 0., 0.882416)
        body.attrib.update(name=name, pos=_numbers(position))
        metadata["joints"].extend(_joint(joint, name, side) for joint in body.findall("joint"))
        for geom in body.findall("geom"):
            metadata["mass_kg"] += _geometry(geom)
            if name in metadata["semantics"]["feet"]:
                metadata["soles"][name] = (_floats(geom, "pos"), _floats(geom, "size"))
            if name.startswith("lower_arm_"):
                metadata["forearm_tips"][name] = _floats(geom, "fromto")[3:]
    return ET.tostring(root, encoding="unicode"), metadata
