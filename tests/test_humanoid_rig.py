import xml.etree.ElementTree as ET

import numpy as np

from physical_actors.actors.humanoid.amp import AMP_RIG, amp_mjcf
from physical_actors.actors.humanoid.assets import DEFAULT_RESOURCES, read_glb_json, skin_hierarchy
from physical_actors.actors.humanoid.rig import export_mjcf, humanoid_v0


def test_amp_preserves_collision_shapes_and_motor_order():
    xml, metadata = amp_mjcf()
    root = ET.fromstring(xml)
    assert root.get("model") == AMP_RIG
    assert len(root.findall(".//freejoint")) == 1
    assert len(root.findall(".//body")) == 15
    assert len(root.findall(".//geom[@name]")) == 18
    joints = metadata["joints"]
    assert len(joints) == 28
    assert [element.get("name") for element in root.findall(".//worldbody//joint")] == [
        joint["name"] for joint in joints
    ]
    assert root.find("actuator") is None
    assert all(joint["limits"][0] + 0.02 <= joint["neutral"] <= joint["limits"][1] - 0.02
               for joint in joints)
    for side in ("l", "r"):
        assert metadata["soles"][f"foot_{side}"][1] == (0.045, 0.0885, 0.0275)
        assert root.find(f'.//body[@name="foot_{side}"]/joint[@name="foot_{side}_z"]') is not None
        assert root.find(f'.//body[@name="hand_{side}"]/geom').get("type") == "sphere"


def test_humanoid_contract_and_visual_bones():
    bodies = humanoid_v0()
    xml, joints = export_mjcf(bodies)
    root = ET.fromstring(xml)
    assert len(bodies) == 13
    assert sum(body.mass for body in bodies) == 70
    assert len(joints) == 26
    assert len(root.findall(".//freejoint")) == 1
    assert [joint.get("name") for joint in root.findall(".//joint")] == [joint["name"] for joint in joints]
    visual_names = {joint["name"] for joint in skin_hierarchy(read_glb_json(DEFAULT_RESOURCES / "dummy_rigged.glb"))}
    assert all(body.visual_bone in visual_names for body in bodies)
    for joint in joints:
        assert np.isclose(np.linalg.norm(joint["axis"]), 1)
        assert joint["limits"][0] < joint["neutral"] < joint["limits"][1]
        assert 0 < joint["action_scale"] <= min(-joint["limits"][0], joint["limits"][1]) / 2
        assert min(joint["kp"], joint["kd"], joint["torque_cap"]) > 0


def test_neutral_forearms_clear_pelvis():
    bodies = {body.name: body for body in humanoid_v0()}
    pelvis = bodies["pelvis"]
    for side in ("l", "r"):
        upper = bodies[f"upper_arm_{side}"]
        lower = bodies[f"lower_arm_{side}"]
        # In the neutral pose these capsules are vertical and the pelvis is an
        # axis-aligned box. Their x separation alone must leave clearance.
        x = upper.position[0] + lower.position[0] + lower.offset[0]
        assert abs(x - pelvis.offset[0]) > pelvis.size[0] + lower.size[0]


def test_anatomical_sides_and_flexion_directions():
    bodies = {body.name: body for body in humanoid_v0()}
    for side, x_sign in (("l", -1), ("r", 1)):
        for region in ("upper_arm", "thigh"):
            assert x_sign * bodies[f"{region}_{side}"].position[0] > 0
        for region, expected_y in (("lower_arm", 1), ("shin", -1)):
            body = bodies[f"{region}_{side}"]
            joint = body.joints[0]
            flexion = max(joint.limits, key=abs)
            # Rodrigues' formula rotates the distal segment in the flexion pose.
            axis = np.array(joint.axis)
            distal = np.array(body.offset)
            rotated = (distal * np.cos(flexion) + np.cross(axis, distal) * np.sin(flexion)
                       + axis * np.dot(axis, distal) * (1 - np.cos(flexion)))
            assert expected_y * rotated[1] > 0
