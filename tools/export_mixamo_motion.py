"""Export an FBX armature's rest pose and sampled world transforms in Blender."""

import json
from pathlib import Path
import sys

import bpy


NAMES = ("Hips", "Spine2", "Head", "LeftArm", "LeftForeArm", "LeftHand",
         "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg",
         "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase")


def export(source, output):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(source.resolve()))
    scene = bpy.context.scene
    armature, = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    action = armature.animation_data.action

    def transforms(bones, attribute):
        by_name = {bone.name.rsplit(":", 1)[-1]: bone for bone in bones}
        matrices = [armature.matrix_world @ getattr(by_name[name], attribute) for name in NAMES]
        return dict(xyz=[list(matrix.translation) for matrix in matrices],
                    rotation_wxyz=[list(matrix.to_quaternion().normalized()) for matrix in matrices])

    start, end = [round(value) for value in action.frame_range]
    rest = transforms(armature.data.bones, "matrix_local")
    samples = []
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        samples.append(transforms(armature.pose.bones, "matrix"))
    with output.open("x", encoding="utf-8") as stream:
        json.dump(dict(source=source.name, fps=scene.render.fps / scene.render.fps_base,
                       start_frame=start, names=NAMES, rest=rest, samples=samples), stream)


if __name__ == "__main__":
    export(*map(Path, sys.argv[sys.argv.index("--") + 1:]))
