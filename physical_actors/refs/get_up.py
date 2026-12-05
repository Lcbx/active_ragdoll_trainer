"""Fit a Mixamo get-up clip and screen statically aligned training resets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from physical_actors.actors.humanoid.genesis import genesis_session
from physical_actors.actors.humanoid.rig import export_mjcf, humanoid_v0
from physical_actors.refs.humanoid import RESET_CLEARANCE_M, fit_hinges


# The Blender import has +X left, -Y forward and +Z up in the rest pose.
SOURCE_TO_ACTOR = np.diag([-1, -1, 1])
BODY_BONES = {
    "pelvis": "Hips", "chest": "Spine2", "head": "Head",
    "upper_arm_l": "LeftArm", "lower_arm_l": "LeftForeArm",
    "upper_arm_r": "RightArm", "lower_arm_r": "RightForeArm",
    "thigh_l": "LeftUpLeg", "shin_l": "LeftLeg", "foot_l": "LeftFoot",
    "thigh_r": "RightUpLeg", "shin_r": "RightLeg", "foot_r": "RightFoot",
}
SEGMENT_TIPS = {
    "LeftArm": "LeftForeArm", "LeftForeArm": "LeftHand",
    "RightArm": "RightForeArm", "RightForeArm": "RightHand",
    "LeftUpLeg": "LeftLeg", "LeftLeg": "LeftFoot",
    "RightUpLeg": "RightLeg", "RightLeg": "RightFoot",
}
MAX_FIT_DEG = 30.
MAX_FLOOR_SHIFT_M = 0.20
CLIP_MIN_PELVIS_FRACTIONS = (0.975, 0.9)
FINAL_FALLEN_FRACTION = 0.25


def fit_clip(clip, joints, bodies):
    from scipy.spatial.transform import Rotation

    indices = {name: index for index, name in enumerate(clip["names"])}
    basis = Rotation.from_matrix(SOURCE_TO_ACTOR)
    points = basis.apply(clip["rest"]["xyz"])
    if not (points[indices["RightUpLeg"], 0] > points[indices["LeftUpLeg"], 0]
            and points[indices["LeftToeBase"], 1] > points[indices["LeftFoot"], 1]):
        raise ValueError("Mixamo rest pose does not match the expected Blender orientation")
    rest = basis * Rotation.from_quat(np.asarray(clip["rest"]["rotation_wxyz"]), scalar_first=True)
    samples = np.asarray([row["rotation_wxyz"] for row in clip["samples"]])
    hips = np.asarray([row["xyz"][indices["Hips"]] for row in clip["samples"]])
    if len(hips) < 2 or not (np.isfinite(hips).all() and np.isfinite(clip["fps"]) and clip["fps"] > 0):
        raise ValueError("expected at least two finite Mixamo frames at a positive sample rate")
    desired = {}
    for name, bone in BODY_BONES.items():
        index = indices[bone]
        animated = basis * Rotation.from_quat(samples[:, index], scalar_first=True)
        aligned = rest[index]
        if bone in SEGMENT_TIPS:
            direction = points[indices[SEGMENT_TIPS[bone]]] - points[index]
            to_down, _ = Rotation.align_vectors([[0., 0., -1.]], [direction / np.linalg.norm(direction)])
            aligned = to_down * aligned
        desired[name] = animated * aligned.inv()
    angles, fitted, _, errors = fit_hinges(desired, joints, bodies)
    xyz = np.asarray(bodies[0].position) + basis.apply(hips - np.asarray(clip["rest"]["xyz"])[indices["Hips"]])
    xyz[:, :2] = 0
    return np.column_stack((xyz, desired["pelvis"].as_quat(scalar_first=True), angles)), fitted, errors


def screen(source, output, *, backend):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)

    import torch
    from scipy.spatial.transform import Rotation

    from physical_actors.envs.fall import reset_passive
    from physical_actors.envs.standing import StandingEnv
    from physical_actors.refs.fallen import FallenScreen
    from physical_actors.tasks.standing import StandingConfig

    clip = json.loads(source.read_text(encoding="utf-8"))
    bodies = humanoid_v0()
    _, joints = export_mjcf(bodies)
    qpos, fitted, errors = fit_clip(clip, joints, bodies)
    with genesis_session(backend) as gs:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        env = StandingEnv(StandingConfig(num_envs=len(qpos), directional_action_scale=True))
        if env.joint_qpos != list(range(7, 7 + len(joints))):
            raise RuntimeError("Genesis qpos layout differs from the exported reference layout")
        poses = env.neutral.new_tensor(qpos)
        ids = torch.arange(env.num_envs, device=env.device)
        reset_passive(env, ids, poses)
        actual = env.robot.get_links_quat().cpu().numpy()
        names = [link.name for link in env.robot.links]
        for index, name in enumerate(names):
            physical = Rotation.from_quat(actual[:, index], scalar_first=True)
            if (physical.inv() * fitted[name]).magnitude().max() > 1e-5:
                raise RuntimeError(f"fitted orientation disagrees with Genesis on {name}")
        geometry = FallenScreen(env)
        _, floor, _ = geometry.geometry()
        shift = RESET_CLEARANCE_M - floor
        poses[:, 2] += shift
        reset_passive(env, ids, poses)
        if (not torch.allclose(env.robot.get_qpos(), poses, atol=2e-6, rtol=0)
                or env.robot.get_dofs_velocity().count_nonzero()):
            raise RuntimeError("Genesis did not initialize the aligned poses at rest")
        env.robot.detect_collision()
        collision = env.robot.get_contacts(is_padded=True)["valid_mask"].any(dim=-1).cpu().numpy()
        min_target = env._position_targets(-torch.ones_like(env.previous_action))
        max_target = env._position_targets(torch.ones_like(env.previous_action))
        outside = ((poses[:, 7:] < min_target - 1e-6) | (poses[:, 7:] > max_target + 1e-6)).sum(dim=1)
        poses = poses.cpu().numpy()
        shift = shift.cpu().numpy()
        outside = outside.cpu().numpy()
        nominal = env.nominal_height
        rig_hash = env.contract["mjcf_sha256"]
        resolved_backend = gs.backend.name

    frames = np.arange(clip["start_frame"], clip["start_frame"] + len(poses))
    worst = np.max(list(errors.values()), axis=0)
    eligible = (worst <= MAX_FIT_DEG) & (np.abs(shift) <= MAX_FLOOR_SHIFT_M) & ~collision
    report = dict(source=clip["source"], fps=clip["fps"], backend=resolved_backend,
                  max_fit_deg=MAX_FIT_DEG, max_floor_shift_m=MAX_FLOOR_SHIFT_M, nominal_pelvis_m=nominal,
                  eligible_frames=frames[eligible].tolist(),
                  frames=[dict(frame=int(frame), pelvis_m=float(height), max_fit_deg=float(error),
                               floor_shift_m=float(delta), collision=bool(hit), outside_target_joints=int(count))
                          for frame, height, error, delta, hit, count in
                          zip(frames, poses[:, 2], worst, shift, collision, outside, strict=True)])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".get-up-screen-", dir=output.parent) as scratch:
        staged = Path(scratch) / "screen"
        staged.mkdir()
        np.savez_compressed(staged / "resets.npz", poses=poses[eligible], frames=frames[eligible],
                            rig_sha256=rig_hash, joint_names=[joint["name"] for joint in joints])
        (staged / "screen.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return report


def load_resets(path, contract):
    """Load screened, ordered clip frames for training against the same physical rig."""
    joints = contract["joints"]
    with np.load(path, allow_pickle=False) as archive:
        if (archive["rig_sha256"].item() != contract["mjcf_sha256"]
                or archive["joint_names"].tolist() != [joint["name"] for joint in joints]):
            raise ValueError("get-up clip resets do not match the active rig or ordering")
        poses, frames = archive["poses"], archive["frames"]
    low, high = np.array([joint["limits"] for joint in joints], dtype=poses.dtype).T
    if (poses.dtype.kind != "f" or poses.ndim != 2 or poses.shape[1] != len(joints) + 7 or not len(poses)
            or frames.shape != (len(poses),) or frames.dtype.kind not in "iu" or not np.all(frames[1:] > frames[:-1])
            or not np.isfinite(poses).all() or not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1)
            or (poses[:, 7:] < low).any() or (poses[:, 7:] > high).any()):
        raise ValueError("invalid get-up clip reset states")
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()
    report = screen(args.source, args.output, backend=args.backend)
    print(f"{len(report['eligible_frames'])}/{len(report['frames'])} frames passed the reset screen")


if __name__ == "__main__":
    main()
