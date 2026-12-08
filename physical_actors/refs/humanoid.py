"""Fit the dummy's baked Walking clip and screen reset poses in Genesis."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path

import numpy as np

from physical_actors.actors.humanoid.assets import DEFAULT_RESOURCES, DEFAULT_SCALE, inspect_assets
from physical_actors.actors.humanoid.genesis import genesis_session, humanoid_mjcf, joint_qpos_indices
from physical_actors.actors.humanoid.rig import humanoid_v0


FEET = ("foot_l", "foot_r")
ASSET_TO_ACTOR = np.array([[-1., 0, 0], [0, 0, 1], [0, 1, 0]])
RESET_CLEARANCE_M = 0.002
NEAR_FLOOR_M = 0.02
RESET_FIT_LIMIT_DEG = 30.


def _bind_pose(skin):
    from scipy.spatial.transform import Rotation

    rotations, positions = {}, {}

    def visit(index):
        joint = skin[index]
        turn = Rotation.from_quat(joint["rotation_xyzw"])
        shift = np.asarray(joint["translation"])
        if joint["parent"] >= 0:
            parent = skin[joint["parent"]]["name"]
            if parent not in rotations:
                visit(joint["parent"])
            turn, shift = rotations[parent] * turn, positions[parent] + rotations[parent].apply(shift)
        name = joint["name"]
        rotations[name], positions[name] = turn, shift

    for index in range(len(skin)):
        visit(index)
    return rotations, positions


def _clip_rotations(skin, rotations):
    from scipy.spatial.transform import Rotation

    world = {}

    def visit(index):
        joint = skin[index]
        turn = Rotation.from_quat(rotations[:, index])
        if joint["parent"] >= 0:
            parent = skin[joint["parent"]]["name"]
            if parent not in world:
                visit(joint["parent"])
            turn = world[parent] * turn
        world[joint["name"]] = turn

    for index in range(len(skin)):
        visit(index)
    return world


def _hinge_rotation(values, axes):
    from scipy.spatial.transform import Rotation

    result = Rotation.identity()
    for angle, axis in zip(np.moveaxis(values, -1, 0), axes, strict=True):
        result = result * Rotation.from_rotvec(np.asarray(angle)[..., None] * axis)
    return result


def _desired_rotations(skin, rotations, bodies):
    from scipy.spatial.transform import Rotation

    basis = Rotation.from_matrix(ASSET_TO_ACTOR)
    bind, positions = _bind_pose(skin)
    source = _clip_rotations(skin, rotations)
    tips = {"upper_arm_l": "bone_8", "lower_arm_l": "bone_9",
            "upper_arm_r": "bone_27", "lower_arm_r": "bone_28"}
    desired = {}
    for body in bodies:
        bone = body.visual_bone
        aligned = basis * bind[bone]
        if body.name in tips:
            direction = basis.apply(positions[tips[body.name]] - positions[bone])
            # The physical rig is neutral with its arms down. The skin binds with arms out.
            to_down, _ = Rotation.align_vectors([[0., 0., -1.]], [direction / np.linalg.norm(direction)])
            aligned = to_down * aligned
        desired[body.name] = basis * source[bone] * aligned.inv()
    return desired


def fit_walking(glb, animations, joints, bodies):
    """Return bounded hinge poses and the baked root motion in actor coordinates."""
    inspection = inspect_assets(glb, animations)
    skin = inspection["joints"]
    if not np.allclose([joint["scale"] for joint in skin], 1, atol=1e-5, rtol=0):
        raise ValueError("the dummy reference expects unit joint scales")
    if [joint["name"] for joint in skin if joint["parent"] < 0] != [bodies[0].visual_bone]:
        raise ValueError("baked pelvis translations require one mapped skin root")
    with np.load(animations, allow_pickle=False) as archive:
        desired = _desired_rotations(skin, archive["Walking_rotation"], bodies)
        hips = archive["Walking_hips"].astype(float)
    bind_hips = next(joint["translation"] for joint in skin if joint["parent"] < 0)
    root_xyz = np.asarray(bodies[0].position) + DEFAULT_SCALE * (hips - bind_hips) @ ASSET_TO_ACTOR.T
    root_rotation = desired[bodies[0].name]
    angles, fitted_world, local_errors, world_errors = fit_hinges(desired, joints, bodies)
    return root_xyz, root_rotation, angles, fitted_world, local_errors, world_errors, inspection["clips"]["Walking"]


def fit_hinges(desired, joints, bodies):
    """Fit world-space body orientations to the physical hinge chains."""
    from scipy.optimize import least_squares

    root_rotation = desired[bodies[0].name]
    fitted_world = {bodies[0].name: root_rotation}
    angles = np.empty((len(root_rotation), len(joints)))
    local_errors, world_errors = {}, {}
    for body in bodies[1:]:
        indices = [index for index, joint in enumerate(joints) if joint["body"] == body.name]
        axes = np.array([joints[index]["axis"] for index in indices])
        low, high = np.array([joints[index]["limits"] for index in indices]).T
        target = desired[body.parent].inv() * desired[body.name]
        initial = np.zeros(len(indices))
        for frame, rotation in enumerate(target):
            def residual(values):
                return (_hinge_rotation(values, axes).inv() * rotation).as_rotvec()

            fit = least_squares(residual, initial, bounds=(low, high))
            if not fit.success:
                raise RuntimeError(f"hinge fit failed for {body.name}, frame {frame}: {fit.message}")
            angles[frame, indices] = initial = fit.x
        local = _hinge_rotation(angles[:, indices], axes)
        fitted_world[body.name] = fitted_world[body.parent] * local
        local_errors[body.name] = np.rad2deg((local.inv() * target).magnitude())
        world_errors[body.name] = np.rad2deg((fitted_world[body.name].inv() * desired[body.name]).magnitude())
    return angles, fitted_world, local_errors, world_errors


def _measure_poses(robot, floor, bodies, joints, xyz, root_rotation, angles, fitted_world):
    import torch
    from scipy.spatial.transform import Rotation

    names = {geom.idx: geom.link.name for geom in robot.geoms}
    names.update({geom.idx: "floor" for geom in floor.geoms})
    joint_indices = joint_qpos_indices(robot, joints)
    if joint_indices != list(range(7, 7 + len(joints))):
        raise RuntimeError("Genesis qpos layout differs from the exported reference layout")
    positions = robot.get_qpos().repeat(len(angles), 1)
    positions[:, :3] = positions.new_tensor(xyz)
    positions[:, 3:7] = positions.new_tensor(root_rotation.as_quat()[:, [3, 0, 1, 2]])
    positions[:, joint_indices] = positions.new_tensor(angles)
    foot_bodies = [next(body for body in bodies if body.name == foot) for foot in FEET]
    foot_links = [robot.get_link(body.name).idx_local for body in foot_bodies]
    link_ids = [robot.get_link(body.name).idx_local for body in bodies]
    local_corners = np.array([np.array(list(product((-1, 1), repeat=3))) * body.size + body.offset
                              for body in foot_bodies])

    def collisions():
        return sorted({tuple(sorted(names[int(index)] for index in pair)) for pair in robot.detect_collision()})

    reset_positions = positions.clone()
    corners, raw_pairs, reset_pairs = [], [], []
    for frame, pose in enumerate(positions):
        robot.set_qpos(pose[None], zero_velocity=True)
        if not torch.allclose(robot.get_qpos()[0], pose, atol=2e-6, rtol=0):
            raise RuntimeError(f"Genesis did not initialize frame {frame} as fitted")
        link_quat = robot.get_links_quat(link_ids)[0].cpu().numpy()[:, [1, 2, 3, 0]]
        observed = Rotation.from_quat(link_quat)
        expected = Rotation.from_quat([fitted_world[body.name][frame].as_quat() for body in bodies])
        if np.max((observed.inv() * expected).magnitude()) > 1e-5:
            raise RuntimeError(f"fitted hinge order or root frame disagrees with Genesis at frame {frame}")
        foot_xyz = robot.get_links_pos(foot_links)[0].cpu().numpy()
        foot_quat = robot.get_links_quat(foot_links)[0].cpu().numpy()[:, [1, 2, 3, 0]]
        world = np.array([center + Rotation.from_quat(quat).apply(points)
                          for center, quat, points in zip(foot_xyz, foot_quat, local_corners, strict=True)])
        corners.append(world)
        raw_pairs.append(collisions())
        reset_positions[frame, 2] += RESET_CLEARANCE_M - world[..., 2].min()
        robot.set_qpos(reset_positions[frame:frame + 1], zero_velocity=True)
        if not torch.allclose(robot.get_qpos()[0], reset_positions[frame], atol=2e-6, rtol=0):
            raise RuntimeError(f"Genesis did not initialize floor-aligned frame {frame}")
        reset_pairs.append(collisions())
        if not torch.isfinite(robot.get_dofs_velocity()).all() or robot.get_dofs_velocity().count_nonzero():
            raise RuntimeError(f"Genesis did not clear velocities at frame {frame}")
    return positions.cpu().numpy(), reset_positions.cpu().numpy(), np.array(corners), raw_pairs, reset_pairs


def _foot_report(corners, fps):
    bottom = np.tile([True, False], 4)
    sole = corners[:, :, bottom]
    near = np.abs(sole[..., 2]) <= NEAR_FLOOR_M
    # Compare the same corner at both samples to avoid spurious motion when the lowest corner switches.
    near_pairs = near[1:] & near[:-1]
    speed = np.linalg.norm(np.diff(sole[..., :2], axis=0), axis=-1) * fps
    report = {}
    for index, foot in enumerate(FEET):
        values = speed[:, index][near_pairs[:, index]]
        report[foot] = dict(near_floor_frames=np.flatnonzero(near[:, index].any(axis=1)).tolist(),
                            near_floor_intervals=np.flatnonzero(near_pairs[:, index].any(axis=1)).tolist(),
                            median_slip_proxy_mps=float(np.median(values)) if len(values) else None,
                            max_slip_proxy_mps=float(values.max()) if len(values) else None)
    return report


def validate_walking(output, *, backend="cpu", glb=None, animations=None):
    """Write a JSON report and fitted/screened poses for the exact exported rig."""
    output = Path(output)
    if any((output / name).exists() for name in ("walking.npz", "walking.json")):
        raise FileExistsError(f"Walking reference already exists in {output}")
    glb = Path(glb or DEFAULT_RESOURCES / "dummy_rigged.glb")
    animations = Path(animations or DEFAULT_RESOURCES / "dummy_animations.npz")
    bodies = humanoid_v0()
    with humanoid_mjcf() as (mjcf, metadata):
        rig_hash = sha256(mjcf.read_bytes()).hexdigest()
        joints = metadata["joints"]
        xyz, root, q, world, local_errors, world_errors, clip = fit_walking(glb, animations, joints, bodies)
        with genesis_session(backend) as gs:
            scene = gs.Scene(rigid_options=gs.options.RigidOptions(enable_self_collision=True), show_viewer=False)
            floor = scene.add_entity(gs.morphs.Plane())
            robot = scene.add_entity(gs.morphs.MJCF(file=str(mjcf)))
            scene.build(n_envs=1)
            qpos, resets, corners, raw_pairs, reset_pairs = _measure_poses(
                robot, floor, bodies, joints, xyz, root, q, world)
            resolved_backend = gs.backend.name
    fps = clip["fps"]
    limits = np.array([joint["limits"] for joint in joints])
    if np.any(q < limits[:, 0] - 1e-7) or np.any(q > limits[:, 1] + 1e-7):
        raise RuntimeError("retargeted joint positions exceed the physical limits")
    dq = np.gradient(q, 1 / fps, axis=0)
    max_error = np.max(list(world_errors.values()), axis=0)
    collision_free = np.array([not pairs for pairs in reset_pairs])
    within_fit = max_error <= RESET_FIT_LIMIT_DEG
    eligible = collision_free & within_fit
    shifted = corners.copy()
    shifted[..., 2] += (resets[:, 2] - qpos[:, 2])[:, None, None]
    joint_names = [joint["name"] for joint in joints]
    step, joint = np.unravel_index(np.abs(np.diff(q, axis=0)).argmax(), (len(q) - 1, len(joints)))
    report = dict(
        version=1, clip="Walking", fps=fps, frames=len(q), sample_span_s=clip["duration_seconds"],
        backend=resolved_backend, requested_backend=backend, genesis_world=version("genesis-world"),
        rig_sha256=rig_hash, qpos_layout="Genesis free root xyz/wxyz, then ordered hinges",
        asset_sha256=sha256(glb.read_bytes()).hexdigest(), animation_sha256=sha256(animations.read_bytes()).hexdigest(),
        frame=metadata["frame"], joint_names=joint_names, meters_per_asset_unit=DEFAULT_SCALE,
        root_motion=dict(displacement_m=(xyz[-1] - xyz[0]).tolist(), excursion_m=np.ptp(xyz, axis=0).tolist(),
                         max_sample_speed_mps=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() * fps)),
        continuity=dict(max_joint_step_rad=float(abs(q[step+1, joint] - q[step, joint])),
                        from_frame=int(step), joint=joint_names[joint],
                        max_joint_speed_rad_s=float(np.abs(dq).max()),
                        seam_joint_gap_rad=float(np.abs(q[-1] - q[0]).max()),
                        seam_joint_speed_gap_rad_s=float(np.abs(dq[-1] - dq[0]).max()),
                        seam_root_rotation_gap_deg=float(np.rad2deg((root[0].inv() * root[-1]).magnitude()))),
        fit_by_body={name: dict(max_local_deg=float(errors.max()), rms_local_deg=float(np.sqrt((errors**2).mean())),
                                max_world_deg=float(world_errors[name].max())) for name, errors in local_errors.items()},
        limits_by_joint={name: dict(
            near_lower_frames=int((q[:, i] - limits[i, 0] <= 1e-4).sum()),
            near_upper_frames=int((limits[i, 1] - q[:, i] <= 1e-4).sum()),
            outside_symmetric_standing_target_frames=int((np.abs(q[:, i] - joints[i]["neutral"])
                                                         > joints[i]["action_scale"] + 1e-7).sum()),
        ) for i, name in enumerate(joint_names)},
        foot_proxies=dict(near_floor_m=NEAR_FLOOR_M, baked_root=_foot_report(corners, fps),
                          floor_aligned=_foot_report(shifted, fps)),
        reset_screen=dict(clearance_m=RESET_CLEARANCE_M, initial_velocities="zero", max_world_fit_deg=RESET_FIT_LIMIT_DEG,
                          collision_free_frames=np.flatnonzero(collision_free).tolist(),
                          eligible_frames=np.flatnonzero(eligible).tolist()),
        samples=[dict(frame=i, time_s=i / fps, max_world_fit_deg=float(max_error[i]),
                      baked_foot_bottom_m=corners[i, ..., 2].min(axis=1).tolist(),
                      baked_collision_pairs=raw_pairs[i],
                      reset_height_change_m=float(resets[i, 2] - qpos[i, 2]), reset_collision_pairs=reset_pairs[i])
                 for i in range(len(q))],
    )
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("walking.npz", "walking.json")):
        raise FileExistsError(f"Walking reference already exists in {output}")
    with (output / "walking.npz").open("xb") as archive:
        np.savez_compressed(archive, qpos=qpos, joint_velocity_rad_s=dq, reset_qpos=resets,
                            reset_eligible=eligible, rig_sha256=rig_hash, joint_names=joint_names)
    with (output / "walking.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    report = validate_walking(args.output, backend=args.backend)
    print(json.dumps(report["reset_screen"], indent=2))


if __name__ == "__main__":
    main()
