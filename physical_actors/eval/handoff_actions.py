"""Freeze simulator-generated action handoffs for held-out recovery evaluation."""

import argparse
from itertools import groupby, product
import json
from math import cos, radians, sin
from pathlib import Path

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.eval.fall import reset_fall
from physical_actors.eval.standing import standing_session
from physical_actors.tasks.recovery import (
    MOTOR_DEVELOPMENT_PANEL, SUPPORT_BW, TRAIN_TICKS, VALIDATION_TICKS, training_pools,
)


PANEL = "held_out_motor_actions_v1"
VALIDATION_PANEL = "amp_recovery_validation_kicks_v1"
SEED = 4_520_000
AMP_TEST_SEED = 4_521_000
AMP_VALIDATION_SEED = 4_522_000
TOUCHDOWN_SWEEP_HEADINGS = (-135, -120, -60, 60, 120, 135)
TOUCHDOWN_SWEEP_SPEEDS = (0.25, 0.35, 0.45, 0.55)
SETTLE_STEPS = 12
RAMP_STEPS = 40
# Right-side prototypes. Mirroring negates rotations around Y and Z.
ACTION_OFFSETS = {
    "turn": {"chest_z": -0.46, "chest_y": 0.15, "thigh_l_z": 0.30, "thigh_r_z": 0.42,
             "thigh_r_y": -0.17, "upper_arm_l_x": -0.48, "upper_arm_r_x": 0.48},
    "reach": {"chest_x": -0.38, "chest_y": 0.36, "thigh_r_y": -0.18,
              "upper_arm_r_x": 1.10, "upper_arm_r_y": -0.52, "lower_arm_r_x": 0.55},
    "single_support_transition": {"chest_y": 0.23, "thigh_r_y": 0.12, "foot_r_y": -0.11,
                                  "thigh_l_x": 0.35, "shin_l_x": -0.65, "foot_l_x": 0.29,
                                  "upper_arm_l_x": -0.36, "upper_arm_r_x": 0.36},
}
AMP_TEST_OFFSETS = {
    "cross_body_reach": {"chest_z": 0.40, "chest_x": -0.30, "chest_y": -0.24,
                         "upper_arm_r_x": 0.75, "upper_arm_r_z": -0.32, "lower_arm_r_x": 0.54,
                         "thigh_l_y": 0.20, "thigh_r_x": -0.18},
    "lateral_weight_shift": {"chest_y": 0.30, "thigh_r_y": -0.29, "foot_r_y": 0.19,
                             "thigh_l_y": 0.27, "shin_l_x": -0.39, "foot_l_x": 0.24,
                             "upper_arm_l_y": 0.36, "upper_arm_r_y": -0.22},
    "staggered_pivot": {"chest_z": -0.46, "thigh_l_x": -0.32, "thigh_l_z": -0.20,
                        "thigh_r_x": 0.39, "thigh_r_z": 0.35, "shin_r_x": -0.56,
                        "foot_r_x": 0.20, "upper_arm_l_x": 0.37, "upper_arm_r_x": -0.44},
}
VALIDATION_ACTION_OFFSETS = {
    "overhead_reach": {"chest_x": -0.22, "chest_y": 0.18, "upper_arm_r_x": 0.85,
                       "upper_arm_r_z": 0.24, "lower_arm_r_x": 0.30, "thigh_r_x": 0.16},
    "side_bend": {"chest_y": -0.26, "thigh_l_y": -0.22, "thigh_r_y": 0.24,
                  "foot_r_y": -0.14, "upper_arm_l_y": -0.28, "upper_arm_r_x": 0.34},
    "forward_stride": {"chest_z": 0.24, "thigh_l_x": 0.25, "thigh_r_x": -0.22,
                       "shin_l_x": -0.42, "foot_l_x": 0.18, "upper_arm_l_x": -0.3},
}


def mirrored(offsets):
    swapped = {"l": "r", "r": "l"}
    result = {}
    for joint, offset in offsets.items():
        body, axis = joint.rsplit("_", 1)
        if body.endswith(("_l", "_r")):
            body = body[:-1] + swapped[body[-1]]
        result[f"{body}_{axis}"] = offset if axis == "x" else -offset
    return result


def action_cases(drive_times=(24, 40), *, passive_times=(2, 8), prototypes=ACTION_OFFSETS):
    cases = []
    for ticks, passive, family, side in product(drive_times, passive_times, prototypes, ("right", "left")):
        offsets = prototypes[family]
        cases.append(dict(family=family, side=side, drive_steps=ticks, passive_steps=passive,
                          target_offsets_rad=dict(offsets) if side == "right" else mirrored(offsets)))
    return cases


def amp_test_cases():
    return action_cases((22, 42), passive_times=(10, 14), prototypes=AMP_TEST_OFFSETS)


def action_batches(cases):
    for _, batch in groupby(cases, key=lambda row: (row["drive_steps"], row["passive_steps"])):
        yield list(batch)


def prefix(env, cases, modes, *, settle_steps, ramp_steps):
    """Drive the common prefix with capped motors, then release all hinges."""
    import torch

    joints = [entry["name"] for entry in env.contract["joints"]]
    known_joints = set(joints)
    if any(row["target_offsets_rad"].keys() - known_joints for row in cases):
        raise ValueError("action prefix contains an unknown joint")
    offsets = env.neutral.new_tensor([[row["target_offsets_rad"].get(name, 0) for name in joints]
                                     for row in cases]).repeat(modes, 1)
    margin = env.cfg.action_margin_rad
    targets = env.neutral + offsets
    if not targets.isfinite().all() or ((targets < env.low + margin) | (targets > env.high - margin)).any():
        raise ValueError("action prefix exceeds motor target limits")

    env.robot.control_dofs_position(env.neutral.expand_as(targets), env.dofs)
    for _ in range(settle_steps):
        env.scene.step()
    ticks, = {row["drive_steps"] for row in cases}
    for tick in range(ticks):
        if tick % env.cfg.decimation == 0:
            phase = min(1.0, (tick + env.cfg.decimation) / ramp_steps)
            targets = env.neutral + phase * phase * (3 - 2 * phase) * offsets
            env.robot.control_dofs_position(targets, env.dofs)
        env.scene.step()
    env.robot.control_dofs_force(torch.zeros_like(offsets), env.dofs)


def panel_identity(env, versions, backend):
    return dict(backend=backend, versions=versions, frame=env.contract["frame"],
                rig_sha256=env.contract["mjcf_sha256"], physics_dt_s=env.cfg.physics_dt, control_dt_s=env.dt,
                solver_substeps=env.contract["solver_substeps"], joints=[j["name"] for j in env.contract["joints"]])


def _record_handoffs(env, batch, *, drive=False):
    import torch

    poses = env.reset_qpos.expand(len(batch), -1).clone()
    for i, row in enumerate(batch):
        if "source_action_qpos" in row:
            source = poses.new_tensor(row["source_action_qpos"])
            scale = row.get("source_action_scale", 1.)
            poses[i, env.joint_qpos] += scale * (source[env.joint_qpos] - poses[i, env.joint_qpos])
    poses[:, 2] += poses.new_tensor([row.get("lift_m", 0.) for row in batch])
    for i, row in enumerate(batch):
        if "initial_tilt_deg" in row:
            angle = radians(row["initial_tilt_deg"]) / 2
            heading = radians(row["fall_heading_deg"])
            poses[i, 3:7] = poses.new_tensor([cos(angle), cos(heading) * sin(angle),
                                               sin(heading) * sin(angle), 0.])
    kicks = poses.new_tensor([row.get("kick_world_delta_v_mps", (0, 0, 0)) for row in batch])
    reset_fall(env, poses, kicks, 1)
    if any("source_action_dof_velocity" in row for row in batch):
        if not all("source_action_dof_velocity" in row for row in batch):
            raise ValueError("a moving-pose batch requires velocities for every row")
        velocity = poses.new_tensor([row["source_action_dof_velocity"] for row in batch])
        scale = poses.new_tensor([row.get("source_action_scale", 1.) for row in batch])
        env.robot.set_dofs_velocity(velocity[:, env.dofs] * scale[:, None], env.dofs)
    if any("initial_angular_velocity_rad_s" in row for row in batch):
        angular = poses.new_tensor([row.get("initial_angular_velocity_rad_s", (0, 0, 0)) for row in batch])
        env.robot.set_dofs_velocity(angular, env.root_dofs[3:])
    if drive:
        prefix(env, batch, 1, settle_steps=SETTLE_STEPS, ramp_steps=RAMP_STEPS)
    elif all(row["family"] == "quiet" for row in batch):
        env.robot.control_dofs_position(env.neutral.expand(len(batch), -1), env.dofs)
        for _ in range(SETTLE_STEPS):
            env.scene.step()
        env.robot.control_dofs_force(torch.zeros((len(batch), env.num_actions), device=env.device), env.dofs)
    passive_steps = batch[0]["passive_steps"]
    if passive_steps < 1 or any(row["passive_steps"] != passive_steps for row in batch):
        raise ValueError("a handoff batch requires a common positive passive duration")
    forces = torch.zeros((env.num_envs, env.n_links, 3), device=env.device)
    contact = torch.zeros_like(forces[..., 0], dtype=torch.bool)
    samples = min(passive_steps, env.cfg.decimation)
    for tick in range(passive_steps):
        env.scene.step()
        if tick >= passive_steps - samples:
            sample = env._ground_forces()
            forces += sample
            contact |= sample[..., 2] > env.cfg.contact_threshold_n
    qpos, velocity = env.robot.get_qpos(), env.robot.get_dofs_velocity()
    hinges = qpos[:, env.joint_qpos]
    invalid = (~qpos.isfinite().all(dim=1) | ~velocity.isfinite().all(dim=1)
               | ((hinges < env.low - 1e-4) | (hinges > env.high + 1e-4)).any(dim=1))
    if invalid.any():
        row = int(invalid.nonzero()[0, 0])
        raise RuntimeError(f"invalid handoff after {batch[0]['passive_steps']} passive ticks at row {row}")
    loads = env._ground_forces()[:, env.feet, 2].clamp_min(0) / env.weight_n
    for row, start, kick, pose, speed, load, force, flags in zip(
            batch, poses.tolist(), kicks.tolist(), qpos.tolist(), velocity.tolist(), loads.tolist(),
            (forces / samples).tolist(), contact.tolist(), strict=True):
        row.update(reset_qpos=start, kick_world_delta_v_mps=kick,
                   handoff_qpos=pose, handoff_dof_velocity=speed, handoff_foot_load_bw=load,
                   handoff_mean_ground_forces_n=force, handoff_body_contacts=flags)


def freeze(backend, *, rig=AMP_RIG):
    import torch

    cases, seed = (amp_test_cases(), AMP_TEST_SEED) if rig == AMP_RIG else (action_cases(), SEED)
    batches = list(action_batches(cases))
    count = len(batches[0])
    trials = [(seed + i, 0.0) for i in range(count)]
    with standing_session(trials, checkpoint=None, ankle_feedback=False, episode_seconds=4.0, backend=backend,
                          scenario="nominal", batch_dofs_info=True, rig=rig) as (env, _, _, versions, _):
        if env.contract["solver_substeps"] != 1:
            raise ValueError("action handoffs require one solver substep")
        with torch.inference_mode():
            for batch in batches:
                _record_handoffs(env, batch, drive=True)
        return dict(panel=PANEL, seed=seed, split="test", settle_steps=SETTLE_STEPS, ramp_steps=RAMP_STEPS,
                    cases=cases, **panel_identity(env, versions, backend))


def training_kick_vectors(*, touchdown_sweep=False):
    if touchdown_sweep:
        for speed in TOUCHDOWN_SWEEP_SPEEDS:
            yield [(sin(radians(heading)) * speed, cos(radians(heading)) * speed, 0.)
                   for heading in TOUCHDOWN_SWEEP_HEADINGS]
        return
    for speed in (0.18, 0.28, 0.38, 0.48):
        diagonal = speed / 2**0.5
        yield [(speed, 0, 0), (-speed, 0, 0), (0, speed, 0), (0, -speed, 0),
               (diagonal, diagonal, 0), (-diagonal, diagonal, 0)]


def freeze_training(backend, *, touchdown_sweep=False, include_falls=False):
    """Generate an AMP training bank without the v0 skeleton or clip poses."""
    import torch

    seed = SEED - 1000
    driven = action_cases((28, 36))
    cases = []
    count = len(next(action_batches(driven)))
    trials = [(seed + i, 0.0) for i in range(count)]
    with standing_session(trials, checkpoint=None, ankle_feedback=False, episode_seconds=4.0, backend=backend,
                          scenario="nominal", rig=AMP_RIG) as (env, _, _, versions, _):
        with torch.inference_mode():
            for passive in TRAIN_TICKS:
                for kicks in training_kick_vectors(touchdown_sweep=touchdown_sweep):
                    batch = [dict(family="off_balance", passive_steps=passive, kick_world_delta_v_mps=kick)
                             for kick in kicks]
                    _record_handoffs(env, batch)
                    cases.extend(batch)
                quiet = [dict(family="quiet", passive_steps=passive) for _ in trials]
                _record_handoffs(env, quiet)
                cases.append(quiet[0])
                if include_falls:
                    for lift in (0.08, 0.16):
                        batch = [dict(family="air_to_ground", passive_steps=passive, lift_m=lift,
                                      kick_world_delta_v_mps=kick)
                                 for kick in next(training_kick_vectors())]
                        _record_handoffs(env, batch)
                        cases.extend(batch)
            for batch in action_batches(driven):
                _record_handoffs(env, batch, drive=True)
                for row in batch:
                    row.update(action_family=row["family"], family="action_pose",
                               handoff_loaded_feet=sum(load >= SUPPORT_BW for load in row["handoff_foot_load_bw"]))
                cases.extend(batch)
        training_pools(cases, disturbed_only=include_falls)
        return dict(panel=MOTOR_DEVELOPMENT_PANEL, split="train", seed=seed, settle_steps=SETTLE_STEPS,
                    ramp_steps=RAMP_STEPS, feet=env.contract["semantics"]["feet"], cases=cases,
                    **panel_identity(env, versions, backend))


def validation_cases():
    return [dict(family="off_balance", passive_steps=VALIDATION_TICKS, kick_heading_deg=heading,
                 kick_speed_mps=speed,
                 kick_world_delta_v_mps=[sin(radians(heading)) * speed, cos(radians(heading)) * speed, 0.])
            for heading, speed in product((-105, -75, -15, 15, 75, 105), (0.23, 0.33, 0.43, 0.53))]


def freeze_validation(backend):
    import torch

    cases = validation_cases()
    trials = [(AMP_VALIDATION_SEED + i, 0.) for i in range(len(cases))]
    with standing_session(trials, checkpoint=None, ankle_feedback=False, episode_seconds=4.0, backend=backend,
                          scenario="nominal", batch_dofs_info=True, rig=AMP_RIG) as (env, _, _, versions, _):
        with torch.inference_mode():
            _record_handoffs(env, cases)
        return dict(panel=VALIDATION_PANEL, split="val", seed=AMP_VALIDATION_SEED, cases=cases,
                    **panel_identity(env, versions, backend))


def freeze_validation_actions(backend):
    """Regenerate the separate motor-driven action validation panel."""
    import torch

    cases = action_cases((26, 38), passive_times=(6, 12), prototypes=VALIDATION_ACTION_OFFSETS)
    seed = 4_523_000
    trials = [(seed + i, 0.) for i in range(6)]
    with standing_session(trials, checkpoint=None, ankle_feedback=False, episode_seconds=4., backend=backend,
                          scenario="nominal", batch_dofs_info=True, rig=AMP_RIG) as (env, _, _, versions, _):
        with torch.inference_mode():
            for batch in action_batches(cases):
                _record_handoffs(env, batch, drive=True)
        return dict(panel="amp_action_validation_44", split="val", seed=seed, cases=cases,
                    **panel_identity(env, versions, backend))


def freeze_validation_falls(backend):
    """Freeze mild upright drops at timings and heights separate from training."""
    import torch

    seed = AMP_VALIDATION_SEED + 1000
    batches = []
    for passive, lift, speed in product((10, 14), (0.12, 0.20), (0.23, 0.33)):
        batches.append([dict(family="air_to_ground", passive_steps=passive, lift_m=lift,
                             kick_world_delta_v_mps=[sin(radians(heading)) * speed,
                                                     cos(radians(heading)) * speed, 0.],
                             kick_heading_deg=heading, kick_speed_mps=speed)
                        for heading in (-105, -75, -15, 15, 75, 105)])
    trials = [(seed + i, 0.) for i in range(len(batches[0]))]
    with standing_session(trials, checkpoint=None, ankle_feedback=False, episode_seconds=4.0, backend=backend,
                          scenario="nominal", rig=AMP_RIG) as (env, _, _, versions, _):
        with torch.inference_mode():
            for batch in batches:
                _record_handoffs(env, batch)
        return dict(panel="amp_airborne_recovery_validation_v1", split="val", seed=seed,
                    cases=[row for batch in batches for row in batch], **panel_identity(env, versions, backend))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--rig", choices=(AMP_RIG, "humanoid_v0"), default=AMP_RIG)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--training", action="store_true", help="Generate the MimicKit AMP recovery training starts")
    split.add_argument("--validation", action="store_true", help="Generate separate MimicKit AMP validation kicks")
    split.add_argument("--validation-actions", action="store_true", help="Generate separate validation action poses")
    split.add_argument("--validation-falls", action="store_true", help="Generate separate mild upright validation drops")
    parser.add_argument("--touchdown-sweep", action="store_true",
                        help="Use additional oblique kick headings with --training")
    parser.add_argument("--include-falls", action="store_true", help="Add airborne starts to the training bank")
    args = parser.parse_args()
    if args.touchdown_sweep and not args.training:
        parser.error("--touchdown-sweep requires --training")
    if args.include_falls and not args.training:
        parser.error("--include-falls requires --training")
    if (args.training or args.validation or args.validation_actions or args.validation_falls) and args.rig != AMP_RIG:
        parser.error("training and validation panels require the MimicKit AMP rig")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.training:
        panel = freeze_training(args.backend, touchdown_sweep=args.touchdown_sweep, include_falls=args.include_falls)
    elif args.validation:
        panel = freeze_validation(args.backend)
    elif args.validation_actions:
        panel = freeze_validation_actions(args.backend)
    elif args.validation_falls:
        panel = freeze_validation_falls(args.backend)
    else:
        panel = freeze(args.backend, rig=args.rig)
    encoded = json.dumps(panel, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    print(f"Froze {len(panel['cases'])} action handoffs in {args.output}")


if __name__ == "__main__":
    main()
