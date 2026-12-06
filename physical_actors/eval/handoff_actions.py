"""Freeze simulator-generated action handoffs for held-out recovery evaluation."""

import argparse
from itertools import groupby, product
import json
from pathlib import Path

from physical_actors.eval.fall import reset_fall
from physical_actors.eval.standing import standing_session


PANEL = "held_out_motor_actions_v1"
SEED = 4_520_000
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


def mirrored(offsets):
    swapped = {"l": "r", "r": "l"}
    result = {}
    for joint, offset in offsets.items():
        body, axis = joint.rsplit("_", 1)
        if body.endswith(("_l", "_r")):
            body = body[:-1] + swapped[body[-1]]
        result[f"{body}_{axis}"] = offset if axis == "x" else -offset
    return result


def action_cases():
    cases = []
    for ticks, passive, family, side in product((24, 40), (2, 8), ACTION_OFFSETS, ("right", "left")):
        offsets = ACTION_OFFSETS[family]
        cases.append(dict(family=family, side=side, drive_steps=ticks, passive_steps=passive,
                          target_offsets_rad=dict(offsets) if side == "right" else mirrored(offsets)))
    return cases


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


def freeze(backend):
    import torch

    cases = action_cases()
    batches = list(action_batches(cases))
    count = len(batches[0])
    trials = [(SEED + i, 0.0) for i in range(count)]
    with standing_session(trials, checkpoint=None, ankle_feedback=False, episode_seconds=4.0, backend=backend,
                          scenario="nominal", batch_dofs_info=True) as (env, _, _, versions, _):
        if env.contract["solver_substeps"] != 1:
            raise ValueError("action handoffs require one solver substep")
        with torch.inference_mode():
            poses = env.reset_qpos.expand(count, -1)
            for batch in batches:
                reset_fall(env, poses, poses.new_zeros((count, 3)), 1)
                prefix(env, batch, 1, settle_steps=SETTLE_STEPS, ramp_steps=RAMP_STEPS)
                for _ in range(batch[0]["passive_steps"]):
                    env.scene.step()
                qpos, velocity = env.robot.get_qpos(), env.robot.get_dofs_velocity()
                hinges = qpos[:, env.joint_qpos]
                if (not qpos.isfinite().all() or not velocity.isfinite().all()
                        or ((hinges < env.low - 1e-4) | (hinges > env.high + 1e-4)).any()):
                    raise RuntimeError(f"invalid action handoff at {batch[0]['drive_steps']} drive ticks")
                loads = env._ground_forces()[:, env.feet, 2].clamp_min(0) / env.weight_n
                for row, start, pose, speed, load in zip(
                        batch, poses.tolist(), qpos.tolist(), velocity.tolist(), loads.tolist(), strict=True):
                    row.update(reset_qpos=start, kick_world_delta_v_mps=[0.0, 0.0, 0.0],
                               handoff_qpos=pose, handoff_dof_velocity=speed, handoff_foot_load_bw=load)
        return dict(panel=PANEL, seed=SEED, split="test", settle_steps=SETTLE_STEPS, ramp_steps=RAMP_STEPS,
                    cases=cases, **panel_identity(env, versions, backend))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    panel = freeze(args.backend)
    encoded = json.dumps(panel, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    print(f"Froze {len(panel['cases'])} action handoffs in {args.output}")


if __name__ == "__main__":
    main()
