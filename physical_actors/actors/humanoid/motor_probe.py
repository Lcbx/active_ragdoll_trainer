"""Measure individual hinge responses in a zero-gravity, contact-free scene.

This isolates motor behavior from balance and contact. It does not validate
anatomical directions, ground contacts, or performance under gravity.
"""

import argparse
import json
from .amp import AMP_RIG
from .genesis import genesis_session, humanoid_mjcf, joint_qpos_indices, motor_dofs, set_motor_parameters


def probe_targets(joints, magnitude, margin=0.02):
    """Return safe positive and negative target offsets for each joint."""
    if not 0 < magnitude or margin < 0:
        raise ValueError("magnitude must be positive and margin non-negative")
    targets = []
    for joint in joints:
        low, high = joint["limits"]
        neutral = joint["neutral"]
        negative = max(-magnitude, low + margin - neutral)
        positive = min(magnitude, high - margin - neutral)
        if not negative < 0 < positive:
            raise ValueError(f"joint {joint['name']} has no usable motion on both sides of neutral")
        targets.append((negative, positive))
    return targets


def settling_times(samples, dt, tolerance=0.05):
    """Time of final entry into the error band over the observed samples.

    Samples are ordered by physics step, with one progress fraction per
    response. None means the response is outside the band at the last sample.
    The initial state is assumed to be zero progress at time zero.
    """
    if not samples or dt <= 0 or not 0 < tolerance < 1:
        raise ValueError("samples, positive dt and a tolerance between 0 and 1 are required")
    count = len(samples[0])
    if not count or any(len(row) != count for row in samples):
        raise ValueError("samples must have the same nonzero number of responses")
    last_outside = [0] * count
    for step, row in enumerate(samples, 1):
        for index, progress in enumerate(row):
            if abs(progress - 1) > tolerance:
                last_outside[index] = step
    return [(step + 1) * dt if step < len(samples) else None for step in last_outside]


def run(*, backend="cpu", steps=60, magnitude=0.2, kd_scale=1.0, rig=AMP_RIG):
    import torch

    if steps < 1 or not 0 < kd_scale < float("inf"):
        raise ValueError("steps and kd_scale must be positive and finite")
    with genesis_session(backend) as gs, humanoid_mjcf(rig) as (mjcf, metadata):
        joints = metadata["joints"]
        offsets = probe_targets(joints, magnitude)
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=1 / 120, gravity=(0, 0, 0)),
                         rigid_options=gs.options.RigidOptions(enable_self_collision=False), show_viewer=False)
        robot = scene.add_entity(gs.morphs.MJCF(file=str(mjcf)))
        scene.build(n_envs=2 * len(joints))
        indices = motor_dofs(robot, joints)
        neutral = torch.tensor([joint["neutral"] for joint in joints], device=gs.device)
        kp = torch.tensor([joint["kp"] for joint in joints], device=gs.device)
        kd = torch.tensor([joint["kd"] * kd_scale for joint in joints], device=gs.device)
        caps = torch.tensor([joint["torque_cap"] for joint in joints], device=gs.device)
        set_motor_parameters(robot, indices, kp, kd, caps)
        target = neutral.repeat(2 * len(joints), 1)
        initial = robot.get_qpos().clone()
        initial[:, joint_qpos_indices(robot, joints)] = target
        robot.set_qpos(initial, zero_velocity=True)
        rows = torch.arange(2 * len(joints), device=gs.device)
        columns = rows // 2
        requested = torch.tensor(offsets, device=gs.device).flatten()
        target[rows, columns] += requested
        robot.control_dofs_position(target, indices)
        peak_cap_ratio = 0.0
        peak_progress = torch.full_like(requested, -float("inf"))
        samples = []
        for _ in range(steps):
            scene.step()
            positions = robot.get_dofs_position(indices)
            forces = robot.get_dofs_control_force(indices)
            if not torch.isfinite(positions).all() or not torch.isfinite(forces).all():
                raise RuntimeError("non-finite motor response")
            progress = (positions[rows, columns] - neutral[columns]) / requested
            samples.append(progress.clone())
            peak_progress = torch.maximum(peak_progress, progress)
            peak_cap_ratio = max(peak_cap_ratio, float((forces.abs() / caps).max()))
        if peak_cap_ratio > 1.001:
            raise RuntimeError(f"motor force exceeded configured cap: {peak_cap_ratio:.3f}x")
        final = progress.tolist()
        peak = peak_progress.tolist()
        settled = settling_times(torch.stack(samples).tolist(), 1 / 120)
        return {"rig": rig, "requested_backend": backend, "backend": gs.backend.name, "physics_steps": steps, "dt": 1 / 120,
                "kd_scale": kd_scale, "settling_tolerance_fraction": 0.05,
                "conditions": "zero gravity, no ground or self-collision, free root",
                "peak_motor_cap_ratio": peak_cap_ratio,
                "responses": [{"joint": joint["name"], "target_offsets_rad": list(offsets[i]),
                               "final_fraction_of_target": final[2*i:2*i+2],
                               "peak_fraction_of_target": peak[2*i:2*i+2],
                               "settling_time_seconds": settled[2*i:2*i+2]}
                              for i, joint in enumerate(joints)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--magnitude", type=float, default=0.2)
    parser.add_argument("--kd-scale", type=float, default=1.0)
    parser.add_argument("--rig", choices=(AMP_RIG, "humanoid_v0"), default=AMP_RIG)
    args = parser.parse_args()
    print(json.dumps(run(backend=args.backend, steps=args.steps, magnitude=args.magnitude,
                         kd_scale=args.kd_scale, rig=args.rig), indent=2))


if __name__ == "__main__":
    main()
