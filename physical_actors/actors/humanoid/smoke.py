"""Load the provisional humanoid in Genesis and exercise motors and resets."""

import argparse
import json
from pathlib import Path
import tempfile

from .rig import write_rig


def run(*, backend="cpu", steps=60):
    import genesis as gs
    import torch

    if steps < 1:
        raise ValueError("steps must be positive")
    gs.init(backend={"cpu": gs.cpu, "gpu": gs.gpu}[backend], logging_level="warning")
    with tempfile.TemporaryDirectory(prefix="physical-actor-rig-") as directory:
        metadata = write_rig(directory)
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=1 / 120),
                         rigid_options=gs.options.RigidOptions(enable_self_collision=True), show_viewer=False)
        scene.add_entity(gs.morphs.Plane())
        robot = scene.add_entity(gs.morphs.MJCF(file=str(Path(directory) / "humanoid.xml")))
        scene.build(n_envs=2)
        joints = metadata["joints"]
        indices = [robot.get_joint(joint["name"]).dof_start - robot.dof_start for joint in joints]
        kp = torch.tensor([joint["kp"] for joint in joints], device=gs.device)
        kd = torch.tensor([joint["kd"] for joint in joints], device=gs.device)
        caps = torch.tensor([joint["torque_cap"] for joint in joints], device=gs.device)
        robot.set_dofs_kp(kp, indices)
        robot.set_dofs_kv(kd, indices)
        robot.set_dofs_force_range(-caps, caps, indices)
        initial = robot.get_qpos().clone()
        target = torch.tensor([joint["neutral"] for joint in joints], device=gs.device).repeat(2, 1)
        target[0, 0] = -0.3
        target[1, 0] = 0.3
        robot.control_dofs_position(target, indices)
        peak_ratio = 0.0
        for _ in range(steps):
            scene.step()
            qpos = robot.get_qpos()
            force = robot.get_dofs_control_force(indices)
            if not torch.isfinite(qpos).all() or not torch.isfinite(force).all():
                raise RuntimeError("non-finite simulation state")
            peak_ratio = max(peak_ratio, float((force.abs() / caps).max()))
        before = robot.get_qpos().clone()
        velocity_before = robot.get_dofs_velocity().clone()
        if peak_ratio > 1.001:
            raise RuntimeError(f"motor force exceeded configured cap: {peak_ratio:.3f}x")
        robot.set_qpos(initial[:1], envs_idx=[0], zero_velocity=True)
        neutral = torch.tensor([joint["neutral"] for joint in joints], device=gs.device).unsqueeze(0)
        robot.control_dofs_position(neutral, indices, envs_idx=[0])
        after = robot.get_qpos().clone()
        velocity_after = robot.get_dofs_velocity().clone()
        if not torch.allclose(before[1], after[1], atol=1e-6, rtol=0):
            raise RuntimeError("reset changed the other environment")
        if not torch.allclose(initial[0], after[0], atol=1e-6, rtol=0):
            raise RuntimeError("reset did not restore the selected environment")
        if not torch.allclose(velocity_before[1], velocity_after[1], atol=1e-6, rtol=0):
            raise RuntimeError("reset changed the other environment's velocity")
        if not torch.allclose(velocity_after[0], torch.zeros_like(velocity_after[0]), atol=1e-6, rtol=0):
            raise RuntimeError("reset did not clear the selected environment's velocity")
        target[0] = neutral[0]
        positions = robot.get_dofs_position(indices).clone()
        velocities = robot.get_dofs_velocity(indices).clone()
        expected_force = torch.clamp(kp * (target - positions) - kd * velocities, -caps, caps)
        scene.step()
        actual_force = robot.get_dofs_control_force(indices)
        if not torch.allclose(actual_force, expected_force, atol=1e-3, rtol=1e-4):
            raise RuntimeError("motor control after subset reset does not match expected targets")
        return {"requested_backend": backend, "backend": gs.backend.name, "physics_steps": steps, "num_envs": 2, "joints": len(joints),
                "reset_verification_steps": 1,
                "peak_motor_cap_ratio": peak_ratio, "final_root_height": before[:, 2].tolist(),
                "geometry_links": {geom.idx: geom.link.name for geom in robot.geoms},
                "independent_reset": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    print(json.dumps(run(backend=args.backend, steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
