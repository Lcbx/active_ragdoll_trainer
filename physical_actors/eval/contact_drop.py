"""Check per-step Genesis floor forces against momentum in controlled drops."""

import argparse
from importlib.metadata import version
import json
from math import ceil, isfinite
from pathlib import Path


BALANCE_TOLERANCE = 0.02


def calibrate(*, backend, dt):
    import genesis as gs
    import torch

    if not isfinite(dt) or dt <= 0 or dt > 1 / 60:
        raise ValueError("drop test requires a physics interval in (0, 1/60] seconds")
    gravity, radius, mass = 9.81, 0.11, 5.0
    heights = (0.10, 0.30, 0.60)
    gs.init(backend={"cpu": gs.cpu, "gpu": gs.gpu}[backend], seed=0, logging_level="warning")
    try:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=dt, substeps=1), show_viewer=False)
        floor = scene.add_entity(gs.morphs.Plane())
        ball = scene.add_entity(gs.morphs.Sphere(radius=radius),
                                material=gs.materials.Rigid(rho=mass / (4 / 3 * 3.141592653589793 * radius**3)))
        scene.build(n_envs=len(heights))
        mass = ball.get_links_mass().reshape(-1)[0].item()
        ball.set_pos(torch.tensor([(0, 0, radius + h) for h in heights], device=gs.device), zero_velocity=True)
        velocities = [ball.get_links_vel()[:, 0, 2]]
        forces = []
        for _ in range(ceil(1.0 / dt)):
            scene.step()
            contact = ball.get_contacts(with_entity=floor, is_padded=True)
            valid = contact["valid_mask"]
            on_ball = torch.where(contact["link_a"] == ball.link_start,
                                  contact["force_a"][..., 2], contact["force_b"][..., 2])
            forces.append(torch.where(valid, on_ball, 0).sum(dim=1))
            velocities.append(ball.get_links_vel()[:, 0, 2])
        forces = torch.stack(forces).cpu()
        velocities = torch.stack(velocities).cpu()
        rows = []
        for col, height in enumerate(heights):
            force = forces[:, col]
            velocity = velocities[:, col]
            start = int((force > 0).nonzero()[0].item())
            stop = min(start + ceil(0.05 / dt), len(force))
            integrated = float(force[start:stop].sum() * dt)
            expected = float(mass * (velocity[stop] - velocity[start] + gravity * (stop - start) * dt))
            error = abs(integrated - expected) / abs(expected)
            expected_hit_speed = (2 * gravity * height) ** 0.5
            hit_speed = float(-velocity[start])
            rows.append(dict(drop_height_m=height, preimpact_speed_mps=hit_speed,
                             ideal_hit_speed_mps=expected_hit_speed, integration_steps=stop-start,
                             peak_floor_force_n=float(force.max()), integrated_floor_force_ns=integrated,
                             momentum_balance_ns=expected, relative_balance_error=error,
                             passed=error <= BALANCE_TOLERANCE
                             and abs(hit_speed - expected_hit_speed) <= 2 * gravity * dt))
        return dict(backend=gs.backend.name, genesis_world=version("genesis-world"), physics_dt_s=dt,
                    substeps=1, mass_kg=mass, radius_m=radius, gravity_mps2=gravity,
                    relative_balance_tolerance=BALANCE_TOLERANCE, drops=rows,
                    passed=all(row["passed"] for row in rows))
    finally:
        gs.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--dt", type=float, default=1 / 120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = calibrate(backend=args.backend, dt=args.dt)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{report['backend']} drop calibration passed: {report['passed']}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
