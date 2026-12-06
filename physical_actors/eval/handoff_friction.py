"""Calibrate sliding friction and replay recorded handoffs across floor settings."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from physical_actors.actors.humanoid.genesis import genesis_session
from physical_actors.actors.humanoid.rig import humanoid_v0
from physical_actors.checkpoints import file_sha256
from physical_actors.eval.handoff import LOAD_BW, SOFT_LEG_GAIN
from physical_actors.eval.handoff_witness import (
    CASES, CHECKPOINT, KNOTS, ROOT, SOURCE, recovered, roll, session, target_limits, witness,
)


FRICTIONS = (0.6, 1.0, 1.25)
SETTINGS = ("native", *FRICTIONS)
ARCHIVE = ROOT / "witness-confirm-cpu-v2.json"
CALIBRATION_TOLERANCE = 0.05
SLEDGE_CONTACT_TIME_S = 0.05
GPU_SOURCE_TOLERANCE = 1e-3


def calibrate(backend, dt):
    bodies = humanoid_v0()
    foot = next(body for body in bodies if body.name == "foot_l")
    size = tuple(2 * extent for extent in foot.size)
    mass = sum(body.mass for body in bodies) / 2
    settings = [(mu, FRICTIONS[0]) for mu in FRICTIONS] + [(FRICTIONS[0], FRICTIONS[-1])]
    trials = [(floor_mu, box_mu, axis) for floor_mu, box_mu in settings for axis in (0, 1)]
    with genesis_session(backend, seed=0) as gs, TemporaryDirectory(prefix="traction-sledge-") as directory:
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=dt, substeps=1),
                         rigid_options=gs.options.RigidOptions(constraint_timeconst=SLEDGE_CONTACT_TIME_S),
                         show_viewer=False)
        floor = scene.add_entity(gs.morphs.Plane())
        # Translation-only sledge isolates sliding from tipping and foot rotation.
        path = Path(directory) / "sledge.xml"
        half_extents = " ".join(str(extent) for extent in foot.size)
        path.write_text(f"""<mujoco><worldbody><body name="sledge" pos="0 0 {foot.size[2]}">
          <joint name="x" type="slide" axis="1 0 0"/>
          <joint name="y" type="slide" axis="0 1 0"/>
          <joint name="z" type="slide" axis="0 0 1" damping="{mass / dt}"/>
          <geom type="box" size="{half_extents}" mass="{mass}"/>
        </body></worldbody></mujoco>""", encoding="utf-8")
        box = scene.add_entity(gs.morphs.MJCF(file=str(path)))
        scene.build(n_envs=len(trials))
        sledge = box.get_link("sledge")
        floor.set_friction(1.0)
        box.set_friction(1.0)
        floor.set_friction_ratio(torch.tensor([[mu] for mu, _, _ in trials], device=gs.device))
        box.set_friction_ratio(torch.tensor([[mu] for _, mu, _ in trials], device=gs.device), [sledge.idx_local])
        for _ in range(round(0.5 / dt)):
            scene.step()
        drive = torch.zeros((len(trials), 3), device=gs.device)
        axes = torch.tensor([axis for _, _, axis in trials], device=gs.device)
        drive_n = 1.65 * mass * 9.81
        drive.scatter_(1, axes[:, None], drive_n)
        box.control_dofs_force(drive)
        velocities = [box.get_links_vel([sledge.idx_local])[:, 0]]
        forces = []
        for _ in range(round(0.80 / dt)):
            scene.step()
            contact = box.get_contacts(with_entity=floor, is_padded=True)
            on_box = torch.where((contact["link_a"] == sledge.idx)[..., None],
                                 contact["force_a"], contact["force_b"])
            forces.append(torch.where(contact["valid_mask"][..., None], on_box, 0).sum(dim=1))
            velocities.append(box.get_links_vel([sledge.idx_local])[:, 0])
        velocities, forces = torch.stack(velocities).cpu(), torch.stack(forces).cpu()
        rows = []
        for i, (floor_mu, box_mu, axis) in enumerate(trials):
            force = forces[:, i]
            speed = velocities[:, i, axis]
            sliding = (speed[1:] >= 0.35) & (force[:, 2] >= 0.5 * mass * 9.81)
            if sliding.count_nonzero() < 5:
                raise RuntimeError(f"too few loaded sliding samples at {floor_mu=}, {box_mu=}, {axis=}")
            normal = float(force[sliding, 2].sum())
            tangent = float(-force[sliding, axis].sum())
            observed = tangent / normal
            expected = max(floor_mu, box_mu)
            momentum = float(mass * speed.diff()[sliding].sum())
            expected_tangent = drive_n * int(sliding.sum()) * dt - momentum
            error = abs(tangent * dt - expected_tangent) / abs(expected_tangent)
            rows.append(dict(floor_mu=floor_mu, box_mu=box_mu, axis="xy"[axis], expected_mu=expected,
                             measured_mu=observed, loaded_sliding_samples=int(sliding.sum()),
                             relative_momentum_error=error,
                             passed=abs(observed - expected) <= CALIBRATION_TOLERANCE and error <= 0.02))
        return dict(backend=gs.backend.name, genesis_world=version("genesis-world"), physics_dt_s=dt,
                    mass_kg=mass, box_size_m=size, contact_time_constant_s=SLEDGE_CONTACT_TIME_S,
                    coefficient_tolerance=CALIBRATION_TOLERANCE,
                    trials=rows, passed=all(row["passed"] for row in rows))


def loaded_sole_speed(env, floor_force):
    """Estimate tangential material-point speed at actual floor contact points, weighted by load."""
    robot = env.robot
    contacts = robot.get_contacts(with_entity=env.ground, is_padded=True)
    feet = torch.as_tensor(env.feet, device=env.device) + robot.link_start
    at_a = contacts["link_a"][..., None] == feet
    at_b = contacts["link_b"][..., None] == feet
    valid = contacts["valid_mask"][..., None]
    weights = (torch.where(valid & at_a, contacts["force_a"][..., 2, None], 0)
               + torch.where(valid & at_b, contacts["force_b"][..., 2, None], 0)).clamp_min(0)
    origin = robot.get_links_pos(env.feet)
    radius = torch.where(weights[..., None] > 0, contacts["position"][:, :, None] - origin[:, None], 0)
    angular = robot.get_links_ang(env.feet)
    velocity = robot.get_links_vel(env.feet)[:, None] + torch.linalg.cross(angular[:, None], radius)
    weighted = (velocity[..., :2].norm(dim=-1) * weights).sum(dim=1)
    speed = weighted / weights.sum(dim=1).clamp_min(1e-6)
    loaded = floor_force[:, env.feet, 2] >= LOAD_BW * env.weight_n
    return torch.where(loaded, speed, 0), loaded


def floor_setup(env, count):
    ground, robot = env.ground, env.robot
    native_floor, = [float(geom.get_friction()) for geom in ground.geoms]
    native_robot = []
    for link in robot.links:
        values = {float(geom.get_friction()) for geom in link.geoms}
        if len(values) != 1:
            raise ValueError(f"{link.name} needs a single sliding friction per link for this probe")
        native_robot.append(values.pop())
    # Genesis's standing scene uses sliding friction. Rolling and torsional
    # friction are disabled in its rigid solver options.

    def set_friction():
        ground.set_friction_ratio(env.neutral.new_tensor(
            [1.0, *(mu / native_floor for mu in FRICTIONS)]).repeat(count)[:, None])
        robot.set_friction_ratio(env.neutral.new_tensor([
            [1.0] * env.n_links, *[[FRICTIONS[0] / mu for mu in native_robot]] * len(FRICTIONS),
        ]).repeat(count, 1))

    return set_friction, dict(native_floor_mu=native_floor, native_link_mu=dict(zip(env.links.names, native_robot)))


def compare_batch(cases, mode, backend, checkpoint, archive):
    width = len(SETTINGS)
    with session(backend, len(cases) * width, 4.0, checkpoint) as (env, parent, _, versions, _):
        original, wide, motors = target_limits(env)
        if (env.contract["mjcf_sha256"] != archive["rig_sha256"]
                or env.cfg.physics_dt != archive["physics_dt_s"] or env.dt != archive["control_dt_s"]
                or (original.tolist(), wide.tolist()) != (archive["original_bounds"], archive["wide_bounds"])):
            raise ValueError("the current rig or timing differs from the witness archive")
        passive_ticks = cases[0]["passive_steps"]
        configure, coefficients = floor_setup(env, len(cases))
        slip = env.neutral.new_zeros((env.num_envs, 2))
        loaded_ticks = torch.zeros_like(slip)

        def observe(tick, sample):
            if tick == passive_ticks - 1:
                # All rows have just finished the same passive simulation.
                configure()
            elif tick >= passive_ticks:
                speed, loaded = loaded_sole_speed(env, sample)
                slip.add_(speed * env.cfg.physics_dt)
                loaded_ticks.add_(loaded)

        zero = env.neutral.new_zeros((KNOTS, len(motors))).tolist()
        knots = env.neutral.new_tensor([case["wide_knots"] if mode == "wide" else zero for case in cases])
        knots = knots[:, None].expand(-1, width, -1, -1)
        limits = (wide if mode == "wide" else original).expand(env.num_envs, -1, -1)
        results, _, loads, _, state, _ = roll(
            env, parent, cases, knots, limits, motors, 4.0, observe_sample=observe,
            leg_gain=SOFT_LEG_GAIN if mode == "soft_legs" else None,
            # The source states were recorded on CPU. Within-backend pairing
            # still uses roll's tighter, independent 1e-5 check.
            source_tolerance=GPU_SOURCE_TOLERANCE if backend == "gpu" else 5e-5,
        )
        names = env.links.names
        peaks = loads[passive_ticks:].max(axis=0).tolist()
        slip, duration = slip.tolist(), (loaded_ticks * env.cfg.physics_dt).tolist()
        rows = []
        for i, case in enumerate(cases):
            for j, setting in enumerate(SETTINGS):
                col = i * width + j
                result = results[col]
                for step in result["load_bearing_steps"]:
                    step["foot"] = names[env.feet[step["foot"]]]
                rows.append(dict(case=case["case"], family=case["family"], mode=mode, floor_setting=setting,
                                 handoff_state_error=state["source_errors"][i], **result,
                                 loaded_sole_slip_m=slip[col], loaded_foot_seconds=duration[col],
                                 peak_link_floor_force_n=dict(zip(names, peaks[col], strict=True))))
        meta = dict(versions=versions, device=str(env.device), feet=[names[f] for f in env.feet],
                    **coefficients)
    return rows, meta


def selected_cases(source, archive):
    cases = []
    for i, case in enumerate(source["cases"]):
        finalists = archive["results"].get(str(i), [])
        knots = next((row["knots"] for row in finalists if row["mode"] == "wide" and witness(row)), None)
        cases.append(case | dict(case=f"development-{i}", wide_knots=knots))
    for i, case in enumerate(archive["confirmation"]):
        family = source["cases"][case["development_case"]]["family"]
        cases.append(case | dict(case=f"reserved-{i}", family=family, wide_knots=case["corrections"]["wide"]))
    if not all(cases[i]["wide_knots"] is not None for i in CASES):
        raise ValueError("the archive lacks a wider-range stepping witness for a development case")
    return cases


def sweep(source_path, archive_path, checkpoint, backend):
    source = json.loads(source_path.read_text(encoding="utf-8"))
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    if (file_sha256(source_path), file_sha256(checkpoint)) != (
            archive["source_sha256"], archive["checkpoint_sha256"]):
        raise ValueError("the witness archive used a different development panel or checkpoint")
    calibration = calibrate(backend, archive["physics_dt_s"])
    if not calibration["passed"]:
        raise RuntimeError(f"loaded slide calibration failed: {calibration['trials']}")
    print("Loaded slide calibration passed", flush=True)
    cases = selected_cases(source, archive)
    modes = {
        "parent": cases,
        "wide": [case for case in cases if case["wide_knots"] is not None],
        "soft_legs": cases[:len(source["cases"])],
    }
    rows = []
    for mode, panel in modes.items():
        for timing in sorted({case["passive_steps"] for case in panel}):
            batch = [case for case in panel if case["passive_steps"] == timing]
            trials, metadata = compare_batch(batch, mode, backend, checkpoint, archive)
            rows.extend(trials)
        print(f"Finished {mode}", flush=True)
    for mode in modes:
        for setting in SETTINGS:
            subset = [row for row in rows if row["mode"] == mode and row["floor_setting"] == setting]
            print(f"{mode} / {setting}: {sum(map(recovered, subset))}/{len(subset)} recoveries, "
                  f"{sum(map(witness, subset))} with a step", flush=True)
    return dict(calibration=calibration, source=str(source_path), archive=str(archive_path),
                checkpoint=str(checkpoint), source_sha256=archive["source_sha256"],
                archive_sha256=file_sha256(archive_path), checkpoint_sha256=archive["checkpoint_sha256"],
                rig_sha256=archive["rig_sha256"], physics_dt_s=archive["physics_dt_s"],
                control_dt_s=archive["control_dt_s"], active_seconds=4.0, floor_settings=SETTINGS,
                treatment_actor_mu=FRICTIONS[0], soft_leg_gain=SOFT_LEG_GAIN,
                loaded_foot_threshold_bw=LOAD_BW, trials=rows, **metadata)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    report = sweep(args.source, args.archive, args.checkpoint, args.backend)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
