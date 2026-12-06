"""Generate and validate the humanoid P4b settled reset bank in Genesis."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from physical_actors.actors.humanoid.genesis import genesis_session
from physical_actors.tasks.fall import (
    EVALUATION_SPLITS, PASSIVE_STEPS, PILOT_SECONDS, PILOT_SPLITS, headings, leg_joint_indices,
)


POSTURES = ("prone", "supine", "lateral")
QUOTAS = {"train": 2800, "val": 300, "test": 300}  # Per posture.
LIMITS = {
    "settle_s": 0.5,
    "post_protection_relax_s": 4.0,
    "settle_linear_mps": 0.08,
    "settle_angular_radps": 0.35,
    "contact_max_depth_m": 0.005,
    "self_contact_max_depth_m": 0.005,
    "joint_limit_slop_rad": 0.02,
    "reset_probe_s": 0.5,
    "reset_peak_link_mps": 0.25,
    "reset_peak_link_radps": 1.0,
    "reset_max_link_drift_m": 0.02,
}


def load_bank(directory, split, contract, *, include_sources=False, expected_manifest_sha256=None):
    """Load verified reset poses, posture codes and optionally Walking frame IDs."""
    directory = Path(directory)
    if split not in QUOTAS:
        raise ValueError(f"unknown fallen reset split {split!r}")
    encoded = (directory / "manifest.json").read_bytes()
    if expected_manifest_sha256 is not None and sha256(encoded).hexdigest() != expected_manifest_sha256:
        raise ValueError("get-up reset bank manifest does not match the report")
    manifest = json.loads(encoded)
    joints = contract["joints"]
    if (manifest["schema"] != 1 or manifest["rig_sha256"] != contract["mjcf_sha256"]
            or manifest["joint_names"] != [joint["name"] for joint in joints]
            or manifest["postures"] != list(POSTURES)):
        raise ValueError("fallen reset bank does not match the active rig or ordering")
    path = directory / f"{split}.npz"
    info = manifest["splits"][split]
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != info["sha256"]:
        raise ValueError("fallen reset split does not match its manifest")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        qpos, posture = archive["qpos"], archive["posture"]
        if include_sources:
            frames = archive["walking_frame"]
    low, high = np.array([joint["limits"] for joint in joints], dtype=qpos.dtype).T
    if (qpos.dtype.kind != "f" or qpos.ndim != 2 or qpos.shape[1] != len(joints) + 7 or not np.isfinite(qpos).all()
            or posture.shape != (len(qpos),) or posture.dtype.kind not in "iu"
            or not np.isin(posture, range(len(POSTURES))).all()
            or not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1)
            or (qpos[:, 7:] < low).any() or (qpos[:, 7:] > high).any()):
        raise ValueError("invalid fallen reset states")
    if any(not (posture == code).any() or (posture == code).sum() != info["counts"][name]
           for code, name in enumerate(POSTURES)):
        raise ValueError("fallen reset posture counts do not match the manifest")
    if include_sources:
        if (frames.shape != posture.shape or frames.dtype.kind not in "iu" or (frames < -1).any()
                or (frames >= 0).sum() != info["walking_falls"] or (frames == -1).sum() != info["relaxed_drops"]):
            raise ValueError("fallen reset sources do not match the manifest")
        return qpos, posture, frames
    return qpos, posture


def posture_codes(chest_axes, pelvis_axes):
    """Classify only when chest and pelvis agree, using their local axes' world Z components."""
    def classify(axes):
        x, y, z = axes.unbind(dim=-1)
        down = (z.abs() <= 0.5) & (y <= -0.75)
        up = (z.abs() <= 0.5) & (y >= 0.75)
        side = (z.abs() <= 0.5) & (x.abs() >= 0.75)
        return -1 + down.int() + 2 * up.int() + 3 * side.int()

    chest, pelvis = classify(chest_axes), classify(pelvis_axes)
    return chest.where(chest == pelvis, -1)


class FallenScreen:
    def __init__(self, env):
        from genesis.utils.geom import quat_to_R

        from physical_actors.actors.humanoid.rig import humanoid_v0

        self.env = env
        self.quat_to_R = quat_to_R
        bodies = {body.name: body for body in humanoid_v0()}
        ordered = [bodies[link.name] for link in env.robot.links]
        self.offset = env.neutral.new_tensor([body.offset for body in ordered])
        self.half_box = env.neutral.new_tensor([body.size if body.shape == "box" else (0, 0, 0)
                                               for body in ordered])
        self.radius = env.neutral.new_tensor([0 if body.shape == "box" else body.size[0]
                                             for body in ordered])
        self.half_cylinder = env.neutral.new_tensor([body.size[1] if body.shape == "capsule" else 0
                                                    for body in ordered])

    def geometry(self):
        pos = self.env.robot.get_links_pos()
        axes = self.quat_to_R(self.env.robot.get_links_quat())[..., 2, :]
        # Support distance along world Z for each box, capsule or sphere.
        height = pos[..., 2] + (axes * self.offset).sum(dim=-1)
        height -= (axes.abs() * self.half_box).sum(dim=-1) + self.radius
        height -= axes[..., 2].abs() * self.half_cylinder
        posture = posture_codes(axes[:, self.env.torso], axes[:, self.env.root])
        return pos, height.amin(dim=-1), posture

    def speeds(self):
        robot = self.env.robot
        return (robot.get_links_vel().norm(dim=-1).amax(dim=-1),
                robot.get_links_ang().norm(dim=-1).amax(dim=-1),
                robot.get_dofs_velocity(self.env.dofs).abs().amax(dim=-1))

    def quiet(self, linear, angular, hinge):
        return ((linear <= LIMITS["settle_linear_mps"]) & (angular <= LIMITS["settle_angular_radps"])
                & (hinge <= LIMITS["settle_angular_radps"]))

    def self_depth(self):
        contacts = self.env.robot.get_contacts(with_entity=self.env.robot, is_padded=True)
        return contacts["penetration"].where(contacts["valid_mask"], 0).amax(dim=-1)


def _fall_sources(frames, bank, split):
    frame_ids, offset, strengths = (EVALUATION_SPLITS["leg-gain-confirm"] if split == "test"
                                    else PILOT_SPLITS[split])
    cases = list(product(frame_ids, headings(offset).values(), strengths, PASSIVE_STEPS, (0.0, 0.75)))
    poses = bank[[frames.index(frame) for frame, *_ in cases]]
    kicks = bank.new_tensor([tuple(strength * axis for axis in heading)
                             for _, heading, strength, _, _ in cases])
    return (poses, kicks, np.array([case[0] for case in cases]), np.array([case[3] for case in cases]),
            np.array([case[4] for case in cases]))


def _drop_sources(env, rng, count, missing):
    from scipy.spatial.transform import Rotation

    # Aim drops near each posture, then vary yaw, tilt, joint configuration and clearance.
    prone, supine, side = missing
    weights = np.array([prone, 2 * supine, side / 2, side / 2], dtype=float)
    kind = rng.choice(4, size=count, p=weights / weights.sum())
    angle = np.array([-90, 90, 90, -90])[kind]
    direction = np.column_stack((kind < 2, kind >= 2, np.zeros(count)))
    rotation = (Rotation.from_euler("z", rng.uniform(-180, 180, (count, 1)), degrees=True)
                * Rotation.from_rotvec(direction * np.deg2rad(angle)[:, None])
                * Rotation.from_euler("xyz", rng.uniform(-25, 25, (count, 3)), degrees=True))
    pose = env.reset_qpos.repeat(count, 1)
    pose[:, 3:7] = pose.new_tensor(rotation.as_quat()[:, [3, 0, 1, 2]])
    offsets = pose.new_tensor(rng.beta(2, 2, (count, env.num_actions)))
    pose[:, 7:] = env.low + offsets * (env.high - env.low)
    return pose, pose.new_tensor(rng.uniform(0.08, 0.65, count))


def _simulate(screen, initial, kicks, handoff, gain, drop_clearance=None):
    import torch

    from physical_actors.envs.fall import kick_passive, reset_passive

    env = screen.env
    ids = torch.arange(env.num_envs, device=env.device)
    count = len(initial)
    live = ids[:count]
    env.scene.reset()
    reset_passive(env, ids, env.reset_qpos.expand(env.num_envs, -1).contiguous())
    reset_passive(env, live, initial)
    quiet = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if drop_clearance is not None:
        _, floor, _ = screen.geometry()
        initial[:, 2] += drop_clearance - floor[:count]
        reset_passive(env, live, initial)
        # Genesis 1.5 detects contacts across the batch; its return value is for one row.
        # Read the batched self contacts before stepping any intersecting drop.
        env.robot.detect_collision()
        quiet &= screen.self_depth() <= LIMITS["self_contact_max_depth_m"]
        rejected = live[~quiet[live]]
        if len(rejected):
            reset_passive(env, rejected, env.reset_qpos.expand(len(rejected), -1).contiguous())
    else:
        _, floor, _ = screen.geometry()
        if (floor[:count] < -1e-5).any():
            raise RuntimeError("screened Walking start intersects the floor")
        env.robot.detect_collision()
        if env.robot.get_contacts(is_padded=True)["valid_mask"][:count].any():
            raise RuntimeError("screened Walking start has an initial collision")
        kick_passive(env, live, kicks)

    dt = env.cfg.physics_dt
    protection_ticks = round(PILOT_SECONDS / dt)
    total = protection_ticks
    if drop_clearance is None:
        total += max(PASSIVE_STEPS) + round(LIMITS["post_protection_relax_s"] / dt)
    quiet_from = total - round(LIMITS["settle_s"] / dt)
    drives = {tick: live[torch.as_tensor((gain == 0.75) & (handoff == tick), device=env.device)]
              for tick in PASSIVE_STEPS}
    for tick in range(total):
        driven = drives.get(tick)
        if driven is not None and len(driven):
            env.robot.control_dofs_position(env.neutral.expand(len(driven), -1), env.dofs, envs_idx=driven)
        relaxed = drives.get(tick - protection_ticks)
        if relaxed is not None and len(relaxed):
            env.robot.control_dofs_force(torch.zeros_like(env.previous_action[relaxed]), env.dofs, envs_idx=relaxed)
        env.scene.step(update_visualizer=False)
        if tick >= quiet_from:
            quiet &= screen.quiet(*screen.speeds())

    qpos = env.robot.get_qpos()
    _, floor, posture = screen.geometry()
    low, high = env.low, env.high
    slop = LIMITS["joint_limit_slop_rad"]
    eligible = (quiet & (posture >= 0) & qpos.isfinite().all(dim=-1)
                & (floor >= -LIMITS["contact_max_depth_m"]) & (floor <= 0.002)
                & ((qpos[:, 7:] >= low - slop) & (qpos[:, 7:] <= high + slop)).all(dim=-1)
                & (env._ground_forces()[:, env.nonfeet, 2].sum(dim=-1) > 1))
    candidates = live[eligible[live]]
    poses = qpos[candidates].clone()
    if not len(candidates):
        return candidates, poses, posture[candidates], floor[candidates]
    poses[:, 7:] = poses[:, 7:].clamp(low, high)
    poses[:, :2] = 0
    reset_passive(env, candidates, poses)
    _, floor, _ = screen.geometry()
    depth = floor[candidates]
    poses[:, 2] += (1e-5 - depth).clamp(min=0)
    return candidates, poses, posture[candidates], depth


def _reproduce(screen, ids, poses, posture):
    from physical_actors.envs.fall import reset_passive

    env = screen.env
    env.scene.reset()
    reset_passive(env, ids, poses)
    start, floor, category = screen.geometry()
    position = env.robot.get_qpos()[ids]
    valid = ((position - poses).abs().amax(dim=-1) <= 1e-6) & (floor[ids] >= -1e-6) & (category[ids] == posture)
    valid &= (env.robot.get_dofs_velocity(envs_idx=ids) == 0).all(dim=-1)
    peak_speed = poses.new_zeros(len(ids))
    peak_angular = peak_speed.clone()
    drift = peak_speed.clone()
    depth = peak_speed.clone()
    self_depth = peak_speed.clone()
    for _ in range(round(LIMITS["reset_probe_s"] / env.cfg.physics_dt)):
        env.scene.step(update_visualizer=False)
        linear, angular, hinge = screen.speeds()
        pos, floor, category = screen.geometry()
        peak_speed = peak_speed.maximum(linear[ids])
        peak_angular = peak_angular.maximum(angular[ids].maximum(hinge[ids]))
        drift = drift.maximum((pos[ids] - start[ids]).norm(dim=-1).amax(dim=-1))
        depth = depth.maximum(-floor[ids])
        self_depth = self_depth.maximum(screen.self_depth()[ids])
    valid &= ((peak_speed <= LIMITS["reset_peak_link_mps"]) & (peak_angular <= LIMITS["reset_peak_link_radps"])
              & (drift <= LIMITS["reset_max_link_drift_m"]) & (depth <= LIMITS["contact_max_depth_m"])
              & (self_depth <= LIMITS["self_contact_max_depth_m"])
              & (category[ids] == posture) & screen.quiet(linear[ids], angular[ids], hinge[ids]))
    valid &= env._ground_forces()[ids][:, env.nonfeet, 2].sum(dim=-1) > 1
    return valid, peak_speed, peak_angular, drift, depth, self_depth


def generate(reference, output, *, backend="gpu", seed=0, batch=1024, quotas=None):
    import torch

    from physical_actors.envs.fall import screened_poses
    from physical_actors.envs.standing import StandingEnv
    from physical_actors.tasks.standing import StandingConfig

    quotas = QUOTAS if quotas is None else quotas
    if batch < 2 or batch % 2:
        raise ValueError("batch must be a positive even number to keep Walking pairs together")
    if seed < 0 or set(quotas) != set(QUOTAS) or min(quotas.values()) < 1:
        raise ValueError("seed must be nonnegative and every split must have a positive quota")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fallen-bank-", dir=output.parent) as scratch:
        staged = Path(scratch) / "bank"
        staged.mkdir()
        with genesis_session(backend) as gs, torch.no_grad():
            env = StandingEnv(StandingConfig(num_envs=batch), batch_dofs_info=True)
            screen = FallenScreen(env)
            frames, bank = screened_poses(reference, env)
            legs = leg_joint_indices(env.contract["joints"])
            dofs = [env.dofs[i] for i in legs]
            env.robot.set_dofs_kp((0.75 * env.kp[legs]).expand(batch, -1), dofs)
            env.robot.set_dofs_kv((0.75 * env.kd[legs]).expand(batch, -1), dofs)
            manifest = {
                "schema": 1, "rig_sha256": env.contract["mjcf_sha256"],
                "joint_names": [joint["name"] for joint in env.contract["joints"]],
                "reference_sha256": sha256(Path(reference).read_bytes()).hexdigest(),
                "requested_backend": backend, "backend": gs.backend.name, "seed": seed, "batch": batch,
                "genesis_world": version("genesis-world"), "torch": version("torch"),
                "numpy": version("numpy"), "scipy": version("scipy"), "physics_dt": env.cfg.physics_dt,
                "limits": LIMITS, "postures": POSTURES, "splits": {},
            }
            seen = set()
            for index, split in enumerate(QUOTAS):
                rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
                manifest["splits"][split] = _generate_split(screen, frames, bank, split, quotas[split], rng, seen, staged)
            (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return manifest


def _generate_split(screen, frames, bank, split, quota, rng, seen, output):
    from scipy.spatial.transform import Rotation

    env = screen.env
    falls = _fall_sources(frames, bank, split)
    rows = []
    counts = dict.fromkeys(POSTURES, 0)
    attempts = screened = reproduced = 0
    drop_batches = 0
    while min(counts.values()) < quota:
        batch = env.num_envs
        if attempts < len(falls[0]):
            stop = min(attempts + batch, len(falls[0]))
            initial, kicks, frame, handoff, gain = [values[attempts:stop] for values in falls]
            clearance = None
        else:
            if drop_batches >= 120:
                raise RuntimeError(f"{split} did not reach {quota} per posture after {attempts} candidates: {counts}")
            drop_batches += 1
            initial, clearance = _drop_sources(env, rng, batch, [quota - counts[name] for name in POSTURES])
            kicks = initial.new_zeros((batch, 3))
            frame = np.full(batch, -1)
            handoff = np.zeros(batch, dtype=np.int64)
            gain = np.zeros(batch)
        ids, poses, posture, floor = _simulate(screen, initial, kicks, handoff, gain, clearance)
        screened += len(ids)
        if len(ids):
            probe = _reproduce(screen, ids, poses, posture)
            ok = probe[0].cpu().numpy()
            diagnostics = np.column_stack([value.cpu().numpy() for value in (floor, *probe[1:])])
            reproduced += int(ok.sum())
            source_ids = ids.cpu().numpy()
            codes = posture.cpu().numpy()
            poses = poses.cpu().numpy()
            # Match local gravity and hinge angles up to quantization, disregarding planar location and yaw.
            axes = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()[:, 2, :]
            keys = np.round(np.column_stack((axes, poses[:, 7:])) / 0.02).astype(np.int16)
            initial, kicks = initial.cpu().numpy(), kicks.cpu().numpy()
            for i in np.flatnonzero(ok):
                code = codes[i]
                name = POSTURES[code]
                key = keys[i].tobytes()
                if counts[name] < quota and key not in seen:
                    source = source_ids[i]
                    seen.add(key)
                    counts[name] += 1
                    rows.append((poses[i], code, initial[source], kicks[source], frame[source],
                                 handoff[source], gain[source], diagnostics[i]))
        attempts += len(initial)
        print(f"{split} {attempts} candidates, {screened} settled, {reproduced} reset checks passed, {counts}", flush=True)

    qpos, posture, initial, kick, frame, handoff, gain, diagnostics = map(np.stack, zip(*rows, strict=True))
    path = output / f"{split}.npz"
    np.savez_compressed(path, qpos=qpos, posture=posture, initial_qpos=initial, kick_delta_v=kick,
                        walking_frame=frame, passive_ticks=handoff, leg_gain=gain,
                        reset_diagnostics=diagnostics)
    return {
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "attempts": attempts, "screened": screened, "reproduced": reproduced, "counts": counts,
        "walking_falls": int((frame >= 0).sum()), "relaxed_drops": int((frame < 0).sum()),
        "reset_diagnostic_columns": ("floor_before_root_lift_m", "peak_link_mps", "peak_link_or_hinge_radps",
                                     "max_link_drift_m", "max_floor_depth_m", "max_self_contact_depth_m"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-posture", type=int, help="Override the quota for every split for a small integration run")
    args = parser.parse_args()
    if args.batch < 2 or args.batch % 2:
        parser.error("--batch must be a positive even number to keep Walking pairs together")
    if args.seed < 0 or (args.per_posture is not None and args.per_posture < 1):
        parser.error("seed must be nonnegative and quota must be positive")
    quotas = None if args.per_posture is None else dict.fromkeys(QUOTAS, args.per_posture)
    generate(args.reference, args.output, backend=args.backend, seed=args.seed, batch=args.batch, quotas=quotas)


if __name__ == "__main__":
    main()
