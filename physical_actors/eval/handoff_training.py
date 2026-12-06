"""Build a training-only bank of recoverable handoffs with motor-driven steps."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import cos, radians
from pathlib import Path

import torch

from physical_actors.checkpoints import file_sha256, load_checkpoint
from physical_actors.eval.fall import DIRECTIONS
from physical_actors.eval.handoff_actions import panel_identity
from physical_actors.eval.handoff_witness import (
    CHECKPOINT, ELITES, PREFIX_S, REFERENCE, recovered, search, session, target_limits, verify, witness,
)
from physical_actors.refs.walking import load_walking_reset_bank
from physical_actors.tasks.recovery import (
    EPISODE_SECONDS, FAILURE_LIMITS, STEP_TRAINING_PANEL, SUPPORT_BW, TRAIN_TICKS,
)


SEED = 68721
TRAIN_FRAMES = (6, 12, 23, 27)
WIDTH = 20


def candidates(poses, ticks):
    conditions = [(None, speed) for speed in (0.32, 0.48)] + [(frame, 0.42) for frame in TRAIN_FRAMES]
    return [dict(id=f"step-{ticks}-{'nominal' if frame is None else frame}-{direction}-{speed:.2f}",
                 family="off_balance" if frame is None else "action_pose", passive_steps=ticks,
                 frame=frame, kick_direction=direction, kick_speed_mps=speed, reset_qpos=poses[frame].tolist(),
                 kick_world_delta_v_mps=[speed * v for v in DIRECTIONS[direction]])
            for (frame, speed), direction in product(conditions, DIRECTIONS)]


def verify_batch(env, parent, cases, archive, original, wide, motors):
    failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    active = cases[0]["passive_steps"]
    up_limit = cos(radians(FAILURE_LIMITS["torso_tilt_deg"]))

    def observe(tick, _sample):
        if tick < active or (tick - active + 1) % env.cfg.decimation:
            return
        pelvis, head = env.robot.get_links_pos([env.root, env.head])[..., 2].unbind(1)
        torso = env.robot.get_links_quat([env.torso])[:, 0]
        up = 1 - 2 * torso[:, 1:3].square().sum(dim=1)
        failed.logical_or_((pelvis < FAILURE_LIMITS["pelvis_height_m"])
                           | (head < FAILURE_LIMITS["head_height_m"]) | (up < up_limit))

    results, state = verify(env, parent, cases, env.neutral.new_tensor(archive), original, wide, motors,
                            EPISODE_SECONDS, observe_sample=observe)
    accepted = []
    for i, (case, rows, failures) in enumerate(zip(cases, results, failed.reshape(len(cases), -1).tolist(), strict=True)):
        baseline = rows[0]
        if recovered(baseline):
            continue
        for j in range(1 + ELITES, 1 + 2 * ELITES):
            winner, clamped = rows[j], rows[j + ELITES]
            if failures[j] or not witness(winner):
                continue
            accepted.append(case | dict(
                handoff_qpos=state["handoff_qpos"][i], handoff_dof_velocity=state["handoff_dof_velocity"][i],
                handoff_foot_load_bw=state["handoff_foot_load_bw"][i],
                handoff_loaded_feet=sum(load >= SUPPORT_BW for load in state["handoff_foot_load_bw"][i]),
                pair_errors=state["pair_errors"][i], parent=baseline, correction=winner, clamped=clamped,
            ))
            break
    return accepted, sum(recovered(rows[0]) for rows in results)


@torch.inference_mode()
def build(reference, checkpoint, rounds, backend, verify_backend):
    from physical_actors.envs.fall import screened_poses

    raw_reference = reference.read_bytes()
    reference_hash, checkpoint_hash = sha256(raw_reference).hexdigest(), file_sha256(checkpoint)
    bank = load_walking_reset_bank(BytesIO(raw_reference))
    source = load_checkpoint(checkpoint)
    if "wide_leg_targets" in source.contract:
        raise ValueError("step-bank generation requires a parent with the original target bounds")
    accepted, searches = [], []
    count = 4 * (2 + len(TRAIN_FRAMES))
    for ticks in TRAIN_TICKS:
        with session(backend, count * 2 * WIDTH, 3.0, source) as (env, parent, _, _, _):
            frames, poses = screened_poses(bank, env)
            cases = candidates(dict(zip(frames, poses, strict=True)) | {None: env.reset_qpos}, ticks)
            original, wide, motors = target_limits(env)
            archive, history = search(env, parent, cases, original, wide, motors, rounds,
                                      seed=SEED + ticks, width=WIDTH)
            archive = archive.tolist()
        with session(verify_backend, count * (1 + 3 * ELITES), EPISODE_SECONDS, source) as (env, parent, _, versions, _):
            original, wide, motors = target_limits(env)
            winners, parent_recoveries = verify_batch(env, parent, cases, archive, original, wide, motors)
            identity = panel_identity(env, versions, verify_backend) | dict(
                feet=[env.links.names[i] for i in env.feet], floor_friction=1.0,
                wide_bounds_rad=wide.tolist(), original_bounds_rad=original.tolist(),
                correction_joints=[env.contract["joints"][j]["name"] for j in motors],
            )
        accepted.extend(winners)
        searches.append(dict(passive_steps=ticks, candidate_ids=[row["id"] for row in cases],
                             parent_recoveries=parent_recoveries, accepted=len(winners), history=history))
        print(f"{ticks} passive ticks: verified {len(winners)}/{count} step saves", flush=True)
    if not accepted:
        raise RuntimeError("no training handoffs passed motor verification")
    if file_sha256(checkpoint) != checkpoint_hash:
        raise RuntimeError("the source checkpoint changed during step-bank generation")
    return identity | dict(panel=STEP_TRAINING_PANEL, split="train", seed=SEED, search_backend=backend,
                           rounds=rounds, width=WIDTH, elites=ELITES, prefix_s=PREFIX_S,
                           episode_seconds=EPISODE_SECONDS, failure_limits=FAILURE_LIMITS,
                           reference=dict(path=str(reference), sha256=reference_hash),
                           checkpoint=dict(path=str(checkpoint), sha256=checkpoint_hash),
                           searches=searches, cases=accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--verify-backend", choices=("gpu", "cpu"), default="cpu")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.output.exists():
        parser.error("use positive rounds and a fresh output path")
    report = build(args.reference, args.checkpoint, args.rounds, args.backend, args.verify_backend)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    print(f"Saved {len(report['cases'])} training handoffs to {args.output}")


if __name__ == "__main__":
    main()
