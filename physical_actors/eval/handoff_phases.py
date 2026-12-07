"""Freeze and verify training resets from the phases of motor-driven steps."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch

from physical_actors.checkpoints import file_sha256, load_checkpoint
from physical_actors.eval.handoff_witness import (
    PREFIX_S, interpolated_corrections, phase_targets, roll, session, target_limits,
)
from physical_actors.tasks.fall import CONTACT_THRESHOLD_N
from physical_actors.tasks.recovery import (
    EPISODE_SECONDS, FAILURE_LIMITS, PHASE_TRAINING_PANEL, STEP_PHASES, SUPPORT_BW, TRAIN_TICKS,
    phase_training_cases, step_training_cases,
)
from physical_actors.tasks.step_stop import CLEARANCE_M, LOAD_BW, LOAD_S
from physical_actors.train.recovery_imitation import rollout


def phase_ticks(event, clearance, loads_bw, contact, *, first_active, dt, decimation):
    """Return post-physics sample indices at control boundaries."""
    foot = event["foot"]
    touchdown = first_active + round(event["touchdown_s"] / dt) - 1
    load_start = first_active + round(event["load_start_s"] / dt) - 1
    midpoint_load = load_start + ceil(LOAD_S / dt) // 2
    boundaries = np.arange(first_active + decimation - 1, len(contact), decimation)
    last_contact = np.flatnonzero(contact[first_active:touchdown, foot])
    liftoff = first_active + (last_contact[-1] + 1 if last_contact.size else 0)
    swing = boundaries[(boundaries >= liftoff) & (boundaries < touchdown)]
    swing = swing[(clearance[swing, foot] > CLEARANCE_M) & (loads_bw[swing, 1 - foot] >= SUPPORT_BW)]
    result = {}
    if swing.size:
        result["swing"] = int(swing[np.abs(swing - (liftoff + touchdown - 1) / 2).argmin()])
    landing = boundaries[boundaries >= touchdown]
    if landing.size and contact[touchdown:landing[0] + 1, foot].all():
        result["touchdown"] = int(landing[0])
    transfer = boundaries[(boundaries >= midpoint_load) & (boundaries < load_start + ceil(LOAD_S / dt))]
    if transfer.size and (loads_bw[load_start:transfer[0] + 1, foot] >= LOAD_BW).all():
        result["load_transfer"] = int(transfer[0])
    return result


def collect(env, parent, rows, bounds, motors):
    active = rows[0]["passive_steps"]
    decimation = env.cfg.decimation
    snapshots = {}

    def observe(tick, sample):
        if tick >= active and (tick - active + 1) % decimation == 0:
            tensors = (env.robot.get_qpos(), env.robot.get_dofs_velocity(),
                       sample[:, env.feet, 2].clamp_min(0) / env.weight_n)
            snapshots[tick] = tuple(tensor.cpu().clone() for tensor in tensors)

    knots = env.neutral.new_tensor([row["correction"]["knots"] for row in rows])[:, None]
    results, (_, clearance, loads_bw, _, _), loads, *_ = roll(
        env, parent, rows, knots, bounds.expand(len(rows), -1, -1), motors, EPISODE_SECONDS,
        observe_sample=observe,
    )
    starts = []
    rejected = []
    for i, (row, result) in enumerate(zip(rows, results, strict=True)):
        if result["outcome"] != "foot_only_recovery" or not result["load_bearing_steps"]:
            rejected.append(dict(source_id=row["id"], reason="source_did_not_reproduce_step_and_hold",
                                 verification=result))
            continue
        event = result["load_bearing_steps"][0]
        selected = phase_ticks(event, clearance[:, i], loads_bw[:, i], loads[:, i, env.feet] > CONTACT_THRESHOLD_N,
                               first_active=active, dt=env.cfg.physics_dt, decimation=decimation)
        rejected.extend(dict(source_id=row["id"], phase=phase, reason="no_eligible_control_boundary")
                        for phase in STEP_PHASES if phase not in selected)
        for phase, tick in selected.items():
            pose, velocity, foot_loads = (tensor[i].tolist() for tensor in snapshots[tick])
            boundary = (tick - active + 1) // decimation
            starts.append(dict(source_id=row["id"], phase=phase, source_step=event,
                               source_elapsed_s=boundary * env.dt, source_control_steps=boundary,
                               handoff_qpos=pose, handoff_dof_velocity=velocity, handoff_foot_load_bw=foot_loads))
    return starts, rejected


def verify(env, parent, starts, knots, bounds, motors, seed):
    next_step = torch.tensor([row["source_control_steps"] for row in starts], device=env.device)
    offsets = interpolated_corrections(knots, env.dt)

    def adjust(step, targets):
        return phase_targets(targets, offsets, next_step + step, bounds, motors)[0]

    scores, _ = rollout(env, parent, starts, [(seed, 0.)] * len(starts), adjust_targets=adjust)
    return [start | dict(verification=score) for start, score in zip(starts, scores, strict=True)]


@torch.inference_mode()
def build(step_bank, checkpoint):
    raw_bank = step_bank.read_bytes()
    bank = json.loads(raw_bank)
    rows = step_training_cases(bank)
    checkpoint_hash = file_sha256(checkpoint)
    if checkpoint_hash != bank["checkpoint"]["sha256"] or bank["prefix_s"] != PREFIX_S:
        raise ValueError("use the step bank's original witness checkpoint and correction duration")
    parent = load_checkpoint(checkpoint)
    collected, rejected = [], []
    for active in TRAIN_TICKS:
        batch = [row for row in rows if row["passive_steps"] == active]
        if not batch:
            continue
        with session(bank["backend"], len(batch), EPISODE_SECONDS, parent) as (env, policy, _, versions, _):
            original, wide, motors = target_limits(env)
            expected = dict(rig_sha256=env.contract["mjcf_sha256"], joints=[j["name"] for j in env.contract["joints"]],
                            feet=[env.links.names[i] for i in env.feet], versions=versions,
                            physics_dt_s=env.cfg.physics_dt, control_dt_s=env.dt,
                            solver_substeps=env.contract["solver_substeps"], floor_friction=1.0,
                            episode_seconds=EPISODE_SECONDS, failure_limits=FAILURE_LIMITS,
                            original_bounds_rad=original.tolist(),
                            wide_bounds_rad=wide.tolist(), correction_joints=[env.contract["joints"][i]["name"]
                                                                             for i in motors])
            if any(bank[key] != value for key, value in expected.items()):
                raise ValueError("step bank does not match the witness replay rig or physics")
            starts, misses = collect(env, policy, batch, wide, motors)
        collected.extend(starts)
        rejected.extend(misses)
    if not collected:
        raise ValueError("no phase candidates were found on the verified motor replays")
    by_id = {row["id"]: row for row in rows}
    with session(bank["backend"], len(collected), EPISODE_SECONDS, parent) as (env, policy, _, _, _):
        _, wide, motors = target_limits(env)
        knots = env.neutral.new_tensor([by_id[row["source_id"]]["correction"]["knots"] for row in collected])
        checked = verify(env, policy, collected, knots, wide, motors, bank["seed"])
    accepted = []
    for row in checked:
        score = row["verification"]
        if score["outcome"] == "foot_only_recovery" and not score["crossed_training_failure_limit"]:
            accepted.append(row)
        else:
            rejected.append(dict(source_id=row["source_id"], phase=row["phase"], reason="reset_replay_failed",
                                 verification=score))
    report = expected | dict(panel=PHASE_TRAINING_PANEL, split="train", seed=bank["seed"], backend=bank["backend"],
                             checkpoint=bank["checkpoint"],
                             step_bank=dict(path=str(step_bank.resolve()), sha256=sha256(raw_bank).hexdigest()),
                             reset_history="zero previous actions and stored upward foot loads",
                             candidates=len(collected), cases=accepted, rejected=rejected)
    phase_training_cases(report, rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("step-bank", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = build(args.step_bank, args.checkpoint)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified {len(report['cases'])}/{report['candidates']} phase resets in {args.output}")


if __name__ == "__main__":
    main()
