"""Compare stabilizing controllers on training-only states after load transfer."""

import argparse
from functools import partial
from hashlib import sha256
from itertools import repeat
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch

from physical_actors.checkpoints import file_sha256, load_checkpoint
from physical_actors.eval.handoff_witness import (
    ELITES, KNOTS, PREFIX_S, interpolated_corrections, recovered, target_limits,
)
from physical_actors.eval.standing import standing_actor, standing_session, standing_trial
from physical_actors.tasks.fall import CONTACT_THRESHOLD_N
from physical_actors.tasks.recovery import EPISODE_SECONDS, step_training_cases
from physical_actors.tasks.standing import RECOVERY_WINDOW_S
from physical_actors.tasks.step_stop import LOAD_BW, LOAD_S
from physical_actors.train.recovery_imitation import restore, rollout, score_replay, target_actions
from physical_actors.train.standing import _git_state


BRANCH_SECONDS = 3.0
STATE_KEYS = ("handoff_qpos", "handoff_dof_velocity", "force", "contact", "previous_action")
SEARCH_SEED = 68722
SEARCH_WIDTH = 32
MAX_CORRECTION_RAD = 0.65


def load_boundary(step, physics_dt, decimation):
    """First control boundary after the step's sustained load is observable."""
    last_tick = round(step["load_start_s"] / physics_dt) + ceil(LOAD_S / physics_dt) - 1
    return (last_tick + decimation - 1) // decimation


def touchdown_boundary(step, physics_dt, decimation):
    tick = round(step["touchdown_s"] / physics_dt)
    return (tick + decimation - 1) // decimation


def branch_score(env, trace, row, boundary):
    motion, forces, speeds = trace
    start = boundary * env.cfg.decimation
    end = start + round(BRANCH_SECONDS / env.cfg.physics_dt) + 1
    score, = score_replay(env, [a[start:end, row:row + 1] for a in motion],
                          forces[start:end, row:row + 1], speeds[start:end, row:row + 1])
    return score


def collect(env, actor, rows, trials, *, at_touchdown=False):
    snapshots = []
    touched = np.zeros(env.num_envs, dtype=bool)
    limit = round(EPISODE_SECONDS / env.dt)
    branch_steps = round(BRANCH_SECONDS / env.dt)
    trace = []

    def observe(step, frames, forces, contact, failed):
        for frame in frames[-env.cfg.decimation:]:
            touched[:] |= (frame[-2][:, env.nonfeet] > CONTACT_THRESHOLD_N).any(axis=1)
        state = None
        if step < limit:
            tensors = (env.robot.get_qpos(), env.robot.get_dofs_velocity(), forces, contact, env.previous_action)
            state = tuple(t.cpu().clone() for t in tensors)
        snapshots.append((state, failed.cpu().numpy().copy(), touched.copy()))

    rollout(env, actor, rows, trials, observe_control=observe, observe_trace=lambda *arrays: trace.extend(arrays),
            seconds=EPISODE_SECONDS + BRANCH_SECONDS)
    motion, forces, speeds = trace
    end = limit * env.cfg.decimation + 1
    scores = score_replay(env, [a[:end] for a in motion], forces[:end], speeds[:end])
    starts = []
    rejected = []
    boundary_for = touchdown_boundary if at_touchdown else load_boundary
    order_key = "touchdown_s" if at_touchdown else "load_start_s"
    for i, (row, score) in enumerate(zip(rows, scores[:len(rows)], strict=True)):
        for event in sorted(score["load_bearing_steps"], key=lambda event: event[order_key]):
            boundary = boundary_for(event, env.cfg.physics_dt, env.cfg.decimation)
            if boundary >= limit or snapshots[boundary][1][i] or snapshots[boundary][2][i]:
                rejected.append(dict(id=row["id"], step=event, control_boundary=boundary,
                                     reason="no_following_control" if boundary >= limit
                                     else "prior_nonfoot_contact_or_training_failure"))
                continue
            state = {key: value[i].tolist() for key, value in zip(STATE_KEYS, snapshots[boundary][0], strict=True)}
            live = branch_score(env, trace, i, boundary)
            live["crossed_training_failure_limit"] = bool(snapshots[boundary + branch_steps][1][i])
            score["crossed_training_failure_limit"] = bool(snapshots[limit][1][i])
            starts.append(state | dict(id=row["id"], step=event, control_boundary=boundary,
                                       takeover_s=boundary * env.dt, source=score, unbroken_imitation=live,
                                       handoff_foot_load_bw=(snapshots[boundary][0][2][i, env.feet, 2]
                                                             / env.weight_n).tolist()))
            break
    return starts, rejected


def restore_branch(env, rows, trials, *, narrow_history=False):
    restore(env, rows, trials)
    prior = env.neutral.new_tensor([row["previous_action"] for row in rows])
    if narrow_history:
        # Match the last executed physical target as closely as the parent permits.
        original = target_limits(env)[0]
        targets = env._position_targets(prior).clamp(original[0], original[1])
        decode = partial(env._position_targets, wide_leg_targets=False)
        mapped = target_actions(decode, targets)
        prior = torch.where((decode(prior) - targets).abs() <= 2e-6, prior, mapped)
    env.previous_action.copy_(prior)
    forces = env.neutral.new_tensor([row["force"] for row in rows])
    contact = torch.as_tensor([row["contact"] for row in rows], dtype=torch.bool, device=env.device)
    return forces, contact


def verify_live_ppo(env, learner, ppo, rows, trials, starts):
    """Switch policies without restoring the simulator or resetting action history."""
    by_id = {row["id"]: i for i, row in enumerate(rows)}
    by_boundary = {}
    for start in starts:
        by_boundary.setdefault(start["control_boundary"], []).append(start)
    active = []
    trace, failures = [], []
    branch_steps = round(BRANCH_SECONDS / env.dt)

    def observe(step, _frames, forces, contact, failed):
        failures.append(failed.cpu().numpy().copy())
        for start in by_boundary.get(step, ()):
            i = by_id[start["id"]]
            state = (env.robot.get_qpos()[i], env.robot.get_dofs_velocity()[i],
                     forces[i], contact[i], env.previous_action[i])
            errors = {}
            for key, actual in zip(STATE_KEYS, state, strict=True):
                expected = actual.new_tensor(start[key])
                atol = 0 if actual.dtype == torch.bool else 1e-6
                torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
                if key in STATE_KEYS[:2]:
                    errors[key] = (actual - expected).abs().max().item()
            start["live_switch_max_abs_errors"] = errors
            active.append(i)

    def mixed_policy(obs):
        actions = learner(obs)
        if active:
            actions[active] = ppo(obs[active])
        return actions

    seconds = (max(by_boundary) + branch_steps + 1) * env.dt
    rollout(env, mixed_policy, rows, trials, seconds=seconds, observe_control=observe,
            observe_trace=lambda *arrays: trace.extend(arrays))
    for start in starts:
        i, boundary = by_id[start["id"]], start["control_boundary"]
        score = branch_score(env, trace, i, boundary)
        score["crossed_training_failure_limit"] = bool(failures[boundary + branch_steps][i])
        start["live_step_bank_ppo"] = score


def inputs(path):
    return dict(path=str(path.resolve()), sha256=file_sha256(path))


def usable(score):
    return score["outcome"] == "foot_only_recovery" and not score["crossed_training_failure_limit"]


def corrected_replay(env, parent, starts, trials, knots):
    _, bounds, motors = target_limits(env)
    offsets = interpolated_corrections(knots, env.dt)
    final = ceil(RECOVERY_WINDOW_S / env.cfg.physics_dt)
    metrics = {}
    clips = torch.zeros_like(knots[:, 0], dtype=torch.int64)

    def adjust(step, targets):
        if step >= len(offsets):
            return targets
        requested = targets[:, motors] + offsets[step]
        applied = requested.clamp(bounds[0, motors], bounds[1, motors])
        clips.add_(requested != applied)
        targets[:, motors] = applied
        return targets

    def measure(motion, forces, speeds):
        up = motion[3]
        nonfoot = (forces[1:, :, env.nonfeet] > CONTACT_THRESHOLD_N).any(axis=2)
        metrics.update(final_mean_tilt_rad=np.arccos(up[-final:].clip(-1, 1)).mean(axis=0),
                       final_mean_speed_mps=speeds[-final:].mean(axis=0),
                       nonfoot_fraction=nonfoot.mean(axis=0),
                       prefix_target_clip_count=clips.cpu().numpy())

    scores, _ = rollout(env, parent, starts, trials, initialize=partial(restore_branch, narrow_history=True),
                        seconds=BRANCH_SECONDS, decode=partial(env._position_targets, wide_leg_targets=False),
                        adjust_targets=adjust, observe_trace=measure)
    return [score | {key: values[i].tolist() for key, values in metrics.items()} for i, score in enumerate(scores)]


def correction_value(score):
    return (10 * usable(score) + recovered(score) - 2 * score["crossed_training_failure_limit"]
            - 3 * score["final_mean_tilt_rad"] - score["final_mean_speed_mps"] - 4 * score["nonfoot_fraction"])


def correction_search(starts, session, source, parent, rounds, backend, seed):
    def replay_session(width, backend):
        trials = [(seed, 0.)] * (len(starts) * width)
        rows = [row for start in starts for row in repeat(start, width)]
        return session(trials, checkpoint=source, backend=backend), rows, trials

    search_session, rows, trials = replay_session(SEARCH_WIDTH, backend)
    with search_session as (env, _, _, versions, _):
        actor = standing_actor(env, parent, versions, scenario_override=True, paired_target_mapping=True)
        _, _, motors = target_limits(env)
        names = [env.contract["joints"][i]["name"] for i in motors]
        spread = env.neutral.new_tensor([0.24 if i in env.leg_joints else 0.14 for i in motors])
        rng = torch.Generator(device=env.device).manual_seed(seed)
        shape = (len(starts), SEARCH_WIDTH, KNOTS, len(motors))
        groups = torch.arange(len(starts), device=env.device)[:, None]
        slots = torch.arange(SEARCH_WIDTH, device=env.device) % ELITES
        archive = env.neutral.new_zeros((len(starts), ELITES, KNOTS, len(motors)))
        history = []
        for iteration in range(rounds):
            scale = max(0.20, 1 - iteration / rounds)
            candidates = archive[:, slots] + scale * spread * torch.randn(shape, device=env.device, generator=rng)
            if iteration:
                candidates[:, :ELITES] = archive
            candidates[:, -1] = 0
            candidates.clamp_(-MAX_CORRECTION_RAD, MAX_CORRECTION_RAD)
            scores = corrected_replay(env, actor, rows, trials, candidates.flatten(0, 1))
            values = env.neutral.new_tensor([correction_value(score) for score in scores]).reshape(shape[:2])
            archive = candidates[groups, values.topk(ELITES, dim=1).indices]
            saves = np.array([usable(score) for score in scores]).reshape(shape[:2]).sum(axis=1).tolist()
            history.append(saves)
            print(f"Correction round {iteration + 1}/{rounds}: strict saves per state {saves}", flush=True)
        finalists = archive.cpu()

    verify_session, rows, trials = replay_session(ELITES, "cpu")
    with verify_session as (env, _, _, versions, _):
        actor = standing_actor(env, parent, versions, scenario_override=True, paired_target_mapping=True)
        scores = corrected_replay(env, actor, rows, trials, finalists.flatten(0, 1))
    for i, start in enumerate(starts):
        start["correction_finalists"] = [dict(knots_rad=knots.tolist(), score=score)
                                         for knots, score in zip(finalists[i], scores[i * ELITES:(i + 1) * ELITES],
                                                                 strict=True)]
    return dict(backend=backend, verify_backend="cpu", seed=seed, rounds=rounds, width=SEARCH_WIDTH, elites=ELITES,
                prefix_s=PREFIX_S, max_correction_rad=MAX_CORRECTION_RAD, joints=names, strict_saves=history)


@torch.no_grad()
def evaluate(step_bank, learners, parent_path, ppo_path, rounds, search_backend):
    raw_bank = step_bank.read_bytes()
    bank = json.loads(raw_bank)
    rows = step_training_cases(bank)
    digest = sha256(raw_bank).hexdigest()
    parent, ppo = load_checkpoint(parent_path), load_checkpoint(ppo_path)
    if (file_sha256(parent_path) != bank["checkpoint"]["sha256"]
            or "wide_leg_targets" in parent.contract or "wide_leg_targets" not in ppo.contract):
        raise ValueError("use the bank's standing parent and a wider-leg PPO comparison")
    runs = []
    for index, path in enumerate(learners):
        source = load_checkpoint(path)
        training = source.state["identity"]["recovery_imitation"]
        if training["step_bank"]["sha256"] != digest or "wide_leg_targets" not in source.contract:
            raise ValueError("learner must use the supplied training bank and wider leg targets")
        trials = [(training["seed"], 0.)] * len(rows) + [standing_trial(seed) for seed in training["quiet_seeds"]]
        session = partial(standing_session, ankle_feedback=False, episode_seconds=EPISODE_SECONDS,
                          scenario="nominal", batch_dofs_info=True)
        with session(trials, checkpoint=source, backend="cpu") as (env, actor, _, versions, _):
            starts, rejected = collect(env, actor, rows, trials)
        run = dict(checkpoint=inputs(path), seed=training["seed"], quiet_replay_seeds=training["quiet_seeds"],
                   trials=len(rows), eligible=len(starts), rejected=rejected, cases=starts)
        runs.append(run)
        print(f"{path.name}: {len(starts)} eligible starts, {len(rejected)} rejected step events", flush=True)
        if not starts:
            continue
        branch_trials = [(training["seed"], 0.)] * len(starts)
        with session(branch_trials, checkpoint=source, backend="cpu") as (env, actor, _, versions, _):
            for name, policy, narrow in (("continued_imitation", actor, False), ("standing_parent", parent, True),
                                         ("step_bank_ppo", ppo, False)):
                if policy is not actor:
                    policy = standing_actor(env, policy, versions, scenario_override=True, paired_target_mapping=narrow)
                options = dict(initialize=partial(restore_branch, narrow_history=narrow), seconds=BRANCH_SECONDS,
                               decode=partial(env._position_targets, wide_leg_targets=not narrow))
                scores, _ = rollout(env, policy, starts, branch_trials, **options)
                for case, score in zip(starts, scores, strict=True):
                    case.setdefault("branches", {})[name] = score
                print(f"{path.name} {name}: {[score['outcome'] for score in scores]}", flush=True)
        saved = [case for case in starts if usable(case["branches"]["step_bank_ppo"])]
        if saved:
            with session(trials, checkpoint=source, backend="cpu") as (env, actor, _, versions, _):
                ppo_actor = standing_actor(env, ppo, versions, scenario_override=True)
                verify_live_ppo(env, actor, ppo_actor, rows, trials, saved)
            print(f"{path.name} live PPO switches: {[case['live_step_bank_ppo']['outcome'] for case in saved]}",
                  flush=True)
        unresolved = [case for case in starts if not any(usable(score) for score in case["branches"].values())]
        if rounds and unresolved:
            run["search"] = correction_search(unresolved, session, source, parent, rounds, search_backend,
                                               SEARCH_SEED + index)
    return dict(panel="moving_handoff_post_step_v1", split="train", backend="cpu", branch_seconds=BRANCH_SECONDS,
                load_duration_s=LOAD_S, minimum_step_load_bw=LOAD_BW, source_seconds=EPISODE_SECONDS,
                step_bank=dict(path=str(step_bank.resolve()), sha256=digest),
                standing_parent=inputs(parent_path), step_bank_ppo=inputs(ppo_path), versions=versions,
                code=_git_state(), runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("step-bank", "parent", "ppo", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--learner", type=Path, action="append", required=True)
    parser.add_argument("--rounds", type=int, default=8, help="correction search rounds (0 for baselines only)")
    parser.add_argument("--search-backend", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.rounds < 0:
        parser.error("--rounds must be nonnegative")
    report = evaluate(args.step_bank, args.learner, args.parent, args.ppo, args.rounds, args.search_backend)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
