"""Compare bounded motor corrections at takeover and at a causal touchdown."""

import argparse
from functools import partial
from itertools import repeat
from pathlib import Path

import numpy as np
import torch

from physical_actors.actors.settling_residual import MAX_ACTION_DELTA, corrected_actions, motor_indices
from physical_actors.checkpoints import load_checkpoint
from physical_actors.eval.handoff_actions import panel_identity
from physical_actors.eval.handoff_post_step import BRANCH_SECONDS, correction_value, inputs, usable
from physical_actors.eval.handoff_witness import ELITES, KNOTS, PREFIX_S, interpolated_corrections
from physical_actors.eval.recovery_gate import TouchdownGate
from physical_actors.eval.standing import standing_session
from physical_actors.tasks.fall import CONTACT_THRESHOLD_N
from physical_actors.tasks.recovery import EPISODE_SECONDS, TRAIN_TICKS
from physical_actors.tasks.standing import RECOVERY_WINDOW_S
from physical_actors.train.recovery_imitation import rollout
from physical_actors.train.recovery_residual import SEED, WIDTH, search, training_kicks, write_json
from physical_actors.train.recovery_settling import snapshot
from physical_actors.train.standing import _git_state


TIMINGS = ("takeover", "touchdown")
SECONDS = EPISODE_SECONDS + BRANCH_SECONDS


class StepProgress:
    def __init__(self, physics_dt, feet, nonfeet, count):
        self.dt = physics_dt
        self.feet = feet
        self.nonfeet = nonfeet
        self.gate = None
        self.next_tick = 1
        self.swung = np.zeros(count, dtype=bool)
        self.landed = np.zeros(count, dtype=bool)
        self.nonfoot_seen = np.zeros(count, dtype=bool)
        self.trigger = np.full(count, -1, dtype=int)

    def update(self, frames):
        if self.gate is None:
            self.gate = TouchdownGate(frames[0][0], self.dt)
        touchdown = np.zeros_like(self.landed)
        for positions, clearance, loads_bw, _, _, forces, _ in frames[self.next_tick:]:
            events = self.gate.sample(positions, clearance, loads_bw,
                                      forces[:, self.feet] > CONTACT_THRESHOLD_N)
            self.swung |= self.gate.supported_swing.any(axis=1)
            touchdown |= events.any(axis=1)
            self.nonfoot_seen |= (forces[:, self.nonfeet] > CONTACT_THRESHOLD_N).any(axis=1)
        self.next_tick = len(frames)
        self.landed |= touchdown
        return touchdown


def stage(score, swung, landed):
    if usable(score):
        return "foot_only_hold"
    if score["outcome"] == "recovered_after_nonfoot_contact":
        return "hold_after_nonfoot_contact"
    if score["load_bearing_steps"]:
        return "loaded_step_without_hold"
    if landed:
        return "touchdown_without_load"
    return "swing_without_relocated_touchdown" if swung else "no_supported_swing"


def replay(env, actor, rows, trials, timing, knots=None):
    progress = StepProgress(env.cfg.physics_dt, env.feet, env.nonfeet, len(rows))
    offsets = None if knots is None else interpolated_corrections(knots, env.dt)
    if offsets is not None:
        motors = motor_indices(env.contract)
        indices = torch.arange(len(rows), device=env.device)
    tail = {}
    boundary = 0

    def observe(step, frames, forces, contact, failed):
        nonlocal boundary
        boundary = step
        landed = progress.update(frames)
        if step < round(EPISODE_SECONDS / env.dt) and landed.any():
            eligible = landed & ~progress.nonfoot_seen & (progress.trigger < 0) & ~failed.cpu().numpy()
            progress.trigger[eligible] = step

    def policy(obs):
        base = actor(obs)
        if offsets is None:
            return base
        if timing == "takeover":
            if boundary >= len(offsets):
                return base
            return corrected_actions(base.clamp(-1, 1), offsets[boundary], motors, torch.ones_like(indices))
        elapsed = np.where(progress.trigger >= 0, boundary - progress.trigger, len(offsets))
        if (elapsed >= len(offsets)).all():
            return base
        elapsed = torch.as_tensor(elapsed, device=env.device)
        delta = offsets[elapsed.clamp(max=len(offsets) - 1), indices]
        return corrected_actions(base.clamp(-1, 1), delta, motors, elapsed < len(offsets))

    def measure(motion, forces, speeds):
        # Include the last physics samples, which have no following control boundary.
        progress.update(list(zip(*motion, forces, speeds, strict=True)))
        final = round(RECOVERY_WINDOW_S / env.cfg.physics_dt)
        tail.update(final_mean_tilt_rad=np.arccos(motion[3][-final:].clip(-1, 1)).mean(axis=0),
                    final_mean_speed_mps=speeds[-final:].mean(axis=0),
                    nonfoot_fraction=(forces[1:, :, env.nonfeet] > CONTACT_THRESHOLD_N).any(axis=2).mean(axis=0))

    scores, _ = rollout(env, policy, rows, trials, seconds=SECONDS, observe_control=observe, observe_trace=measure)
    for i, score in enumerate(scores):
        score.update({key: value[i].item() for key, value in tail.items()})
        score.update(stage=stage(score, progress.swung[i], progress.landed[i]),
                     first_eligible_touchdown_control=int(progress.trigger[i]) if progress.trigger[i] >= 0 else None)
    return scores


def value(score):
    # Prefer a full hold, using step progress as a search signal on failed rollouts.
    progress = {"loaded_step_without_hold": 1.0, "touchdown_without_load": 0.5,
                "swing_without_relocated_touchdown": 0.25}
    return correction_value(score) + progress.get(score["stage"], 0)


def batch(rows, width, seed):
    expanded = [row for row in rows for row in repeat(row, width)]
    return expanded, [(seed, 0.)] * len(expanded)


def verify(session, rows, baseline, timing, archive, seed):
    expanded, trials = batch(rows, ELITES, seed)
    with session(trials, backend="cpu") as (env, actor, _, _, _):
        scores = replay(env, actor, expanded, trials, timing, archive.flatten(0, 1))
    results = []
    for i, original in enumerate(baseline):
        candidates = scores[i * ELITES:(i + 1) * ELITES]
        winner = max(range(ELITES), key=lambda j: value(candidates[j]))
        score = candidates[winner]
        # Keep the no-correction outcome available even if it did not survive GPU selection.
        keep = value(score) > value(original)
        results.append(dict(score=score if keep else original, knots=archive[i, winner].tolist() if keep else None,
                            cpu_finalists=candidates))
    return results


def evaluate(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    bank, bank_info = snapshot(args.bank)
    training_kicks(bank)  # Check the panel identity and kick timings.
    eligible = {i: row for i, row in enumerate(bank["cases"])
                if row["family"] in ("off_balance", "action_pose", "air_to_ground")
                and row["passive_steps"] in TRAIN_TICKS}
    ids = args.case_id or list(eligible)
    if len(set(ids)) != len(ids) or set(ids) - eligible.keys():
        raise ValueError("case ids must identify distinct training kicks, action poses or airborne starts")
    rows = [eligible[i] for i in ids]
    parent = load_checkpoint(args.parent)
    if parent.contract["task"]["rig"] != "mimickit_amp":
        raise ValueError("expected an AMP standing checkpoint")
    session = partial(standing_session, checkpoint=parent, ankle_feedback=False, episode_seconds=SECONDS,
                      scenario="nominal", batch_dofs_info=True)
    _, trials = batch(rows, 1, args.seed)
    with session(trials, backend="cpu") as (env, actor, _, versions, _):
        if any(bank[key] != item for key, item in panel_identity(env, versions, "cpu").items()):
            raise ValueError("training bank does not match the replay setup")
        baseline = replay(env, actor, rows, trials, "touchdown")
        joints = [env.contract["joints"][i]["name"] for i in motor_indices(env.contract)]
    print(f"Standing baseline: {sum(map(usable, baseline))}/{len(rows)} strict holds", flush=True)
    cases = [dict(id=i, start=row, standing=score) for i, row, score in zip(ids, rows, baseline, strict=True)]
    for timing in TIMINGS:
        archive = search(session, rows, args.rounds, args.search_backend, args.seed,
                         replay=partial(replay, timing=timing), rank=value, label=timing)
        verified = verify(session, rows, baseline, timing, archive, args.seed)
        for case, result in zip(cases, verified, strict=True):
            case[timing] = result
        print(f"{timing} CPU: {sum(usable(result['score']) for result in verified)}/{len(rows)} strict holds",
              flush=True)
    write_json(args.output, dict(bank=bank_info, parent=inputs(args.parent), split="train", cases=cases,
                                versions=versions, code=_git_state(), joints=joints, seconds=SECONDS,
                                touchdown_deadline_s=EPISODE_SECONDS, search=dict(
                                    seed=args.seed, width=WIDTH, rounds=args.rounds, elites=ELITES, knots=KNOTS,
                                    prefix_s=PREFIX_S, max_action_delta=MAX_ACTION_DELTA, backend=args.search_backend,
                                    verify_backend="cpu")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "parent", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case-id", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--search-backend", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("search rounds must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
