"""Verify bounded corrections on learner rollouts and refit the AMP actor."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.actors.settling_residual import MAX_ACTION_DELTA, corrected_actions, motor_indices
from physical_actors.checkpoints import file_sha256, load_checkpoint, save_state
from physical_actors.eval.handoff_actions import panel_identity
from physical_actors.eval.outcomes import usable
from physical_actors.eval.handoff_witness import ELITES, KNOTS, PREFIX_S, interpolated_corrections
from physical_actors.eval.recovery_timing import StepProgress, batch, stage, value
from physical_actors.eval.standing import standing_actor, standing_session, standing_trial
from physical_actors.tasks.fall import CONTACT_THRESHOLD_N
from physical_actors.tasks.recovery import ACTOR_OBSERVATION_GROUPS
from physical_actors.tasks.standing import RECOVERY_WINDOW_S
from physical_actors.train.recovery import _extend_actor_state
from physical_actors.train.recovery_imitation import fit, rollout
from physical_actors.train.recovery_residual import SEED, WIDTH, search, write_json
from physical_actors.train.recovery_settling import snapshot
from physical_actors.train.recovery_takeover import POOLS, QUIET_SEEDS, demonstration, training_examples
from physical_actors.train.standing import _git_state


BEFORE_SWING_S = 0.1
BRANCH_DEADLINE_S = 1.5
POOL_NAMES = (*POOLS, "learner_corrections")
# Keep the learner correction share while reserving the rest for recovery.
SAMPLE_MIX = (0.1875, 0.1875, 0.1875, 0.1875, 0., 0.25)


def branch_points(score, eligible, swing, touchdown, dt):
    if usable(score) or len(eligible) < 2:
        return []
    early = max(1, swing - round(BEFORE_SWING_S / dt)) if swing else round(BEFORE_SWING_S / dt)
    points = {"before_transfer": min(early, eligible[-1])}
    if touchdown and touchdown in eligible:
        points["touchdown"] = touchdown
    return list(points.items())


def replay(env, actor, rows, trials, *, seconds, knots=None, capture=None, examples=None):
    count = len(rows)
    progress = StepProgress(env.cfg.physics_dt, env.feet, env.nonfeet, env.num_envs)
    eligible = [[] for _ in rows]
    swings, touchdowns = [None] * count, [None] * count
    starts = torch.as_tensor([row.get("branch_control", -1) for row in rows], device=env.device)
    indices = torch.arange(count, device=env.device)
    offsets = None if knots is None else interpolated_corrections(knots, env.dt)
    motors = motor_indices(env.contract)
    boundary = 0
    metrics = {}

    def observe(step, frames, forces, contact, failed):
        nonlocal boundary
        boundary = step
        landed = progress.update(frames)
        if capture is None or step == 0 or step * env.dt > BRANCH_DEADLINE_S:
            return
        alive = ~progress.nonfoot_seen & ~failed.cpu().numpy()
        for i in np.flatnonzero(alive[:count]):
            eligible[i].append(step)
            if swings[i] is None and progress.swung[i]:
                swings[i] = step
            if touchdowns[i] is None and landed[i]:
                touchdowns[i] = step
        if not alive.any():
            return
        capture[step] = tuple(x[:count].cpu().clone() for x in (
            env.robot.get_qpos(), env.robot.get_dofs_velocity(), env.previous_action,
            forces / env.weight_n, contact,
        ))

    def policy(obs):
        base = actor(obs).clamp(-1, 1)
        if offsets is None:
            return base
        elapsed = boundary - starts
        active = (elapsed >= 0) & (elapsed < len(offsets))
        if not active.any():
            return base
        delta = offsets[elapsed.clamp(0, len(offsets) - 1), indices]
        base[:count] = corrected_actions(base[:count], delta, motors, active)
        if examples is not None:
            selected = obs[:count][active].select("actor", *ACTOR_OBSERVATION_GROUPS)
            examples.append((selected, base[:count][active].clone()))
        return base

    def measure(motion, forces, speeds):
        progress.update(list(zip(*motion, forces, speeds, strict=True)))
        final = round(RECOVERY_WINDOW_S / env.cfg.physics_dt)
        metrics.update(final_mean_tilt_rad=np.arccos(motion[3][-final:].clip(-1, 1)).mean(axis=0),
                       final_mean_speed_mps=speeds[-final:].mean(axis=0),
                       nonfoot_fraction=(forces[1:, :, env.nonfeet] > CONTACT_THRESHOLD_N).any(axis=2).mean(axis=0))

    scores, _ = rollout(env, policy, rows, trials, seconds=seconds, observe_control=observe, observe_trace=measure)
    for i, score in enumerate(scores):
        score.update({key: values[i].item() for key, values in metrics.items()})
        score["stage"] = stage(score, progress.swung[i], progress.landed[i])
        if capture is not None and i < count:
            score["branches"] = branch_points(score, eligible[i], swings[i], touchdowns[i], env.dt)
    return scores


def rank(score):
    return value(score) + 2 * (usable(score) and bool(score["load_bearing_steps"]))


def verify_prefix(rows, baseline, corrected):
    for i, row in enumerate(rows):
        step = row["branch_control"]
        if step not in corrected:
            raise RuntimeError(f"case {row['id']} did not reach control tick {step}")
        fields = ("pose", "velocity", "previous action", "ground forces", "contacts")
        for field, expected, actual in zip(fields, baseline[step], corrected[step], strict=True):
            torch.testing.assert_close(actual[i], expected[row["index"]], rtol=1e-4, atol=1e-4,
                                       msg=lambda error: f"case {row['index']}, tick {step}, {field}\n{error}")


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    parent, learner = (load_checkpoint(path) for path in (args.parent, args.learner))
    parent_hash, learner_hash = (file_sha256(path) for path in (args.parent, args.learner))
    report, report_meta = snapshot(args.timing_report)
    bank, bank_meta = snapshot(args.bank)
    cases = training_examples(report, bank, bank_meta["sha256"], parent_hash)
    source = learner.state["identity"].get("recovery_takeover")
    if (source is None or source["parent"]["sha256"] != parent_hash
            or source["timing_report"]["sha256"] != report_meta["sha256"]
            or source["bank"]["sha256"] != bank_meta["sha256"] or learner.contract["actor"] != AMP_RIG):
        raise ValueError("use the learner's original standing checkpoint, timing report and training bank")
    seconds = report["seconds"]
    seed = report["search"]["seed"]
    starts = [case["start"] for case in cases]
    session = partial(standing_session, checkpoint=learner, ankle_feedback=False, episode_seconds=seconds,
                      scenario="nominal", batch_dofs_info=True)
    play = partial(replay, seconds=seconds)
    trials = [(seed, 0.)] * len(starts)
    quiet = [standing_trial(quiet_seed) for quiet_seed in QUIET_SEEDS]
    initial = deepcopy(learner.state["actor_state_dict"])
    torch.manual_seed(args.seed)

    recorded = {}
    with session(trials, backend="cpu") as (env, actor, _, versions, _):
        if any(bank.get(key) != item for key, item in panel_identity(env, versions, "cpu").items()):
            raise ValueError("training bank does not match the learner replay setup")
        baseline = play(env, actor, starts, trials, capture=recorded)
        joints = [env.contract["joints"][i]["name"] for i in motor_indices(env.contract)]

    rows = [start | dict(index=i, id=case["id"], phase=phase, branch_control=step)
            for i, (start, case, score) in enumerate(zip(starts, cases, baseline, strict=True))
            for phase, step in score["branches"]]
    print(f"Found {len(rows)} branch points across {len({row['id'] for row in rows})} failed starts", flush=True)
    args.output.mkdir(parents=True)
    run = dict(seed=args.seed, search_seed=seed, rounds=args.rounds, width=WIDTH, elites=ELITES, knots=KNOTS,
               prefix_s=PREFIX_S, max_action_delta=MAX_ACTION_DELTA, branch_deadline_s=BRANCH_DEADLINE_S,
               before_swing_s=BEFORE_SWING_S, joints=joints, search_backend=args.search_backend, verify_backend="cpu",
               replay_seconds=seconds, bank=bank_meta, timing_report=report_meta, versions=versions,
               parent=source["parent"], learner=dict(path=str(args.learner.resolve()), sha256=learner_hash),
               epochs=args.epochs, steps_per_epoch=32, batch_size=256, learning_rate=args.learning_rate,
               fit_device=args.fit_device, sample_mix=dict(zip(POOL_NAMES, SAMPLE_MIX, strict=True)),
               quiet_seeds=list(QUIET_SEEDS), code=_git_state())
    write_json(args.output / "run.json", run)
    report = dict(split="train", cases=[case["id"] for case in cases], baseline=baseline, branches=[])
    if not rows:
        write_json(args.output / "search.json", report)
        return
    archive = search(session, rows, args.rounds, args.search_backend, seed, replay=play, rank=rank, label="Learner")
    expanded, trial_batch = batch(rows, ELITES, seed)
    with session(trial_batch, backend="cpu") as (env, actor, _, _, _):
        scores = play(env, actor, expanded, trial_batch, knots=archive.flatten(0, 1))

    chosen, corrections = [], []
    for i, row in enumerate(rows):
        finalists = scores[i * ELITES:(i + 1) * ELITES]
        best = max(range(ELITES), key=lambda j: rank(finalists[j]))
        score = finalists[best]
        knots = archive[i, best] if usable(score) else None
        report["branches"].append(dict(id=row["id"], phase=row["phase"], branch_control=row["branch_control"],
                                       finalists=finalists, selected=best if knots is not None else None,
                                       knots=knots.tolist() if knots is not None else None))
        if knots is not None:
            chosen.append(row)
            corrections.append(knots)
    write_json(args.output / "search.json", report)
    print(f"CPU finalists held from {len(chosen)}/{len(rows)} learner branch points", flush=True)
    if not chosen:
        return

    captured, examples = {}, []
    _, trial_batch = batch(chosen, 1, seed)
    with session(trial_batch, backend="cpu") as (env, actor, _, _, _):
        verified = play(env, actor, chosen, trial_batch, knots=torch.stack(corrections).to(env.device),
                        capture=captured, examples=examples)
        verify_prefix(chosen, recorded, captured)
        if not all(map(usable, verified)):
            raise RuntimeError("selected correction failed the label replay")
    learner_pool = tuple(torch.cat(parts) for parts in zip(*examples, strict=True))
    branch_metadata = [dict(id=row["id"], phase=row["phase"], branch_control=row["branch_control"], score=score)
                       for row, score in zip(chosen, verified, strict=True)]
    with session(trials + quiet, backend="cpu") as (env, actor, _, versions, _):
        teacher = standing_actor(env, parent, versions, scenario_override=True)
        # Rebuild the original warm actor for the parent-output check in demonstration().
        warm = deepcopy(actor)
        warm.load_state_dict(_extend_actor_state(warm, parent.state["actor_state_dict"]), strict=True)
        _, pools = demonstration(env, teacher, warm, cases, trials + quiet, seconds)
        pools.append(learner_pool)
        (args.output / "contract.json").write_bytes((learner.path.parent / "contract.json").read_bytes())
        identity = learner.state["identity"] | dict(recovery_relabel=run)
        results = dict(split="train", cases=report["cases"], verified=branch_metadata,
                       examples=dict(zip(POOL_NAMES, (len(pool[0]) for pool in pools), strict=True)), fits=[])
        for epoch in args.epochs:
            actor.load_state_dict(initial, strict=True)
            errors = fit(actor, pools, seed=args.seed, epochs=epoch, device=args.fit_device,
                         learning_rate=args.learning_rate, sample_mix=SAMPLE_MIX)
            actor.to(env.device)
            scores = play(env, actor, starts, trials + quiet)
            results["fits"].append(dict(epoch=epoch, action_rmse=dict(zip(POOL_NAMES, errors, strict=True)),
                                        scores=scores))
            save_state(args.output / f"model_{epoch}.pt",
                       dict(iter=epoch, identity=identity, actor_state_dict=actor.state_dict()))
            print(f"Epoch {epoch} held {sum(map(usable, scores[:len(starts)]))}/{len(starts)} training handoffs",
                  flush=True)
        write_json(args.output / "training_replay.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "timing-report", "parent", "learner", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--search-backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()
    if (args.rounds < 1 or args.epochs != sorted(set(args.epochs)) or args.epochs[0] < 1
            or not 0 <= args.seed < 1_000_000 or not 0 < args.learning_rate < 1):
        parser.error("use positive rounds, increasing positive epochs, a training seed and a learning rate below one")
    train(args)


if __name__ == "__main__":
    main()
