"""Fit the standing actor to verified motor-driven recovery steps."""

import argparse
from hashlib import sha256
import json
from math import cos, radians
from pathlib import Path

import numpy as np
import torch

from physical_actors.checkpoints import encode_contract, file_sha256, load_checkpoint, save_state
from physical_actors.eval.handoff import score_motion
from physical_actors.eval.handoff_witness import interpolated_corrections, phase_targets, target_limits, witness
from physical_actors.eval.standing import standing_actor, standing_session, standing_trial
from physical_actors.tasks.recovery import EPISODE_SECONDS, FAILURE_LIMITS, step_training_cases
from physical_actors.train.standing import _git_state


QUIET_TRIALS = 16
SAMPLE_MIX = (0.50, 0.25, 0.25)
TRAINING_SEED = 43


def target_actions(decode, targets):
    """Invert the monotone target decoder, including mechanical-limit plateaus."""
    low, high = -torch.ones_like(targets), torch.ones_like(targets)
    for _ in range(24):
        middle = (low + high) / 2
        below = decode(middle) < targets
        low = torch.where(below, middle, low)
        high = torch.where(below, high, middle)
    actions = (low + high) / 2
    torch.testing.assert_close(decode(actions), targets, atol=2e-6, rtol=0)
    return actions


def restore(env, rows, trials):
    from physical_actors.envs.fall import enable_motors

    env.scene.reset()
    env.reset_all(yaw=env.neutral.new_tensor([yaw for _, yaw in trials]))
    ids = torch.arange(len(rows), device=env.device)
    qpos, velocity, foot_loads = (env.neutral.new_tensor([row[key] for row in rows]) for key in
                                 ("handoff_qpos", "handoff_dof_velocity", "handoff_foot_load_bw"))
    env.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
    env.robot.set_dofs_velocity(velocity, envs_idx=ids)
    enable_motors(env, ids)
    torch.testing.assert_close(env.robot.get_qpos()[:len(rows)], qpos, rtol=0, atol=1e-6)
    torch.testing.assert_close(env.robot.get_dofs_velocity()[:len(rows)], velocity, rtol=0, atol=1e-6)
    forces = qpos.new_zeros((env.num_envs, env.n_links, 3))
    forces[ids[:, None], env.feet, 2] = foot_loads * env.weight_n
    return forces, forces[..., 2] > env.cfg.contact_threshold_n


def score_replay(env, motion, loads, speeds):
    scores = [score_motion([arr[:, i] for arr in motion], loads[:, i], speeds[:, i], 1,
                           env.cfg.physics_dt, env.feet, env.nonfeet) for i in range(loads.shape[1])]
    for score in scores:
        for step in score["load_bearing_steps"]:
            step["foot"] = env.links.names[env.feet[step["foot"]]]
    return scores


@torch.no_grad()
def rollout(env, actor, rows, trials, *, teacher=None, quiet_teacher=None, learner_labels=False,
            initialize=restore, observe_control=None, observe_trace=None, decode=None, adjust_targets=None,
            seconds=EPISODE_SECONDS, phase_offsets=None, balance=None):
    count = len(rows)
    forces, contact = initialize(env, rows, trials)
    if decode is None:
        decode = env._position_targets
    parent_previous = torch.zeros_like(env.previous_action[:count])
    up_limit = cos(radians(FAILURE_LIMITS["torso_tilt_deg"]))
    failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    frames, examples = [], [[], [], []]
    if teacher is not None:
        _, wide, motors = target_limits(env)
        knots = env.neutral.new_tensor([row["correction"]["knots"] for row in rows])
        corrections = interpolated_corrections(knots, env.dt)
        offsets = torch.as_tensor([0] * count if phase_offsets is None else phase_offsets, device=env.device)
        if offsets.shape != (count,) or offsets.is_floating_point() or (offsets < 0).any():
            raise ValueError("invalid correction offsets for the replay starts")

    def measure(sample):
        centers, clearance = env.foot_geometry()
        torso = env.robot.get_links_quat([env.torso])[:, 0]
        up = 1 - 2 * torso[:, 1:3].square().sum(dim=1)
        loads = sample[:, env.feet, 2].clamp_min(0) / env.weight_n
        force = env.robot.get_dofs_control_force(env.dofs)
        saturation = (torch.zeros_like(up) if force is None else
                      (force.abs() >= 0.95 * env.realized_caps).float().mean(dim=1))
        speed = env.robot.get_links_vel([env.root])[:, 0].norm(dim=1)
        frames.append(tuple(x.cpu().numpy() for x in
                            (centers[..., :2], clearance, loads, up, saturation, sample.norm(dim=2), speed)))
        return up

    measure(forces)
    for step in range(round(seconds / env.dt)):
        obs = env._observations(forces / (env.cfg.decimation if step else 1), contact)
        if observe_control is not None:
            observe_control(step, frames, forces / (env.cfg.decimation if step else 1), contact, failed)
        if teacher is not None:
            student_obs = obs.exclude("critic_extra")
            quiet_actions = quiet_teacher(obs[count:])
            env.previous_action[:count] = parent_previous
            parent_obs = env._observations(forces / (env.cfg.decimation if step else 1), contact)
            parent_previous = teacher(parent_obs[:count]).clamp(-1, 1)
            targets = env._position_targets(parent_previous, wide_leg_targets=False)
            targets, active = phase_targets(targets, corrections, offsets + step, wide, motors)
            labels = target_actions(env._position_targets, targets)
            # Keep the original action when both decoders command the same target.
            if phase_offsets is not None:
                matches = (env._position_targets(parent_previous) - targets).abs() <= 2e-6
                labels = torch.where(matches, parent_previous, labels)
            # Keep the physical actor's previous executed action in the learner's input.
            keep = ~failed[:count]
            for pool, mask in enumerate((keep & active, keep & ~active)):
                if (not learner_labels or pool == 0) and mask.any():
                    examples[pool].append((student_obs[:count][mask], labels[mask]))
            if not learner_labels:
                examples[2].append((student_obs[count:], quiet_actions))
            actions = actor(obs) if learner_labels else torch.cat((labels, quiet_actions))
        else:
            actions = actor(obs)
        if not actions.isfinite().all():
            raise RuntimeError("nonfinite action during imitation replay")
        actions = actions.clamp(-1, 1)
        env.previous_action.copy_(actions)
        position_targets = decode(actions)
        if teacher is not None and not learner_labels:
            position_targets[:count] = targets
        if adjust_targets is not None:
            position_targets = adjust_targets(step, position_targets)
        env.robot.control_dofs_position(position_targets, env.dofs)
        forces.zero_()
        contact.zero_()
        for _ in range(env.cfg.decimation):
            env.scene.step(update_visualizer=False)
            sample = env._ground_forces()
            if balance is not None:
                balance.sample(sample)
            forces += sample
            contact |= sample[..., 2] > env.cfg.contact_threshold_n
            up = measure(sample)
        pelvis, head = env.robot.get_links_pos([env.root, env.head])[..., 2].unbind(1)
        failed |= ((pelvis < FAILURE_LIMITS["pelvis_height_m"]) |
                   (head < FAILURE_LIMITS["head_height_m"]) | (up < up_limit))
    *motion, loads, speeds = map(np.stack, zip(*frames, strict=True))
    if not all(np.isfinite(trace).all() for trace in (*motion, loads, speeds)):
        raise RuntimeError("nonfinite state during imitation replay")
    if observe_trace is not None:
        observe_trace(motion, loads, speeds)
    scores = score_replay(env, motion, loads, speeds)
    for score, crossed in zip(scores, failed.tolist(), strict=True):
        score["crossed_training_failure_limit"] = crossed
    pools = [tuple(torch.cat(parts) for parts in zip(*pool)) if pool else None for pool in examples]
    return scores, pools


def fit(actor, pools, *, seed, epochs, device, learning_rate, sample_mix=SAMPLE_MIX):
    rng = torch.Generator(device=device).manual_seed(seed)
    actor.to(device).train()
    pools = [(obs.to(device), action.to(device)) for obs, action in pools]
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)
    for _ in range(epochs):
        for _ in range(32):
            batches = []
            for pool, fraction in zip(pools, sample_mix, strict=True):
                obs, actions = pool
                indices = torch.randint(len(obs), (round(256 * fraction),), generator=rng, device=device)
                batches.append((obs[indices], actions[indices]))
            obs, actions = (torch.cat(parts) for parts in zip(*batches, strict=True))
            prediction = actor(obs)
            loss = (prediction - actions).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    actor.eval()
    with torch.no_grad():
        return [float((actor(obs) - actions).square().mean().sqrt()) for obs, actions in pools]


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.epochs < 1 or args.refits < 0 or not 0 < args.learning_rate < 1 or not 0 <= args.seed < 1_000_000:
        raise ValueError("use a training seed, positive epochs and learning rate, and nonnegative refits")
    raw_bank = args.step_bank.read_bytes()
    bank = json.loads(raw_bank)
    rows = step_training_cases(bank)
    parent_hash, source_hash = file_sha256(args.teacher), file_sha256(args.warm_start)
    source, parent = load_checkpoint(args.warm_start), load_checkpoint(args.teacher)
    if (parent_hash != bank["checkpoint"]["sha256"] or "wide_leg_targets" in parent.contract
            or "wide_leg_targets" not in source.contract or source.state["identity"]["ppo"]["obs_groups"]["actor"] != ["actor"]):
        raise ValueError("expected the bank's original teacher and a wider-leg actor with the same observations")
    torch.manual_seed(args.seed)
    count = len(rows)
    trials = [(args.seed, 0.)] * count + [standing_trial(700_000 + i) for i in range(QUIET_TRIALS)]
    run = dict(seed=args.seed, fit_device=args.fit_device, replay_backend="cpu", quiet_seeds=[s for s, _ in trials[count:]],
               epochs=args.epochs, refits=args.refits, learning_rate=args.learning_rate, steps_per_epoch=32,
               batch_size=256, sample_mix=dict(zip(("corrected", "settling", "quiet"), SAMPLE_MIX, strict=True)),
               teacher=dict(path=str(args.teacher.resolve()), sha256=parent_hash),
               warm_start=dict(path=str(args.warm_start.resolve()), sha256=source_hash),
               step_bank=dict(path=str(args.step_bank.resolve()), sha256=sha256(raw_bank).hexdigest()), code=_git_state())
    with standing_session(trials, checkpoint=source, ankle_feedback=False, episode_seconds=EPISODE_SECONDS,
                          backend="cpu", scenario="nominal", batch_dofs_info=True) as (env, actor, _, versions, _):
        original, wide, motors = target_limits(env)
        expected = dict(rig_sha256=env.contract["mjcf_sha256"], joints=[j["name"] for j in env.contract["joints"]],
                        feet=[env.links.names[i] for i in env.feet], physics_dt_s=env.cfg.physics_dt, control_dt_s=env.dt,
                        solver_substeps=env.contract["solver_substeps"], floor_friction=1.0, episode_seconds=EPISODE_SECONDS,
                        original_bounds_rad=original.tolist(), wide_bounds_rad=wide.tolist(), failure_limits=FAILURE_LIMITS,
                        correction_joints=[env.contract["joints"][i]["name"] for i in motors])
        if any(bank.get(key) != value for key, value in expected.items()):
            raise ValueError("step bank does not match the replay rig, timing or motor targets")
        teacher = standing_actor(env, parent, versions, scenario_override=True, paired_target_mapping=True)
        quiet = standing_actor(env, source, versions, scenario_override=True)
        reference, pools = rollout(env, actor, rows, trials, teacher=teacher, quiet_teacher=quiet)
        if not all(witness_case(row) for row in reference[:count]):
            raise RuntimeError("the archived corrections failed direct CPU replay")
        print(f"Verified {count}/{count} teacher stepping recoveries", flush=True)
        args.output.mkdir(parents=True)
        encoded = encode_contract(source.contract)
        (args.output / "contract.json").write_bytes(encoded)
        snapshot_run = run | {"versions": versions}
        (args.output / "run.json").write_text(json.dumps(snapshot_run, indent=2) + "\n", encoding="utf-8")
        results = []
        for round_index in range(args.refits + 1):
            if round_index:
                _, visited = rollout(env, actor, rows, trials, teacher=teacher, quiet_teacher=quiet, learner_labels=True)
                pools[0] = tuple(torch.cat((archive, added)) for archive, added in zip(pools[0], visited[0], strict=True))
            errors = fit(actor, pools, seed=args.seed + round_index, epochs=args.epochs, device=args.fit_device,
                         learning_rate=args.learning_rate)
            actor.to(env.device)
            scores, _ = rollout(env, actor, rows, trials)
            steps = sum(witness_case(score) for score in scores[:count])
            print(f"Round {round_index}: {steps}/{count} training stepping recoveries, action RMSE {errors}", flush=True)
            results.append(dict(round=round_index, action_rmse=errors, examples=[len(x[0]) for x in pools],
                                cases=dict(zip((r["id"] for r in rows), scores[:count], strict=True)), quiet=scores[count:]))
            identity = source.state["identity"] | dict(contract_sha256=sha256(encoded).hexdigest(),
                                                       recovery_imitation=snapshot_run, versions=versions)
            save_state(args.output / f"model_{round_index}.pt",
                       dict(iter=round_index, identity=identity, actor_state_dict=actor.state_dict()))
            (args.output / "training_replay.json").write_text(json.dumps(
                dict(split="train", cases=[r["id"] for r in rows], teacher=reference, rounds=results),
                allow_nan=False, indent=2) + "\n", encoding="utf-8")


def witness_case(score):
    return witness(score) and not score["crossed_training_failure_limit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("step-bank", "teacher", "warm-start", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=TRAINING_SEED)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--refits", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
