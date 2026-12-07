"""Fit the AMP actor to motor-driven touchdown and load-transfer recoveries."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import torch

from physical_actors.checkpoints import encode_contract, file_sha256, load_checkpoint, save_state
from physical_actors.eval.foot_contacts import BalanceTrace
from physical_actors.eval.handoff_witness import PREFIX_S, target_limits
from physical_actors.eval.standing import standing_actor, standing_session, standing_trial
from physical_actors.tasks.recovery import EPISODE_SECONDS, FAILURE_LIMITS, phase_training_cases, step_training_cases
from physical_actors.tasks.step_stop import LOAD_S
from physical_actors.train.recovery_imitation import fit, rollout
from physical_actors.train.standing import _git_state


PHASES = ("touchdown", "load_transfer")
SAMPLE_MIX = (0.25, 0.25, 0.50)
QUIET_SEEDS = tuple(range(710_000, 710_016))


def snapshot(path):
    raw = path.read_bytes()
    return json.loads(raw), dict(path=str(path.resolve()), sha256=sha256(raw).hexdigest())


def completed(score):
    return score["outcome"] == "foot_only_recovery" and not score["crossed_training_failure_limit"]


def replay(env, actor, starts, trials, **options):
    balance = BalanceTrace(env)
    scores, pools = rollout(env, actor, starts, trials, balance=balance, **options)
    for column, score in enumerate(scores[:len(starts)]):
        score["initial_load_window_balance"] = balance.summary(column, 0, ceil(LOAD_S / env.cfg.physics_dt))
    return scores, pools


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if sorted(set(args.epochs)) != args.epochs or args.epochs[0] < 1:
        raise ValueError("use positive, increasing checkpoint epochs")
    if not 0 <= args.seed < 1_000_000 or not 0 < args.learning_rate < 1:
        raise ValueError("use a training seed and positive learning rate below one")
    step_bank, step_meta = snapshot(args.step_bank)
    phase_bank, phase_meta = snapshot(args.phase_bank)
    teacher_hash = file_sha256(args.teacher)
    if (phase_bank["step_bank"]["sha256"] != step_meta["sha256"]
            or any(bank["checkpoint"]["sha256"] != teacher_hash for bank in (step_bank, phase_bank))
            or step_bank["prefix_s"] != PREFIX_S or phase_bank["backend"] != "cpu"):
        raise ValueError("use the phase bank's original CPU witness checkpoint and step bank")
    steps = step_training_cases(step_bank)
    phases = phase_training_cases(phase_bank, steps)
    by_id = {row["id"]: row for row in steps}
    starts = [row | dict(correction=by_id[row["source_id"]]["correction"], id=f'{phase}/{row["source_id"]}')
              for phase in PHASES for row in phases[phase]]
    offsets = [row["source_control_steps"] for row in starts]
    parent, source = load_checkpoint(args.teacher), load_checkpoint(args.warm_start)
    if (source.contract["task"]["rig"] != "mimickit_amp" or "wide_leg_targets" not in source.contract
            or "wide_leg_targets" in parent.contract):
        raise ValueError("use an AMP wide-target warm start and the original narrow-target teacher")
    trials = [(phase_bank["seed"], 0.)] * len(starts) + [standing_trial(seed) for seed in QUIET_SEEDS]
    torch.manual_seed(args.seed)
    with standing_session(trials, checkpoint=source, ankle_feedback=False, episode_seconds=EPISODE_SECONDS,
                          backend="cpu", scenario="nominal", batch_dofs_info=True) as (env, actor, _, versions, _):
        original, wide, motors = target_limits(env)
        expected = dict(rig_sha256=env.contract["mjcf_sha256"], joints=[j["name"] for j in env.contract["joints"]],
                        feet=[env.links.names[i] for i in env.feet], versions=versions,
                        physics_dt_s=env.cfg.physics_dt, control_dt_s=env.dt,
                        solver_substeps=env.contract["solver_substeps"], floor_friction=1.0,
                        episode_seconds=EPISODE_SECONDS, failure_limits=FAILURE_LIMITS,
                        original_bounds_rad=original.tolist(), wide_bounds_rad=wide.tolist(),
                        correction_joints=[env.contract["joints"][i]["name"] for i in motors])
        if any(phase_bank.get(key) != value for key, value in expected.items()):
            raise ValueError("phase bank does not match the replay rig, physics or motor targets")
        teacher = standing_actor(env, parent, versions, scenario_override=True, paired_target_mapping=True)
        baseline, _ = replay(env, actor, starts, trials)
        demonstration, pools = replay(env, actor, starts, trials, teacher=teacher, quiet_teacher=actor,
                                     phase_offsets=offsets)
        count = len(starts)
        if not all(completed(score) for score in demonstration[:count]):
            raise RuntimeError("an archived settling demonstration failed CPU replay")
        if any(pool is None for pool in pools):
            raise RuntimeError("expected corrected, settling and quiet examples")
        print(f"Verified {count}/{count} demonstrations; warm start held {sum(map(completed, baseline[:count]))}",
              flush=True)

        args.output.mkdir(parents=True)
        encoded = encode_contract(source.contract)
        (args.output / "contract.json").write_bytes(encoded)
        run = dict(seed=args.seed, fit_device=args.fit_device, replay_backend="cpu", quiet_seeds=list(QUIET_SEEDS),
                   epochs=args.epochs, steps_per_epoch=32, batch_size=256, learning_rate=args.learning_rate,
                   sample_mix=dict(zip(("corrected", "settling", "quiet"), SAMPLE_MIX, strict=True)),
                   actor_normalization="frozen warm-start statistics",
                   teacher=dict(path=str(args.teacher.resolve()), sha256=teacher_hash),
                   warm_start=dict(path=str(args.warm_start.resolve()), sha256=file_sha256(args.warm_start)),
                   step_bank=step_meta, phase_bank=phase_meta, code=_git_state(), versions=versions)
        (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        identity = source.state["identity"] | dict(contract_sha256=sha256(encoded).hexdigest(),
                                                   recovery_settling=run, versions=versions)
        results = dict(split="train", cases=[row["id"] for row in starts], baseline=baseline,
                       demonstration=demonstration, examples=[len(pool[0]) for pool in pools], fits=[])
        for epoch in args.epochs:
            # Compare fixed-budget fits from the same warm start.
            actor.load_state_dict(source.state["actor_state_dict"], strict=True)
            errors = fit(actor, pools, seed=args.seed, epochs=epoch, device=args.fit_device,
                         learning_rate=args.learning_rate, sample_mix=SAMPLE_MIX)
            actor.to(env.device)
            scores, _ = replay(env, actor, starts, trials)
            holds = sum(map(completed, scores[:count]))
            print(f"Epoch {epoch}: {holds}/{count} training phase holds, action RMSE {errors}", flush=True)
            results["fits"].append(dict(epoch=epoch, action_rmse=errors, scores=scores))
            save_state(args.output / f"model_{epoch}.pt",
                       dict(iter=epoch, identity=identity, actor_state_dict=actor.state_dict()))
            (args.output / "training_replay.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                                               encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("step-bank", "phase-bank", "teacher", "warm-start", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, nargs="+", default=[5, 20, 40])
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
