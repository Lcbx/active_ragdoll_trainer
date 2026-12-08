"""Fit an AMP standing actor to verified corrections from complete handoffs."""

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.actors.settling_residual import MAX_ACTION_DELTA, corrected_actions, motor_indices
from physical_actors.checkpoints import encode_contract, file_sha256, load_checkpoint, save_state
from physical_actors.eval.handoff_actions import panel_identity
from physical_actors.eval.outcomes import usable
from physical_actors.eval.handoff_witness import KNOTS, PREFIX_S, interpolated_corrections
from physical_actors.eval.standing import standing_session, standing_trial
from physical_actors.tasks.recovery import ACTOR_OBSERVATION_GROUPS, MOTOR_DEVELOPMENT_PANEL, TRAIN_TICKS
from physical_actors.train.recovery import _extend_actor_state
from physical_actors.train.recovery_imitation import fit, rollout
from physical_actors.train.recovery_residual import write_json
from physical_actors.train.recovery_settling import snapshot
from physical_actors.train.standing import _git_state


QUIET_SEEDS = tuple(range(712_000, 712_024))
POOLS = ("kick_steps", "moving_pose_steps", "in_place", "settling", "quiet")
# Quiet rollouts remain available for diagnostics, but do not train the actor.
SAMPLE_MIX = (0.25, 0.25, 0.25, 0.25, 0.)


def demonstration_group(family, stepped, *, split_falls=False):
    if split_falls and family == "air_to_ground":
        return 3
    if stepped:
        return 1 if family == "action_pose" else 0
    return 2


def training_examples(report, bank, bank_hash, parent_hash):
    search = report["search"]
    if (report["split"] != "train" or bank["split"] != "train" or bank["panel"] != MOTOR_DEVELOPMENT_PANEL
            or report["bank"]["sha256"] != bank_hash or report["parent"]["sha256"] != parent_hash
            or search["verify_backend"] != "cpu" or search["knots"] != KNOTS or search["prefix_s"] != PREFIX_S
            or search["max_action_delta"] != MAX_ACTION_DELTA):
        raise ValueError("use the CPU-verified timing report with its original training bank and checkpoint")
    cases = report["cases"]
    ids = [case["id"] for case in cases]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected distinct training case ids")
    for case in cases:
        index, start = case["id"], case["start"]
        if (type(index) is not int or not 0 <= index < len(bank["cases"]) or start != bank["cases"][index]
                or start["passive_steps"] not in TRAIN_TICKS
                or start["family"] not in ("off_balance", "action_pose", "air_to_ground")):
            raise ValueError("timing report contains a start outside the training handoff pool")
    verified = [case for case in cases if usable(case["takeover"]["score"])]
    if not verified:
        raise ValueError("timing report contains no strict takeover holds")
    return verified


@torch.no_grad()
def demonstration(env, parent, warm, cases, trials, seconds, *, split_falls=False):
    count = len(cases)
    motors = motor_indices(env.contract)
    knots = env.neutral.new_tensor([case["takeover"]["knots"] if case["takeover"]["knots"] is not None
                                    else [[0.] * len(motors)] * KNOTS for case in cases])
    if (knots.shape != (count, KNOTS, len(motors)) or not knots.isfinite().all()
            or (knots.abs() > MAX_ACTION_DELTA + 1e-7).any()):
        raise ValueError("invalid bounded normalized takeover corrections")
    offsets = interpolated_corrections(knots, env.dt)
    weights = env.neutral.new_ones(count)
    observations, actions = [], []

    def teacher(obs):
        step = len(observations)
        base = parent(obs)
        if step == 0 and warm is not None:
            torch.testing.assert_close(warm(obs), base, atol=2e-6, rtol=2e-6)
        label = base.clamp(-1, 1)
        if step < len(offsets):
            label[:count] = corrected_actions(label[:count], offsets[step], motors, weights)
        observations.append(obs.select("actor", *ACTOR_OBSERVATION_GROUPS))
        actions.append(label)
        return label

    scores, _ = rollout(env, teacher, [case["start"] for case in cases], trials, seconds=seconds)
    groups = [[], [], [], []] if split_falls else [[], [], []]
    for i, (case, score) in enumerate(zip(cases, scores[:count], strict=True)):
        expected = case["takeover"]["score"]["load_bearing_steps"]
        if not usable(score) or len(score["load_bearing_steps"]) != len(expected):
            raise RuntimeError(f"takeover demonstration {case['id']} failed CPU verification")
        # Verify the same stepping feet before assigning examples to a step pool.
        if [step["foot"] for step in score["load_bearing_steps"]] != [step["foot"] for step in expected]:
            raise RuntimeError(f"takeover demonstration {case['id']} changed stepping feet")
        group = demonstration_group(case["start"]["family"], bool(expected), split_falls=split_falls)
        groups[group].append(i)
    if not all(groups):
        raise ValueError("need successful kick steps, moving-pose steps and in-place recoveries"
                         + (", plus falls for separate fall sampling" if split_falls else ""))
    obs, labels = torch.stack(observations), torch.stack(actions)
    prefix = len(offsets)
    selections = [(slice(prefix), group) for group in groups[:3]]
    selections.extend(((slice(prefix, None), slice(count)), (slice(None), slice(count, None))))
    if split_falls:
        selections.append((slice(prefix), groups[3]))
    pools = [(obs[ticks, rows].flatten(0, 1), labels[ticks, rows].flatten(0, 1))
             for ticks, rows in selections]
    return scores, pools


def train(args):
    from rsl_rl.models import MLPModel

    if args.output.exists():
        raise FileExistsError(args.output)
    if sorted(set(args.epochs)) != args.epochs or args.epochs[0] < 1:
        raise ValueError("use positive, increasing checkpoint epochs")
    if not 0 <= args.seed < 1_000_000 or not 0 < args.learning_rate < 1:
        raise ValueError("use a training seed and positive learning rate below one")
    report, report_meta = snapshot(args.timing_report)
    bank, bank_meta = snapshot(args.bank)
    parent, parent_hash = load_checkpoint(args.parent), file_sha256(args.parent)
    cases = training_examples(report, bank, bank_meta["sha256"], parent_hash)
    ppo = deepcopy(parent.state["identity"]["ppo"])
    if (parent.contract["task"]["rig"] != AMP_RIG or "wide_leg_targets" in parent.contract
            or ppo["actor"]["class_name"] != "MLPModel" or ppo["obs_groups"]["actor"] != ["actor"]):
        raise ValueError("expected the original narrow-target AMP standing MLP")
    ppo["obs_groups"]["actor"].extend(ACTOR_OBSERVATION_GROUPS)
    model = ppo["actor"].copy()
    model.pop("class_name")
    seconds = report["seconds"]
    if not PREFIX_S < seconds <= 10:
        raise ValueError("invalid demonstration duration")
    count = len(cases)
    trials = [(report["search"]["seed"], 0.)] * count + [standing_trial(seed) for seed in QUIET_SEEDS]
    torch.manual_seed(args.seed)
    with standing_session(trials, checkpoint=parent, ankle_feedback=False, episode_seconds=seconds,
                          backend="cpu", scenario="nominal", batch_dofs_info=True, recovery_observations=True,
                          limb_observations=True) as (env, teacher, _, versions, _):
        if (any(bank.get(key) != value for key, value in panel_identity(env, versions, "cpu").items())
                or report["versions"] != versions
                or report["joints"] != [env.contract["joints"][i]["name"] for i in motor_indices(env.contract)]):
            raise ValueError("takeover report and bank must match the replay rig, physics and correction joints")
        actor = MLPModel(env.get_observations(), ppo["obs_groups"], "actor", env.num_actions, **model).to(env.device)
        warm_state = _extend_actor_state(actor, parent.state["actor_state_dict"])
        actor.load_state_dict(warm_state, strict=True)
        actor.eval()
        starts = [case["start"] for case in cases]
        baseline, _ = rollout(env, actor, starts, trials, seconds=seconds)
        reference, pools = demonstration(env, teacher, actor, cases, trials, seconds)
        print(f"Verified {count}/{count} takeover demonstrations and collected {len(QUIET_SEEDS)} quiet trials",
              flush=True)

        args.output.mkdir(parents=True)
        # Preserve the parent task settings for recorded evaluation and downstream training.
        contract = parent.contract | {key: env.contract[key] for key in ACTOR_OBSERVATION_GROUPS.values()}
        encoded = encode_contract(contract)
        (args.output / "contract.json").write_bytes(encoded)
        run = dict(seed=args.seed, fit_device=args.fit_device, replay_backend="cpu", quiet_seeds=list(QUIET_SEEDS),
                   epochs=args.epochs, steps_per_epoch=32, batch_size=256, learning_rate=args.learning_rate,
                   sample_mix=dict(zip(POOLS, SAMPLE_MIX, strict=True)), replay_seconds=seconds,
                   actor_normalization="frozen warm-start statistics", versions=versions, code=_git_state(),
                   parent=dict(path=str(args.parent.resolve()), sha256=parent_hash),
                   timing_report=report_meta, bank=bank_meta)
        write_json(args.output / "run.json", run)
        identity = parent.state["identity"] | dict(contract_sha256=sha256(encoded).hexdigest(),
                                                   ppo=ppo, recovery_takeover=run, versions=versions)
        save_state(args.output / "warm_start.pt", dict(iter=-1, identity=identity, actor_state_dict=warm_state))
        results = dict(split="train", cases=[case["id"] for case in cases], baseline=baseline,
                       demonstration=reference, examples=dict(zip(POOLS, (len(pool[0]) for pool in pools), strict=True)),
                       fits=[])
        for epoch in args.epochs:
            actor.load_state_dict(warm_state, strict=True)
            errors = fit(actor, pools, seed=args.seed, epochs=epoch, device=args.fit_device,
                         learning_rate=args.learning_rate, sample_mix=SAMPLE_MIX)
            actor.to(env.device)
            scores, _ = rollout(env, actor, starts, trials, seconds=seconds)
            holds = sum(map(usable, scores[:count]))
            steps = sum(usable(score) and bool(score["load_bearing_steps"]) for score in scores[:count])
            quiet = sum(map(usable, scores[count:]))
            print(f"Epoch {epoch}: {holds}/{count} handoff holds ({steps} with steps), "
                  f"{quiet}/{len(QUIET_SEEDS)} quiet holds", flush=True)
            results["fits"].append(dict(epoch=epoch, action_rmse=dict(zip(POOLS, errors, strict=True)), scores=scores))
            save_state(args.output / f"model_{epoch}.pt",
                       dict(iter=epoch, identity=identity, actor_state_dict=actor.state_dict()))
        write_json(args.output / "training_replay.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("timing-report", "bank", "parent", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 5, 20, 40])
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
